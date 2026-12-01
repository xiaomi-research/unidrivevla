"""CPU checks for LEAD Cascaded Route Flow Matching, train/eval equivalence, and upgraded LEAD metrics."""

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from unidrivevla.adapters.unidrivevla import Profile  # noqa: E402
from unidrivevla.eval.external import LEADEvaluator, lead_extra_metrics  # noqa: E402
from unidrivevla.infer import restore_checkpoint_agent_config  # noqa: E402
from unidrivevla.models.unidrivevla.dense_heads.lead_pr10_planning import (  # noqa: E402
    LeadPR10Planning,
    N_FLOW_ROUTE_COND,
    N_FLOW_SUFFIX,
    N_ROUTE,
    N_STATUS,
)
from unidrivevla.models.unidrivevla.dense_heads.qwenvl3_vla_planning_head import (  # noqa: E402
    QwenVL3APlanningHead,
)
from unidrivevla.models.unidrivevla.dense_heads.unidrivevla_vlm_qwenvl3 import (  # noqa: E402
    Qwen3VLWithExpertModel,
)


class TensorCache:
    """Minimal KV cache that stores real K/V tensors so cached vs single-pass attention can be compared exactly."""

    def __init__(self, keys, values):
        self.layer = SimpleNamespace(is_initialized=True, keys=keys, values=values)
        self.layers = [self.layer]

    def get_seq_length(self):
        return self.layer.keys.shape[2]


class AttentionExactExpert:
    """Deterministic single-head linear-projection attention sensitive to masks, KV cache, and RoPE positions."""

    forward = Qwen3VLWithExpertModel.forward

    def __init__(self, hidden, seed=13):
        gen = torch.Generator().manual_seed(seed)
        self.wq = torch.randn(hidden, hidden, generator=gen) * 0.2
        self.wk = torch.randn(hidden, hidden, generator=gen) * 0.2
        self.wv = torch.randn(hidden, hidden, generator=gen) * 0.2
        self.wo = torch.randn(hidden, hidden, generator=gen) * 0.2
        self.qwen3_vl = SimpleNamespace(language_model=SimpleNamespace(layers=[
            SimpleNamespace(self_attn=SimpleNamespace(q_proj=SimpleNamespace(weight=torch.zeros(hidden, hidden))))]))
        self.cast_stream_dtype = False
        self.qwen3_action_expert = SimpleNamespace(config=SimpleNamespace(), forward=self._action_forward)

    def _pos_encode(self, x, pos_1d):
        # Position-dependent shift so any RoPE position_id mismatch shows up immediately.
        scale = torch.linspace(0.5, 1.5, x.shape[-1], device=x.device, dtype=x.dtype)
        return x + 0.03 * torch.sin(pos_1d[:, :, None].to(x.dtype) * scale[None, None, :])

    def _action_forward(self, *, attention_mask, position_ids, past_key_values, inputs_embeds, use_cache):
        x = self._pos_encode(inputs_embeds, position_ids[0])
        q = x @ self.wq
        k_new = x @ self.wk
        v_new = x @ self.wv
        if past_key_values is not None:
            k_full = torch.cat((past_key_values.layer.keys, k_new.unsqueeze(1)), dim=2)
            v_full = torch.cat((past_key_values.layer.values, v_new.unsqueeze(1)), dim=2)
            if use_cache:
                past_key_values.layer.keys = k_full
                past_key_values.layer.values = v_full
            else:
                # Deliberately mutate cache in place (like HF DynamicCache) to verify _trim_kv_cache works!
                past_key_values.layer.keys = k_full
                past_key_values.layer.values = v_full
        else:
            k_full = k_new.unsqueeze(1)
            v_full = v_new.unsqueeze(1)
        scores = torch.matmul(q.unsqueeze(1), k_full.transpose(-1, -2)) / (x.shape[-1] ** 0.5)
        scores = scores + attention_mask.to(scores.dtype)
        weights = torch.softmax(scores, dim=-1)
        out = torch.matmul(weights, v_full).squeeze(1) @ self.wo + x
        return SimpleNamespace(last_hidden_state=out, past_key_values=past_key_values if use_cache else None)


class FlowFixture(LeadPR10Planning, nn.Module):
    def __init__(self, hidden=16):
        super().__init__()
        self.lead_pr10 = True
        self.lead_route_mode = "flow_matching"
        self.lead_route_delta_mean = None
        self.lead_route_delta_std = None
        self.lead_route_cond_noise_std = 0.0
        self.lead_route_consistency_weight = 0.1
        self.action_dim, self.action_horizon, self.num_commands = 2, 8, 6
        self.delta_mean, self.delta_std = (1.0, 0.0), (0.8, 0.4)
        self._init_lead_planning(hidden, torch.float32)
        self.action_in_proj = nn.Linear(2, hidden)
        self.action_out_proj = nn.Linear(hidden, 2)
        self.action_time_mlp_in = nn.Linear(2 * hidden, hidden)
        self.action_time_mlp_out = nn.Linear(hidden, hidden)
        self.min_period, self.max_period = 4e-3, 4.0
        self.qwen3_vl_with_expert = AttentionExactExpert(hidden)

    @staticmethod
    def _apply_checkpoint(func, *args):
        return func(*args)

    _embed_flow_tokens = QwenVL3APlanningHead._embed_flow_tokens
    _run_action_expert = QwenVL3APlanningHead._run_action_expert
    _prepare_attention_masks_4d = QwenVL3APlanningHead._prepare_attention_masks_4d
    _project_action_output = QwenVL3APlanningHead._project_action_output
    _trim_kv_cache = staticmethod(QwenVL3APlanningHead._trim_kv_cache)
    _denoise_route_step = QwenVL3APlanningHead._denoise_route_step
    _denoise_step = QwenVL3APlanningHead._denoise_step
    _training_attention_masks = QwenVL3APlanningHead._training_attention_masks
    _forward_frozen_prefix = QwenVL3APlanningHead._forward_frozen_prefix
    _frozen_prefix_attention_mask = QwenVL3APlanningHead._frozen_prefix_attention_mask
    sample_noise = QwenVL3APlanningHead.sample_noise
    norm_delta = QwenVL3APlanningHead.norm_delta
    denorm_delta = QwenVL3APlanningHead.denorm_delta


def check_profile_defaults_and_compat():
    cfg = OmegaConf.load(ROOT / "unidrivevla/config/profile/lead.yaml")
    cfg.delta_mean, cfg.delta_std = [0.1, -0.2], [1.1, 1.5]
    profile = Profile.from_config(cfg)
    assert profile.lead_route_mode == "flow_matching"
    assert profile.lead_route_cond_noise_std == 0.05
    assert profile.lead_route_consistency_weight == 0.1

    # Legacy checkpoints without lead_route_mode must deserialize to regression for backward compatibility.
    legacy_dict = OmegaConf.to_container(cfg, resolve=True)
    legacy_dict.pop("lead_route_mode")
    legacy_profile = Profile.from_config(legacy_dict)
    assert legacy_profile.lead_route_mode == "regression"


def check_no_regression_params():
    fixture = FlowFixture()
    names = set(dict(fixture.named_parameters()))
    for removed in ("route_query", "deterministic_waypoint_query",
                    "deterministic_waypoint_out_proj.weight", "deterministic_waypoint_out_proj.bias"):
        assert removed not in names, f"regression parameter {removed} should not exist in flow_matching mode"
    for expected in ("route_in_proj.weight", "route_time_mlp_in.weight", "route_time_mlp_out.weight",
                     "route_step_embedding", "route_cond_proj.weight", "route_out_proj.weight",
                     "target_speed_query", "target_speed_out_proj.0.weight"):
        assert expected in names, f"missing expected flow_matching parameter {expected}"


def check_train_vs_inference_exact_equivalence():
    """Single-pass 34-token training must match cached multi-step inference identically (even with padded prefix)."""
    torch.manual_seed(42)
    fixture = FlowFixture(hidden=16)
    batch = SimpleNamespace(
        command=torch.tensor([1, 3]),
        ego_status=torch.tensor([[5.0, 0.1, 0.0, 0.0, 0.0, 0.0], [10.0, 0.2, 0.0, 0.0, 0.0, 0.0]]),
        target_points=torch.randn(2, 3, 2) * 10.0,
    )
    bsz, prefix_len, hidden = 2, 3, 16
    cached_pad = torch.tensor([[True, False, True], [True, True, True]])
    base_pos = torch.tensor([[7], [12]])
    prefix_k = torch.randn(bsz, 1, prefix_len, hidden)
    prefix_v = torch.randn(bsz, 1, prefix_len, hidden)

    route_x_t = torch.randn(bsz, N_ROUTE, 2)
    route_t = torch.tensor([0.35, 0.72])
    route_cond = torch.randn(bsz, N_ROUTE, 2)
    traj_x_t = torch.randn(bsz, 8, 2)
    traj_t = torch.tensor([0.25, 0.65])

    # 1. Single-pass 34-token training forward against the same cached prefix KV.
    suffix, pad, marks, mask_2d, offsets = fixture._lead_flow_train_suffix(
        batch, route_x_t, route_t, route_cond, traj_x_t, traj_t, torch.float32)
    assert suffix.shape == (bsz, N_FLOW_SUFFIX, hidden)
    assert pad.shape == (bsz, N_FLOW_SUFFIX) and bool(marks[:, 0].all()) and not bool(marks[:, 1:].any())
    # Verify strict isolation between RouteFlow [5:15] and RouteCond+Speed+Traj [15:34].
    assert not bool(mask_2d[:, 5:15, 15:].any()), "RouteFlow must not attend to RouteCond, Speed, or TrajFlow"
    assert not bool(mask_2d[:, 15:, 5:15].any()), "RouteCond/Speed/TrajFlow must not attend to noisy RouteFlow"
    assert not bool(mask_2d[:, 15:26, 26:].any()), "RouteCond/Speed must not attend to noisy TrajFlow"
    assert bool(mask_2d[:, 26:, 15:26].all()), "TrajFlow must attend to clean RouteCond and TargetSpeed"
    assert torch.equal(offsets[5:15], offsets[15:25]), "RouteFlow and RouteCond must share identical RoPE offsets"

    train_cache = TensorCache(prefix_k.clone(), prefix_v.clone())
    full_mask = torch.cat((cached_pad[:, None, :].expand(bsz, N_FLOW_SUFFIX, prefix_len), mask_2d), dim=2)
    train_pos = torch.stack((base_pos + offsets[None, :],) * 3, dim=0)
    train_out, _, _ = fixture.qwen3_vl_with_expert.forward(
        attention_mask=fixture._prepare_attention_masks_4d(full_mask),
        position_ids=train_pos, past_key_values=train_cache,
        inputs_embeds=[None, None, suffix], use_cache=False,
    )
    train_hidden = train_out[2]
    train_route_v = fixture._project_route_output(train_hidden[:, 5:15])
    train_speed_logits = fixture.target_speed_out_proj(train_hidden[:, 25]).float()
    train_traj_v = fixture._project_action_output(train_hidden[:, 26:34])

    # 2. Cached multi-step inference path (Status -> RouteFlow -> trim -> RouteCond+Speed -> TrajFlow).
    infer_cache = TensorCache(prefix_k.clone(), prefix_v.clone())
    status = fixture._lead_status_tokens(batch, torch.float32)
    status_mask = torch.cat((
        cached_pad[:, None, :].expand(bsz, N_STATUS, prefix_len),
        torch.ones((bsz, N_STATUS, N_STATUS), dtype=torch.bool),
    ), dim=2)
    _, infer_cache = fixture._run_action_expert(status, status_mask, infer_cache, base_pos, use_cache=True)
    pad_after_status = torch.cat((cached_pad, torch.ones((bsz, N_STATUS), dtype=torch.bool)), dim=1)
    pos_after_status = base_pos + N_STATUS

    # Call _denoise_route_step TWICE to verify KV cache trimming discards temp route-flow entries properly!
    _ = fixture._denoise_route_step(pad_after_status, infer_cache, torch.randn_like(route_x_t), route_t, pos_after_status)
    infer_route_v = fixture._denoise_route_step(pad_after_status, infer_cache, route_x_t, route_t, pos_after_status)

    fixture._trim_kv_cache(infer_cache, pad_after_status.shape[1])
    assert infer_cache.get_seq_length() == prefix_len + N_STATUS
    cond_speed = fixture._lead_route_cond_and_speed_tokens(route_cond, torch.float32)
    cond_mask = torch.cat((
        pad_after_status[:, None, :].expand(bsz, N_FLOW_ROUTE_COND, -1),
        torch.ones((bsz, N_FLOW_ROUTE_COND, N_FLOW_ROUTE_COND), dtype=torch.bool),
    ), dim=2)
    cond_hidden, infer_cache = fixture._run_action_expert(
        cond_speed, cond_mask, infer_cache, pos_after_status, use_cache=True)
    infer_speed_logits = fixture.target_speed_out_proj(cond_hidden[:, -1]).float()

    pad_after_cond = torch.cat((pad_after_status, torch.ones((bsz, N_FLOW_ROUTE_COND), dtype=torch.bool)), dim=1)
    pos_after_cond = pos_after_status + N_FLOW_ROUTE_COND
    _ = fixture._denoise_step(batch, pad_after_cond, infer_cache, torch.randn_like(traj_x_t), traj_t, pos_after_cond)
    infer_traj_v = fixture._denoise_step(batch, pad_after_cond, infer_cache, traj_x_t, traj_t, pos_after_cond)

    torch.testing.assert_close(train_route_v, infer_route_v, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(train_speed_logits, infer_speed_logits, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(train_traj_v, infer_traj_v, atol=1e-6, rtol=1e-6)


def check_consistency_geometry_and_gradients():
    fixture = FlowFixture(hidden=16)
    # Straight route from x=2.5 to x=11.5 m along y=0.
    gt_route = torch.stack((torch.tensor([2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5]),
                            torch.zeros(10)), dim=-1).unsqueeze(0)
    # 8 waypoints at 10 m/s (2.5 m..20.0 m): first 4 inside route (<=11.5m), last 4 past route (>11.5m).
    gt_traj = torch.stack((torch.arange(1, 9, dtype=torch.float32) * 2.5, torch.zeros(8)), dim=-1).unsqueeze(0)
    pred_traj = (gt_traj + torch.tensor([[[0.4, 0.6]]])).detach().requires_grad_(True)
    mask = torch.ones(1, 8)
    loss = fixture._lead_route_traj_consistency_loss(pred_traj, gt_traj, mask, gt_route, torch.tensor([0.2]))
    loss.backward()
    grad = pred_traj.grad[0]
    # Points 0..3 (2.5, 5.0, 7.5, 10.0 m) are inside route: pure lateral (y) gradient, ZERO longitudinal (x) gradient!
    torch.testing.assert_close(grad[:4, 0], torch.zeros(4), atol=1e-6, rtol=1e-6)
    assert bool((grad[:4, 1].abs() > 1e-3).all()), "overlapping points must receive lateral alignment gradient"
    # Points 4..7 (12.5, 15.0, 17.5, 20.0 m) are past route endpoint (11.5 m): ZERO gradient!
    torch.testing.assert_close(grad[4:], torch.zeros(4, 2), atol=1e-7, rtol=1e-7)

    # Full training loss & backward across all flow_matching parameters.
    torch.manual_seed(7)
    batch = SimpleNamespace(command=torch.tensor([0, 2]), ego_status=torch.rand(2, 6) * 12,
                            target_points=torch.randn(2, 3, 2) * 15)
    gt_r = gt_route.expand(2, -1, -1).clone()
    r_actions = fixture._norm_route_delta(fixture._lead_route_deltas(gt_r))
    r_noise = torch.randn_like(r_actions)
    r_time = torch.tensor([0.3, 0.7])
    r_x_t = r_time[:, None, None] * r_noise + (1 - r_time[:, None, None]) * r_actions
    r_u_t = r_noise - r_actions
    t_deltas = torch.ones(2, 8, 2) * torch.tensor([1.0, 0.05])
    t_actions = fixture.norm_delta(t_deltas)
    t_noise = torch.randn_like(t_actions)
    t_time = torch.tensor([0.4, 0.6])
    t_x_t = t_time[:, None, None] * t_noise + (1 - t_time[:, None, None]) * t_actions
    suffix, pad, _, mask_2d, offsets = fixture._lead_flow_train_suffix(
        batch, r_x_t, r_time, r_actions, t_x_t, t_time, torch.float32)
    pos = torch.stack((offsets[None, :].expand(2, -1),) * 3, dim=0)
    out, _, _ = fixture.qwen3_vl_with_expert.forward(
        attention_mask=fixture._prepare_attention_masks_4d(mask_2d),
        position_ids=pos, past_key_values=None, inputs_embeds=[None, None, suffix], use_cache=False)
    suffix_out = out[2]
    t_v_pred = fixture._project_action_output(suffix_out[:, -8:])
    pred_t_x0 = t_x_t - t_time[:, None, None] * t_v_pred
    losses = fixture._lead_flow_losses(
        suffix_out, r_actions, r_x_t, r_u_t, r_time, gt_r,
        pred_t_x0, t_deltas, torch.ones(2, 8), t_time,
        torch.tensor([6.0, 0.0]), torch.tensor([False, True]),
    )
    assert set(losses) == {"loss_spatial_route", "loss_target_speed", "loss_route_traj_consistency"}
    total = sum(losses.values()) + (t_v_pred - (t_noise - t_actions)).pow(2).mean()
    assert torch.isfinite(total)
    total.backward()
    for name in ("velocity_encoder", "command_encoder", "tp_encoder", "route_in_proj",
                 "route_time_mlp_in", "route_time_mlp_out", "route_cond_proj", "route_out_proj",
                 "target_speed_out_proj", "action_in_proj", "action_out_proj"):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in getattr(fixture, name).parameters()), (
            f"no gradient reached {name}")
    assert fixture.route_step_embedding.grad is not None and fixture.route_step_embedding.grad.abs().sum() > 0

    # Zero-planning-valid batch must still attach route_out_proj and target_speed_out_proj (DDP-safe).
    fixture.zero_grad()
    dummy_suffix = torch.randn(2, N_FLOW_SUFFIX, 16, requires_grad=True)
    zero_losses = fixture._lead_flow_zero_losses(dummy_suffix)
    assert set(zero_losses) == {"loss_spatial_route", "loss_target_speed", "loss_route_traj_consistency"}
    total_zero = sum(zero_losses.values())
    assert float(total_zero.item()) == 0.0
    total_zero.backward()
    assert fixture.route_out_proj.weight.grad is not None
    assert fixture.target_speed_out_proj[0].weight.grad is not None


def check_e2e_euler_and_output_contract():
    """Verify multi-step Euler route -> clean route cond + speed -> trajectory inference output contract."""
    torch.manual_seed(99)
    fixture = FlowFixture(hidden=16)
    bsz, prefix_len, hidden = 2, 3, 16
    batch = SimpleNamespace(command=torch.tensor([0, 3]), ego_status=torch.rand(bsz, 6) * 8,
                            target_points=torch.randn(bsz, 3, 2) * 10)
    cached_pad = torch.tensor([[True, False, True], [True, True, True]])
    cache = TensorCache(torch.randn(bsz, 1, prefix_len, hidden), torch.randn(bsz, 1, prefix_len, hidden))
    base_pos = torch.tensor([[7], [12]])
    dt_val = torch.tensor(-1.0 / 3, dtype=torch.float32)

    status = fixture._lead_status_tokens(batch, torch.float32)
    st_mask = torch.cat((cached_pad[:, None].expand(bsz, N_STATUS, -1),
                         torch.ones((bsz, N_STATUS, N_STATUS), dtype=torch.bool)), dim=2)
    _, cache = fixture._run_action_expert(status, st_mask, cache, base_pos, use_cache=True)
    cached_pad = torch.cat((cached_pad, torch.ones((bsz, N_STATUS), dtype=torch.bool)), dim=1)
    pos = base_pos + N_STATUS

    r_t = fixture.sample_noise((bsz, N_ROUTE, 2), status.device)
    r_time = torch.tensor(1.0, dtype=torch.float32)
    while r_time >= -dt_val / 2:
        v_r = fixture._denoise_route_step(cached_pad, cache, r_t, r_time.expand(bsz), pos)
        r_t = r_t + dt_val * v_r
        r_time += dt_val
    pred_route = torch.cumsum(fixture._denorm_route_delta(r_t), dim=1)

    fixture._trim_kv_cache(cache, cached_pad.shape[1])
    cond_speed = fixture._lead_route_cond_and_speed_tokens(r_t, torch.float32)
    cs_mask = torch.cat((cached_pad[:, None].expand(bsz, N_FLOW_ROUTE_COND, -1),
                         torch.ones((bsz, N_FLOW_ROUTE_COND, N_FLOW_ROUTE_COND), dtype=torch.bool)), dim=2)
    cs_hidden, cache = fixture._run_action_expert(cond_speed, cs_mask, cache, pos, use_cache=True)
    speed_logits = fixture.target_speed_out_proj(cs_hidden[:, -1]).float()
    cached_pad = torch.cat((cached_pad, torch.ones((bsz, N_FLOW_ROUTE_COND), dtype=torch.bool)), dim=1)
    pos = pos + N_FLOW_ROUTE_COND

    x_t = fixture.sample_noise((bsz, 8, 2), status.device)
    t_time = torch.tensor(1.0, dtype=torch.float32)
    while t_time >= -dt_val / 2:
        v_t = fixture._denoise_step(batch, cached_pad, cache, x_t, t_time.expand(bsz), pos)
        x_t = x_t + dt_val * v_t
        t_time += dt_val
    traj = torch.cumsum(fixture.denorm_delta(x_t), dim=1)
    out = fixture._lead_flow_predictions(pred_route, traj, speed_logits)
    assert out["pred_route"].shape == (bsz, 10, 2) and torch.isfinite(out["pred_route"]).all()
    assert out["pred_waypoints"].shape == (bsz, 8, 2) and torch.equal(out["pred_waypoints"], traj)
    assert out["pred_target_speed_logits"].shape == (bsz, 8)
    torch.testing.assert_close(out["pred_target_speed_distribution"].sum(-1), torch.ones(bsz), atol=1e-6, rtol=1e-6)
    assert out["pred_target_speed_scalar"].shape == (bsz,) and bool((out["pred_target_speed_scalar"] >= 0).all())
    assert out["plan_speed_5hz"] is None and out["plan_spat_2m"] is None


def check_lead_evaluator_and_infer_restore():
    gt_route = np.column_stack((np.arange(1, 11, dtype=np.float32), np.zeros(10, dtype=np.float32)))
    pred_route = gt_route + np.array([[0.0, 0.5]], dtype=np.float32)
    pred = {
        "pred_traj": np.column_stack((np.arange(1, 9, dtype=np.float32), np.zeros((8, 2), dtype=np.float32))),
        "pred_route": pred_route,
        "pred_target_speed_scalar": np.float32(7.5),
    }
    info = {
        "trajectory": np.zeros((8, 3), dtype=np.float32),
        "mask": np.ones(8, dtype=np.float32),
        "sample_interval_us": 250_000,
        "route": gt_route,
        "target_speed": 6.0,
    }
    extra = lead_extra_metrics([("tok0", pred, info)])
    assert abs(extra["route_ADE"] - 0.5) < 1e-6 and abs(extra["route_FDE"] - 0.5) < 1e-6
    assert abs(extra["target_speed_MAE"] - 1.5) < 1e-6

    evaluator = LEADEvaluator(OmegaConf.create({"data_loader": "lead"}), OmegaConf.create({}), Path(tempfile.gettempdir()))
    scored = evaluator.score([("tok0", pred, info)])
    assert scored["lead/L2_1s"] == 4.0 and scored["lead/L2_2s"] == 8.0
    assert abs(scored["lead/route_ADE"] - 0.5) < 1e-6 and abs(scored["lead/target_speed_MAE"] - 1.5) < 1e-6

    # Verify infer.py resolves cfg.profile from checkpoint metadata even without LEAD_DELTA_MEAN/STD in env.
    from dataclasses import asdict
    from hydra import compose, initialize_config_dir

    lead_prof = OmegaConf.load(ROOT / "unidrivevla/config/profile/lead.yaml")
    lead_prof.delta_mean, lead_prof.delta_std = [0.5, 0.0], [0.9, 0.4]
    saved_agent = {
        "_target_": "unidrivevla.adapters.unidrivevla.UniDriveVLAPolicy",
        "profile": asdict(Profile.from_config(lead_prof)),
        "vlm_path": "/tmp/unused",
        "with_motion": True,
    }
    with tempfile.TemporaryDirectory(prefix="unidrivevla-lead-infer-") as tmp:
        ckpt = Path(tmp) / "lead_stage2.ckpt"
        torch.save({"state_dict": {"w": torch.zeros(1)}, "agent_config": saved_agent}, ckpt)
        clean_env = {k: v for k, v in os.environ.items() if not k.startswith("LEAD_")}
        with patch.dict(os.environ, clean_env, clear=True):
            with initialize_config_dir(config_dir=str(ROOT / "unidrivevla/config"), version_base=None):
                cfg = compose("train", overrides=["data=lead", f"agent.checkpoint_path={ckpt}"])
            assert restore_checkpoint_agent_config(cfg, ckpt) is True
            resolved = OmegaConf.to_container(cfg, resolve=True)
            assert resolved["profile"]["lead_route_mode"] == "flow_matching"
            assert resolved["profile"]["delta_mean"] == [0.5, 0.0]
            assert resolved["lead"]["trajectory_stats_path"] is None


if __name__ == "__main__":
    check_profile_defaults_and_compat()
    check_no_regression_params()
    check_train_vs_inference_exact_equivalence()
    check_consistency_geometry_and_gradients()
    check_e2e_euler_and_output_contract()
    check_lead_evaluator_and_infer_restore()
    print("OK: LEAD Cascaded Route Flow Matching, train/eval exact equivalence, overlap-masked lateral consistency, "
          "upgraded route/speed evaluator, and infer.py checkpoint restoration")
