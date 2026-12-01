"""CPU checks for LEAD Joint Coupled Flow Matching, arc-length heading geometry, train/eval equivalence, and metrics."""

import math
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
    DEFAULT_ROUTE_ARC_LENGTHS,
    LeadPR10Planning,
    N_FLOW_JOINT,
    N_FLOW_STABLE,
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
from unidrivevla.models.unidrivevla.dense_heads.utils import make_att_2d_masks  # noqa: E402


class TensorCache:
    """Minimal KV cache storing real K/V tensors so cached vs single-pass attention can be compared exactly."""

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
            # Mutate in place even when use_cache=False (matching HF DynamicCache) to test _trim_kv_cache!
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
    def __init__(self, hidden=16, inference_seed=0):
        super().__init__()
        self.lead_pr10 = True
        self.lead_route_mode = "flow_matching"
        self.lead_route_arc_lengths = None
        self.lead_route_angle_mean = None
        self.lead_route_angle_std = None
        self.lead_route_consistency_weight = 0.1
        self.lead_inference_seed = inference_seed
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
    _denoise_lead_joint_step = QwenVL3APlanningHead._denoise_lead_joint_step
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
    assert profile.lead_route_consistency_weight == 0.1
    assert profile.lead_inference_seed == 0

    # Legacy checkpoints without lead_route_mode must deserialize to regression for backward compatibility.
    legacy_dict = OmegaConf.to_container(cfg, resolve=True)
    legacy_dict.pop("lead_route_mode")
    legacy_profile = Profile.from_config(legacy_dict)
    assert legacy_profile.lead_route_mode == "regression"


def check_no_regression_params_and_arc_length_bijection():
    fixture = FlowFixture()
    names = set(dict(fixture.named_parameters()))
    for removed in ("route_query", "deterministic_waypoint_query", "route_cond_proj.weight",
                    "deterministic_waypoint_out_proj.weight", "deterministic_waypoint_out_proj.bias"):
        assert removed not in names, f"unexpected parameter {removed} in joint flow_matching mode"
    for expected in ("route_in_proj.weight", "route_time_mlp_in.weight", "route_time_mlp_out.weight",
                     "route_step_embedding", "route_out_proj.weight",
                     "target_speed_query", "target_speed_out_proj.0.weight"):
        assert expected in names, f"missing expected flow_matching parameter {expected}"
    assert fixture.route_in_proj.in_features == 1 and fixture.route_out_proj.out_features == 1
    assert fixture.route_out_proj.weight.dtype == torch.float32
    # Buffers must be non-persistent so stats never drift across checkpoint loads.
    state_keys = set(fixture.state_dict())
    assert not (state_keys & {"route_arc_lengths", "route_angle_mean", "route_angle_std"})

    # Verify exact arc-length bijection including sharp >180 deg U-turn unwrapping!
    lens = torch.tensor(DEFAULT_ROUTE_ARC_LENGTHS, dtype=torch.float32)
    thetas = torch.stack((
        torch.linspace(0.0, 0.75, N_ROUTE),               # moderate right curve
        torch.linspace(0.2, 3.8, N_ROUTE),                # >180 deg U-turn crossing +pi -> -pi
    ), dim=0)
    deltas = torch.stack((lens * torch.cos(thetas), lens * torch.sin(thetas)), dim=-1)
    routes = torch.cumsum(deltas, dim=1)
    extracted = fixture._lead_route_angles(routes)
    torch.testing.assert_close(extracted.squeeze(-1), thetas, atol=1e-5, rtol=1e-5)
    reconstructed = fixture._route_points_from_angles(fixture._denorm_route_angle(fixture._norm_route_angle(extracted)))
    torch.testing.assert_close(reconstructed, routes, atol=1e-5, rtol=1e-5)


def check_train_vs_inference_exact_equivalence():
    """Single-pass 24-token training must match cached 6+18 joint inference identically (even with padded prefix)."""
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

    route_x_t = torch.randn(bsz, N_ROUTE, 1)
    traj_x_t = torch.randn(bsz, 8, 2)
    shared_t = torch.tensor([0.35, 0.72])

    # 1. Single-pass 24-token training forward against the same cached prefix KV.
    suffix, pad, marks = fixture._lead_flow_train_suffix(batch, route_x_t, traj_x_t, shared_t, torch.float32)
    assert suffix.shape == (bsz, N_FLOW_SUFFIX, hidden)
    assert pad.shape == (bsz, N_FLOW_SUFFIX)
    suffix_2d = make_att_2d_masks(pad, marks)
    # Verify exact block-causal structure: Status [0:5] isolated from Speed/Flow; Speed [5] isolated from Flow [6:24];
    # RouteFlow [6:16] and TrajFlow [16:24] attend to Status, Speed, and bidirectionally to each other!
    assert not bool(suffix_2d[:, :N_STATUS, N_STATUS:].any()), "Status must not attend to TargetSpeed or Flow"
    assert not bool(suffix_2d[:, N_STATUS:N_FLOW_STABLE, N_FLOW_STABLE:].any()), "TargetSpeed must not attend to Flow"
    assert bool(suffix_2d[:, N_FLOW_STABLE:, :].all()), "Joint Route+Traj Flow must attend to Status, Speed, and each other"

    train_cache = TensorCache(prefix_k.clone(), prefix_v.clone())
    full_mask = torch.cat((cached_pad[:, None, :].expand(bsz, N_FLOW_SUFFIX, prefix_len), suffix_2d), dim=2)
    offsets = torch.arange(1, N_FLOW_SUFFIX + 1)
    train_pos = torch.stack((base_pos + offsets[None, :],) * 3, dim=0)
    train_out, _, _ = fixture.qwen3_vl_with_expert.forward(
        attention_mask=fixture._prepare_attention_masks_4d(full_mask),
        position_ids=train_pos, past_key_values=train_cache,
        inputs_embeds=[None, None, suffix], use_cache=False,
    )
    train_hidden = train_out[2]
    train_speed_logits = fixture.target_speed_out_proj(train_hidden[:, N_STATUS]).float()
    train_route_v = fixture._project_route_output(train_hidden[:, N_FLOW_STABLE:N_FLOW_STABLE + N_ROUTE])
    train_traj_v = fixture._project_action_output(train_hidden[:, -8:])

    # 2. Cached inference path: Step 1 cache [Status(5), TargetSpeed(1)], Step 2 joint [RouteFlow(10), TrajFlow(8)].
    infer_cache = TensorCache(prefix_k.clone(), prefix_v.clone())
    stable = fixture._lead_flow_stable_tokens(batch, torch.float32)
    stable_pad, stable_marks = fixture._lead_flow_suffix_masks(stable)
    stable_mask = torch.cat((
        cached_pad[:, None, :].expand(bsz, N_FLOW_STABLE, prefix_len),
        make_att_2d_masks(stable_pad, stable_marks),
    ), dim=2)
    stable_hidden, infer_cache = fixture._run_action_expert(stable, stable_mask, infer_cache, base_pos, use_cache=True)
    infer_speed_logits = fixture.target_speed_out_proj(stable_hidden[:, N_STATUS]).float()
    pad_after_stable = torch.cat((cached_pad, stable_pad), dim=1)
    pos_after_stable = base_pos + N_FLOW_STABLE

    # Call _denoise_lead_joint_step TWICE to prove _trim_kv_cache cleanly resets temporary 18-token KV entries!
    _ = fixture._denoise_lead_joint_step(
        pad_after_stable, infer_cache, torch.randn_like(route_x_t), torch.randn_like(traj_x_t), shared_t, pos_after_stable)
    infer_route_v, infer_traj_v = fixture._denoise_lead_joint_step(
        pad_after_stable, infer_cache, route_x_t, traj_x_t, shared_t, pos_after_stable)

    torch.testing.assert_close(train_speed_logits, infer_speed_logits, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(train_route_v, infer_route_v, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(train_traj_v, infer_traj_v, atol=1e-6, rtol=1e-6)


def check_bidirectional_consistency_and_gradients():
    fixture = FlowFixture(hidden=16)
    gt_route = torch.stack((torch.tensor([2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5]),
                            torch.zeros(10)), dim=-1).unsqueeze(0)
    # 8 waypoints at 10 m/s (2.5 m..20.0 m): first 4 inside route (<=11.5m), last 4 past route (>11.5m).
    gt_traj = torch.stack((torch.arange(1, 9, dtype=torch.float32) * 2.5, torch.zeros(8)), dim=-1).unsqueeze(0)
    mask = torch.ones(1, 8)

    # Exact zero loss at ground truth.
    zero_at_gt = fixture._lead_route_traj_consistency_loss(gt_traj, gt_route, gt_traj, mask, gt_route, torch.tensor([0.2]))
    assert float(zero_at_gt.item()) == 0.0

    # Bidirectional lateral gradient check: perturb traj by (+0.4, +0.6) and route by (-0.2, -0.3).
    pred_traj = (gt_traj + torch.tensor([[[0.4, 0.6]]])).detach().requires_grad_(True)
    pred_route = (gt_route + torch.tensor([[[-0.2, -0.3]]])).detach().requires_grad_(True)
    loss = fixture._lead_route_traj_consistency_loss(pred_traj, pred_route, gt_traj, mask, gt_route, torch.tensor([0.2]))
    loss.backward()
    g_traj = pred_traj.grad[0]
    g_route = pred_route.grad[0]
    # Overlapping traj points [0:4]: pure lateral (y) gradient, ZERO longitudinal (x) gradient!
    torch.testing.assert_close(g_traj[:4, 0], torch.zeros(4), atol=1e-6, rtol=1e-6)
    assert bool((g_traj[:4, 1].abs() > 1e-3).all()), "overlapping traj points must receive lateral gradient"
    # Out-of-range traj points [4:8]: ZERO gradient!
    torch.testing.assert_close(g_traj[4:], torch.zeros(4, 2), atol=1e-7, rtol=1e-7)
    # Predicted route also receives strictly lateral (y) gradient and ZERO longitudinal (x) gradient!
    torch.testing.assert_close(g_route[:, 0], torch.zeros(10), atol=1e-6, rtol=1e-6)
    assert bool((g_route[:, 1].abs().sum() > 1e-3)), "pred_route must receive bidirectional lateral consistency gradient"

    # Full training loss & backward across all flow_matching parameters.
    torch.manual_seed(7)
    batch = SimpleNamespace(command=torch.tensor([0, 2]), ego_status=torch.rand(2, 6) * 12,
                            target_points=torch.randn(2, 3, 2) * 15)
    gt_r = gt_route.expand(2, -1, -1).clone()
    r_actions = fixture._norm_route_angle(fixture._lead_route_angles(gt_r))
    r_noise = torch.randn_like(r_actions)
    shared_t = torch.tensor([0.3, 0.7])
    r_x_t = shared_t[:, None, None] * r_noise + (1 - shared_t[:, None, None]) * r_actions
    r_u_t = r_noise - r_actions
    t_deltas = torch.ones(2, 8, 2) * torch.tensor([1.0, 0.05])
    t_actions = fixture.norm_delta(t_deltas)
    t_noise = torch.randn_like(t_actions)
    t_x_t = shared_t[:, None, None] * t_noise + (1 - shared_t[:, None, None]) * t_actions
    suffix, pad, marks = fixture._lead_flow_train_suffix(batch, r_x_t, t_x_t, shared_t, torch.float32)
    pos = torch.stack((torch.arange(1, N_FLOW_SUFFIX + 1)[None, :].expand(2, -1),) * 3, dim=0)
    out, _, _ = fixture.qwen3_vl_with_expert.forward(
        attention_mask=fixture._prepare_attention_masks_4d(make_att_2d_masks(pad, marks)),
        position_ids=pos, past_key_values=None, inputs_embeds=[None, None, suffix], use_cache=False)
    suffix_out = out[2]
    t_v_pred = fixture._project_action_output(suffix_out[:, -8:])
    pred_t_x0 = t_x_t - shared_t[:, None, None] * t_v_pred
    losses = fixture._lead_flow_losses(
        suffix_out, r_actions, r_x_t, r_u_t, shared_t, gt_r,
        pred_t_x0, t_deltas, torch.ones(2, 8),
        torch.tensor([6.0, 0.0]), torch.tensor([False, True]),
    )
    assert set(losses) == {"loss_spatial_route", "loss_target_speed", "loss_route_traj_consistency"}
    total = sum(losses.values()) + (t_v_pred - (t_noise - t_actions)).pow(2).mean()
    assert torch.isfinite(total)
    total.backward()
    for name in ("velocity_encoder", "command_encoder", "tp_encoder", "route_in_proj",
                 "route_time_mlp_in", "route_time_mlp_out", "route_out_proj",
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


def check_deterministic_euler_and_arc_lengths():
    """Verify deterministic ODE inference (zero 20 Hz PID jitter), exact arc lengths, and output contract."""
    torch.manual_seed(99)
    fixture = FlowFixture(hidden=16, inference_seed=0)
    bsz, prefix_len, hidden = 2, 3, 16
    batch = SimpleNamespace(command=torch.tensor([0, 3]), ego_status=torch.rand(bsz, 6) * 8,
                            target_points=torch.randn(bsz, 3, 2) * 10)
    cached_pad_init = torch.tensor([[True, False, True], [True, True, True]])
    prefix_k = torch.randn(bsz, 1, prefix_len, hidden)
    prefix_v = torch.randn(bsz, 1, prefix_len, hidden)
    base_pos = torch.tensor([[7], [12]])
    dt_val = torch.tensor(-1.0 / 3, dtype=torch.float32)

    def run_once():
        cache = TensorCache(prefix_k.clone(), prefix_v.clone())
        stable = fixture._lead_flow_stable_tokens(batch, torch.float32)
        st_pad, st_marks = fixture._lead_flow_suffix_masks(stable)
        st_mask = torch.cat((cached_pad_init[:, None].expand(bsz, N_FLOW_STABLE, -1),
                             make_att_2d_masks(st_pad, st_marks)), dim=2)
        st_hidden, cache = fixture._run_action_expert(stable, st_mask, cache, base_pos, use_cache=True)
        speed_logits = fixture.target_speed_out_proj(st_hidden[:, N_STATUS]).float()
        cached_pad = torch.cat((cached_pad_init, st_pad), dim=1)
        pos = base_pos + N_FLOW_STABLE

        r_t = fixture._lead_flow_sample_noise((bsz, N_ROUTE, 1), stable.device, seed_offset=0)
        x_t = fixture._lead_flow_sample_noise((bsz, 8, 2), stable.device, seed_offset=1)
        t_cur = torch.tensor(1.0, dtype=torch.float32)
        while t_cur >= -dt_val / 2:
            v_r, v_t = fixture._denoise_lead_joint_step(cached_pad, cache, r_t, x_t, t_cur.expand(bsz), pos)
            r_t = r_t + dt_val * v_r
            x_t = x_t + dt_val * v_t
            t_cur += dt_val
        pred_route = fixture._route_points_from_angles(fixture._denorm_route_angle(r_t))
        traj = torch.cumsum(fixture.denorm_delta(x_t), dim=1)
        return fixture._lead_flow_predictions(pred_route, traj, speed_logits)

    # Perturb global RNG between two calls; deterministic lead_inference_seed=0 must yield bitwise-identical outputs!
    torch.manual_seed(1)
    out1 = run_once()
    torch.manual_seed(123456)
    out2 = run_once()
    assert torch.equal(out1["pred_route"], out2["pred_route"])
    assert torch.equal(out1["pred_waypoints"], out2["pred_waypoints"])
    assert torch.equal(out1["pred_target_speed_logits"], out2["pred_target_speed_logits"])

    # Exact constant arc-length [2.5, 1.0, ..., 1.0] guaranteed on every sample!
    pr = out1["pred_route"]
    step_deltas = torch.cat((pr[:, :1], pr[:, 1:] - pr[:, :-1]), dim=1)
    step_lens = torch.linalg.norm(step_deltas, dim=-1)
    expected_lens = torch.tensor(DEFAULT_ROUTE_ARC_LENGTHS, dtype=torch.float32).unsqueeze(0).expand(bsz, -1)
    torch.testing.assert_close(step_lens, expected_lens, atol=1e-5, rtol=1e-5)

    assert pr.shape == (bsz, 10, 2) and torch.isfinite(pr).all()
    assert out1["pred_waypoints"].shape == (bsz, 8, 2)
    assert out1["pred_target_speed_logits"].shape == (bsz, 8)
    torch.testing.assert_close(out1["pred_target_speed_distribution"].sum(-1), torch.ones(bsz), atol=1e-6, rtol=1e-6)
    assert out1["pred_target_speed_scalar"].shape == (bsz,) and bool((out1["pred_target_speed_scalar"] >= 0).all())
    assert out1["plan_speed_5hz"] is None and out1["plan_spat_2m"] is None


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
            assert resolved["profile"]["lead_inference_seed"] == 0
            assert resolved["profile"]["delta_mean"] == [0.5, 0.0]
            assert resolved["lead"]["trajectory_stats_path"] is None


if __name__ == "__main__":
    check_profile_defaults_and_compat()
    check_no_regression_params_and_arc_length_bijection()
    check_train_vs_inference_exact_equivalence()
    check_bidirectional_consistency_and_gradients()
    check_deterministic_euler_and_arc_lengths()
    check_lead_evaluator_and_infer_restore()
    print("OK: LEAD Joint Coupled Flow Matching, exact arc-length heading geometry, train/eval exact equivalence, "
          "bidirectional overlap-masked lateral consistency, deterministic ODE inference, and infer.py restoration")
