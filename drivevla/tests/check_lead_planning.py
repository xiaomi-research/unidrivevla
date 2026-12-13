"""CPU differential checks against unmodified methods from LEAD upstream (5fce121)."""

import ast
import json
import math
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from drivevla.adapters.unidrivevla import Profile, prepare_sample
from drivevla.data.lead_infos import Infos, LeadInfosDataset, read_action_stats
from drivevla.data.lead_contract import LEAD_CAMERA_CALIBRATION, NAV_FIELDS, VIEWS
from drivevla.models.unidrivevla.dense_heads.constants import OPENPI_ATTENTION_MASK_VALUE, select_prompts
from drivevla.models.unidrivevla.dense_heads.lead_planning import LeadPlanningMixin, N_STABLE
from drivevla.models.unidrivevla.dense_heads.qwenvl3_vla_planning_head import DrivingBatch, QwenVL3APlanningHead
from drivevla.models.unidrivevla.dense_heads.unidrivevla_vlm_qwenvl3 import Qwen3VLWithExpertModel
from drivevla.models.unidrivevla.dense_heads.utils import create_sinusoidal_pos_embedding, make_att_2d_masks

UPSTREAM_SCORER_REV = "5fce121f4bf04eaf7e109880d4f26eed62c0eed0"
ACTION_REF = "lead/Bench2Drive/projects/mmdet3d_plugin/models/vla/qwenvl3_vla_planning_head.py"
DATA_REF = "lead/Bench2Drive/lead_stage1_plugin/lead_dataset.py"
CFG_REF = "lead/Bench2Drive/projects/configs/unidrivevla_lead_stage1_unified_2b.py"


def reference(path):
    return ast.parse(subprocess.check_output(
        ["git", "show", f"{UPSTREAM_SCORER_REV}:{path}"], cwd=ROOT, encoding="utf-8"))


def reference_class(path, name, methods, parent=object):
    source = next(node for node in reference(path).body if isinstance(node, ast.ClassDef) and node.name == name)
    body = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in methods]
    assert len(body) == len(methods)
    tree = ast.Module(body=[ast.ClassDef(name="Reference", bases=[ast.Name(id="Parent", ctx=ast.Load())],
                                       keywords=[], body=body, decorator_list=[])], type_ignores=[])
    namespace = dict(globals(), Parent=parent)
    exec(compile(ast.fix_missing_locations(tree), f"{UPSTREAM_SCORER_REV}:{path}", "exec"), namespace)
    return namespace["Reference"]


class Cache:
    def __init__(self, length):
        self.length = length

    def get_seq_length(self):
        return self.length


class DummyExpert:
    """Use identical deterministic expert outputs, sensitive to masks and positions, on both sides."""
    forward = Qwen3VLWithExpertModel.forward

    def __init__(self, weight):
        self.qwen3_vl = SimpleNamespace(language_model=SimpleNamespace(layers=[
            SimpleNamespace(self_attn=SimpleNamespace(q_proj=SimpleNamespace(weight=weight)))]))
        self.cast_stream_dtype = False
        self.qwen3_action_expert = SimpleNamespace(config=SimpleNamespace(), forward=self._action_forward)

    def _action_forward(self, *, attention_mask, position_ids, past_key_values, inputs_embeds, use_cache):
        x = inputs_embeds + position_ids[0, :, :, None].to(inputs_embeds) / 73
        x = x + (attention_mask < 0).sum(dim=-1).squeeze(1).unsqueeze(-1).to(x) / 91
        allowed = (attention_mask[:, 0, :, -x.shape[1]:] == 0).to(x)
        x = x + torch.bmm(allowed, x) / (7 + allowed.sum(-1, keepdim=True))
        cache = Cache(past_key_values.get_seq_length() + x.shape[1]) if use_cache else None
        return SimpleNamespace(last_hidden_state=x, past_key_values=cache)


class Fixture(LeadPlanningMixin, nn.Module):
    def __init__(self):
        super().__init__()
        self.is_lead, self.action_dim, self.action_horizon, self.num_commands = True, 2, 8, 6
        self._init_lead_planning(16, torch.float32)
        self.planning_status_layout, self.planning_query_layout = "tfv6_5token", "action_expert"
        self.velocity_normalization, self.route_points_prediction = 25.0, 10
        self.planning_token_layout = SimpleNamespace(status=slice(0, 5), route=slice(5, 15),
                                                     waypoint=slice(15, 23), speed=23, flow=slice(24, 32),
                                                     total_tokens=32)
        self.aux_route_loss_weight = self.aux_target_speed_loss_weight = self.deterministic_waypoint_loss_weight = 1.0
        self.action_in_proj, self.action_out_proj = nn.Linear(2, 16), nn.Linear(16, 2)
        self.action_time_mlp_in, self.action_time_mlp_out = nn.Linear(32, 16), nn.Linear(16, 16)
        self.min_period, self.max_period = 4e-3, 4.0
        self.qwen3_vl_with_expert = DummyExpert(self.action_in_proj.weight)

    @staticmethod
    def _apply_checkpoint(func, *args):
        return func(*args)

    @staticmethod
    def _unwrap_aux_target(value):
        return value

    _embed_flow_tokens = QwenVL3APlanningHead._embed_flow_tokens
    _run_action_expert = QwenVL3APlanningHead._run_action_expert
    _prepare_attention_masks_4d = QwenVL3APlanningHead._prepare_attention_masks_4d
    _project_action_output = QwenVL3APlanningHead._project_action_output
    _trim_kv_cache = staticmethod(QwenVL3APlanningHead._trim_kv_cache)
    _denoise_step = QwenVL3APlanningHead._denoise_step


def assert_same(left, right):
    torch.testing.assert_close(left, right, atol=1e-7, rtol=1e-7)


def check_action():
    cls = reference_class(ACTION_REF, "QwenVL3APlanningHead", {
        "_build_status_tokens", "_embed_stable_planning_tokens", "_decode_action_expert_stable_planning",
        "_encode_target_speed_two_hot", "_decode_target_speed", "_compute_aux_planning_losses",
        "_embed_flow_tokens", "_infer_stable_planning", "_denoise_flow_step", "embed_suffix",
    }, Fixture)
    torch.manual_seed(37)
    live, ref = Fixture(), cls()
    ref.load_state_dict(live.state_dict(), strict=True)
    batch = SimpleNamespace(command=torch.tensor([0, 4]), ego_status=torch.rand(2, 6) * 14,
                            target_points=torch.randn(2, 3, 2) * 17)
    ask = {"dtype": torch.float32, "ego_status_pred": torch.full((2, 6), 99.), "use_gt": False}
    assert_same(live._lead_status_tokens(batch, torch.float32), ref._build_status_tokens(batch, **ask))
    stable = live._lead_stable_tokens(batch, torch.float32)
    assert stable.shape == (2, 24, 16)
    assert_same(stable, ref._embed_stable_planning_tokens(
        batch, batch_size=2, device=stable.device, dtype=stable.dtype))
    noise, time = torch.randn(2, 8, 2), torch.tensor([0.6, 0.7])
    suffix = torch.cat((stable, live._embed_flow_tokens(noise, time, stable.dtype)), dim=1)
    expected_suffix, expected_pad, expected_marks = ref.embed_suffix(batch, noise, time)
    assert_same(suffix, expected_suffix)
    pad, marks = live._lead_suffix_masks(suffix)
    assert torch.equal(pad, expected_pad) and torch.equal(marks, expected_marks)

    cached = torch.tensor([[True, False, True], [True, True, True]])
    positions = torch.tensor([[7], [12]])
    stable_pad, stable_marks = live._lead_suffix_masks(stable)
    mask = torch.cat((cached[:, None].expand(2, N_STABLE, -1),
                      make_att_2d_masks(stable_pad, stable_marks)), dim=2)
    hidden, cache = live._run_action_expert(stable, mask, Cache(3), positions, use_cache=True)
    plan = live._lead_predictions(hidden)
    route, waypoints, _, logits, dist, speed, ref_cache, ref_pad, ref_pos = ref._infer_stable_planning(
        batch, cached, Cache(3), positions)
    for key, expected in zip(("pred_route", "pred_waypoints", "pred_target_speed_logits",
                              "pred_target_speed_distribution", "pred_target_speed_scalar"),
                             (route, waypoints, logits, dist, speed)):
        assert_same(plan[key], expected)
    live_out = live._denoise_step(batch, torch.cat((cached, stable_pad), dim=1), cache,
                                  noise, time, positions + N_STABLE)
    assert_same(live_out, ref._denoise_flow_step(ref_pad, ref_cache, noise, time, ref_pos))

    speed_gt = torch.tensor([5.2, 20.3])
    brake = torch.tensor([False, True])
    assert_same(live._lead_speed_labels(speed_gt, brake), ref._encode_target_speed_two_hot(speed_gt, brake))
    labels = dict(gt_route=torch.randn_like(route), gt_target_speed=speed_gt, gt_brake=brake)
    loss = live._lead_planning_losses(plan["pred_route"], plan["pred_waypoints"],
                                     plan["pred_target_speed_logits"], labels["gt_route"], noise, speed_gt, brake)
    baseline_loss = ref._compute_aux_planning_losses(route, waypoints, logits, labels, gt_ego_fut_trajs=noise)
    for key, value in loss.items():
        assert_same(value, baseline_loss[key])
    sum(loss.values()).backward()
    for name in ("velocity_encoder", "command_encoder", "tp_encoder", "route_out_proj",
                 "deterministic_waypoint_out_proj", "target_speed_out_proj"):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in getattr(live, name).parameters())


def check_data():
    import cv2
    from omegaconf import OmegaConf

    ref = reference_class(DATA_REF, "LeadDataset", {
        "_camera_to_ego_matrix", "_camera_intrinsic", "invert_pose", "_sparse4d_to_lead_ego_matrix", "_camera_mats",
    })()
    cfg = OmegaConf.load(ROOT/"drivevla/config/profile/lead.yaml")
    with patch.dict(os.environ, {"LEAD_DELTA_MEAN": "[0.1,-0.2]", "LEAD_DELTA_STD": "[1.1,1.5]"}):
        from hydra.utils import instantiate
        resolved = instantiate(cfg, _convert_="all")
        assert resolved["delta_mean"] == [0.1, -0.2] and resolved["delta_std"] == [1.1, 1.5]
    cfg.delta_mean, cfg.delta_std = [0.1, -0.2], [1.1, 1.5]
    profile = Profile.from_config(cfg)
    assert profile.cameras == list(VIEWS) and profile.image_hw == [384, 384] and len(profile.status_layout) == 6
    prompts = {n.targets[0].id: ast.literal_eval(n.value) for n in reference(CFG_REF).body
               if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
               and n.targets[0].id in {"lead_system_prompt", "lead_user_prompt_template"}}
    assert select_prompts(profile.prompt_style, profile.horizon) == (
        prompts["lead_system_prompt"], prompts["lead_user_prompt_template"])
    with tempfile.TemporaryDirectory(prefix="drivevla-lead-planning-") as d:
        root = Path(d)
        strip = np.zeros((384, 1152, 3), dtype=np.uint8)
        for i, color in enumerate(([3, 15, 220], [75, 125, 3], [28, 36, 44])):
            strip[:, 384*i:384*(i+1)] = color
        assert cv2.imwrite(str(root/"strip.png"), strip)
        row = dict(folder="Town01/route", frame_idx=20, timestamp=1., town_name="Town01", image_path="strip.png",
                   lead_stage1_infos_version=14, planning_coord_system="lead_forward_lateral",
                   perception_coord_system="sparse4d_lateral_forward",
                   sensor_information={"camera_calibration": LEAD_CAMERA_CALIBRATION},
                   lidar2global=np.eye(4), ego_status=np.arange(6, dtype=np.float32),
                   ego_status_mask=np.ones(6, dtype=np.float32), gt_ego_fut_cmd=[0,1,0,0,0,0],
                   gt_ego_fut_trajs_4hz=np.tile([1.,0.15], (8,1)).astype(np.float32),
                   gt_ego_fut_masks_4hz=np.ones(8, dtype=np.float32), gt_route=np.ones((10,2),np.float32),
                   gt_target_speed=[6.5], gt_brake=[0],
                   gt_boxes=[[3., 2., 0., 4., 2., 1.5, 0., 3.25, -1.5],
                             [4., 1., 0., 1., 1., 1.7, 0., 0., .75],
                             [2., 1., 4., 1., 1., 1., 0., 2., 1.]], gt_names=["car", "pedestrian", "car"])
        row.update(dict(zip(NAV_FIELDS, ([1., -1.],[4.,2.],[9.,3.]))))
        for name, item in (("infos.pkl",[row]), ("maps.pkl",{"Town01": {
            key: [] for key in ("lane_sample_points","lane_types","lane_points","lane_ids","lane_topos",
                                "trigger_volumes_points","trigger_volumes_types")}})):
            (root/name).write_bytes(pickle.dumps(item))
        manifest = dict(lead_sharded_infos_version=1, shards=[{"file": "infos.pkl", "length": 1}],
                        num_samples=1, folder_names=[row["folder"]], folder_ids=[0], frame_idxs=[row["frame_idx"]])
        (root/"sharded.pkl").write_bytes(pickle.dumps(manifest))
        v15 = {**row, "lead_stage1_infos_version": 15}
        (root/"v15.pkl").write_bytes(pickle.dumps([v15]))
        assert Infos(root/"v15.pkl", expected_version=15)[0]["frame_idx"] == row["frame_idx"]
        try:
            Infos(root/"v15.pkl", expected_version=14)
        except ValueError as exc:
            assert "row 0 has version 15" in str(exc)
        else:
            raise AssertionError("accepted v15 labels with v14 normalization")
        stats_path = root / "lead_trajectory_stats.json"
        stats_path.write_text(json.dumps(dict(stats_version=7, lead_stage1_infos_version=15,
                                              planning_horizon_steps=8, planning_freq_hz=4.0,
                                              delta_mu=[0.1, -0.2], delta_std=[1.1, 1.5])), encoding="utf-8")
        assert read_action_stats(stats_path) == ([0.1, -0.2], [1.1, 1.5], 15)
        dataset = LeadInfosDataset(root/"sharded.pkl", root, root/"maps.pkl")
        assert dataset.sequences() == [[0]]
        features, targets, token = dataset[0]
        from drivevla.data.sample import check_sample
        assert check_sample(features, targets, is_lead=True) == []
        inputs, labels = prepare_sample(features, targets, profile)
        np.testing.assert_array_equal(targets["box_velocity"], np.asarray(row["gt_boxes"])[:, 7:9])
        np.testing.assert_array_equal(labels["gt_bboxes_3d"][labels["box_mask"].bool()].numpy(),
                                      np.asarray(row["gt_boxes"][:2], np.float32))
        _, expected_proj, _, _ = ref._camera_mats(row)
        np.testing.assert_allclose(inputs["projection_mat"], np.stack(expected_proj), rtol=1e-6, atol=1e-5)
        assert inputs["img"].shape == (3, 3, 384, 384)
        np.testing.assert_equal(inputs["img"][1, :, 0, 0].numpy(), strip[0, 384])
        np.testing.assert_equal(inputs["gt_ego_fut_cmd"].numpy(), row["gt_ego_fut_cmd"])
        assert inputs["ego_status"].shape == (6,)
        for key in NAV_FIELDS:
            np.testing.assert_equal(inputs[key].numpy(), row[key])
        assert_same(labels["gt_ego_fut_trajs"], torch.from_numpy(row["gt_ego_fut_trajs_4hz"]))
        assert_same(labels["gt_route"], torch.from_numpy(row["gt_route"]))
        assert dataset.eval_info(token)["trajectory"].shape == (8,3)
        # The v15 motion experiment uses the same row filter as detection and eight 4 Hz offsets.
        from drivevla.adapters.unidrivevla import head_kwargs
        from drivevla.data.lead_infos import PERTURBED
        delta = np.arange(48, dtype=np.float32).reshape(3, 8, 2) / 13
        mask = np.ones((3, 8), np.float32)
        mask[1, 2] = 0
        v15 = {**v15, "gt_agent_fut_trajs": delta, "gt_agent_fut_masks": mask,
               "perturbed_image_path": row["image_path"], "gt_agent_fut_trajs_perturbed": -delta}
        v15.update({key + "_perturbed": v15[key] for key in PERTURBED})
        (root/"v15.pkl").write_bytes(pickle.dumps([v15]))
        profile.motion_steps, profile.motion_anchor_encoder = 8, "MotionAnchorSineEncoder"
        anchor = root / "lead_motion_6_4hz8step.npy"
        np.save(anchor, np.ones((9, 6, 8, 2), np.float32))
        anchor.with_suffix(".json").write_text(json.dumps({"shape": [9,6,8,2]}))
        profile.motion_anchor_path = str(anchor)
        decoder = head_kwargs(profile, "unused", None, True, True)["unified_decoder_cfg"]
        assert decoder["query_select"] == ["det", "map", "ego"] and decoder["task_select"] == ["det", "map", "ego", "motion"]
        assert decoder["motion_anchor"] == str(anchor) and decoder["motion_anchor_encoder"]["type"] == "MotionAnchorSineEncoder"
        for perturb, sign in ((0., 1), (1., -1)):
            ds = LeadInfosDataset(root/"v15.pkl", root, root/"maps.pkl", perturb, with_motion=True)
            feats, t, _ = ds[0]
            _, labels = prepare_sample(feats, t, profile)
            kept = labels["box_mask"].bool()
            expected = np.where(mask[:2, :, None] > 0, sign * delta[:2], 0)
            np.testing.assert_array_equal(labels["gt_agent_fut_trajs"][kept].numpy(), expected)
            np.testing.assert_array_equal(labels["gt_agent_fut_masks"][kept].numpy(), mask[:2])
            assert labels["gt_task_valid"]["motion"]
        try:
            LeadInfosDataset(root/"infos.pkl", root, root/"maps.pkl", with_motion=True)
        except ValueError as exc:
            assert "v15" in str(exc)
        else:
            raise AssertionError("accepted v14 data for the v15 motion experiment")
        missing = dict(features)
        del missing["target_point"]
        try:
            prepare_sample(missing, targets, profile)
        except ValueError as exc:
            assert "target_point" in str(exc)
        else:
            raise AssertionError("LEAD unexpectedly accepted a missing target point")


def check_strip_augmentation():
    from importlib.util import find_spec
    if find_spec("imgaug") is None:
        print("SKIP: LEAD TFV6 strip oracle requires imgaug==0.4.0")
        return
    from drivevla.data.lead_infos import _tfv6_augmenter
    original = reference_class("lead/Bench2Drive/lead_stage1_plugin/lead_loading.py",
                               "LeadTFV6ImageAugmentation", {"__init__", "__call__"})(probability=0.2, seed=0)
    strip = np.random.default_rng(19).integers(0, 256, (64, 192, 3), dtype=np.uint8)
    expected = [np.concatenate(original({"img": list(np.split(strip.copy(), 3, axis=1))})["img"], axis=1)
                for _ in range(8)]
    native = _tfv6_augmenter(0.2)
    assert any(not np.array_equal(im, strip) for im in expected)
    for im in expected:
        np.testing.assert_array_equal(native(image=strip.copy()), im)


if __name__ == "__main__":
    check_action()
    check_data()
    check_strip_augmentation()
    print("OK: v14/v15 data, three calibrated camera inputs, prompts, five status tokens, suffix/cache masks, "
          "route/waypoints/speed/flow outputs and training losses")

