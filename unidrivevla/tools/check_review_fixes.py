"""CPU regression checks covering NAV01/03/06/07/08/09, B2D01-06/08-12, and LEAD L05/16/19 review fixes."""

import json
import math
import os
import random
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


def check_profiles_and_motion_encoder():
    from unidrivevla.adapters.unidrivevla import Profile, head_kwargs

    profile_dir = ROOT / "unidrivevla/config/profile"
    for name in ("navsim", "b2d"):
        cfg = OmegaConf.load(profile_dir / f"{name}.yaml")
        prof = Profile.from_config(cfg)
        assert prof.motion_anchor_encoder == "MotionAnchorSineEncoder", (name, prof.motion_anchor_encoder)
        dec = head_kwargs(prof, "unused", None, False, True)["unified_decoder_cfg"]
        assert dec["motion_anchor_encoder"]["type"] == "MotionAnchorSineEncoder"
    b2d_cfg = OmegaConf.load(profile_dir / "b2d.yaml")
    assert abs(float(b2d_cfg.ego_box[-1]) - math.pi / 2) < 1e-12
    lead_s1 = OmegaConf.load(ROOT / "unidrivevla/config/stage/lead_stage1.yaml")
    assert int(lead_s1.dataloader.sequence_split) == 1


def check_decoder_collectives_motion_alignment_and_temp_mask():
    from unidrivevla.models.unidrivevla.dense_heads import unified_perception_decoder as upd

    decoder = upd.UnifiedPerceptionDecoder.__new__(upd.UnifiedPerceptionDecoder)
    nn.Module.__init__(decoder)
    decoder.task_select = ["det", "map", "motion"]
    decoder.gt_cls_key = "gt_map_labels"
    decoder.gt_reg_key = "gt_map_pts"
    decoder.loss_det_cls = object()
    decoder.loss_map_cls = object()
    decoder.loss_ego_status = None
    decoder.det_sampler = SimpleNamespace(indices=[(torch.tensor([0]), torch.tensor([0]))])
    decoder.motion_sampler = object()

    reduce_calls = []

    def fake_reduce(tensor):
        reduce_calls.append(float(tensor.item()))
        return tensor

    captured_motion = {}

    def fake_det_loss(output, gt_labels, gt_boxes):
        # Record per-row unique markers in det_sampler.indices matching the valid det rows.
        decoder.det_sampler.indices = [f"assign-row-{int(b[0, 0].item())}" for b in gt_boxes]
        for i, p in enumerate(output["prediction"]):
            fake_reduce(p.new_tensor(1.0))
        return {f"det_loss_cls_{i}": p.sum() * 0.0 for i, p in enumerate(output["prediction"])}

    def fake_map_loss(output, gt_labels, gt_pts):
        for i, p in enumerate(output["prediction"]):
            fake_reduce(p.new_tensor(1.0))
        return {f"map_loss_cls_{i}": p.sum() * 0.0 for i, p in enumerate(output["prediction"])}

    def fake_motion_loss(cls_list, reg_list, gt_trajs, gt_masks, det_indices=None):
        captured_motion["det_indices"] = list(det_indices)
        captured_motion["gt_len"] = len(gt_trajs)
        captured_motion["gt_vals"] = [float(t[0, 0, 0].item()) for t in gt_trajs]
        return cls_list[0].sum() * 0.0

    decoder._compute_det_loss = fake_det_loss
    decoder._compute_map_loss = fake_map_loss
    decoder._compute_motion_loss = fake_motion_loss

    stage1 = {
        "det_instance_feature": torch.zeros(2, 4, 8),
        "det_classifications": [torch.zeros(2, 4, 3)],
        "det_predictions": [torch.zeros(2, 4, 10)],
        "det_qualities": [torch.zeros(2, 4, 2)],
        "map_classifications": [torch.zeros(2, 4, 2)],
        "map_predictions": [torch.zeros(2, 4, 4)],
        "map_qualities": [None],
        "ego_status_list": [],
        "motion_cls_stage1": torch.zeros(2, 4, 6),
        "motion_reg_stage1": torch.zeros(2, 4, 6, 4, 2),
    }
    stage2 = {
        "det_classifications": [torch.zeros(2, 4, 3)],
        "det_predictions": [torch.zeros(2, 4, 10)],
        "det_qualities": [torch.zeros(2, 4, 2)],
        "map_classifications": [torch.zeros(2, 4, 2)],
        "map_predictions": [torch.zeros(2, 4, 4)],
        "map_qualities": [None],
        "ego_status_list": [],
        "motion_cls_list": [],
        "motion_reg_list": [],
    }
    data_mixed = {
        "gt_bboxes_3d": [torch.full((1, 7), 10.0), torch.full((1, 7), 20.0)],
        "gt_labels_3d": [torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long)],
        "gt_map_labels": [torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long)],
        "gt_map_pts": [torch.zeros(1, 4), torch.zeros(1, 4)],
        "gt_agent_fut_trajs": [torch.full((1, 4, 2), 100.0), torch.full((1, 4, 2), 200.0)],
        "gt_agent_fut_masks": [torch.ones(1, 4), torch.ones(1, 4)],
        # Row 0: det=True, motion=False; Row 1: det=True, motion=True; both map=False (tests NAV06 & NAV09!).
        "gt_task_valid": [
            {"det": True, "map": False, "motion": False},
            {"det": True, "map": False, "motion": True},
        ],
    }
    with patch.object(upd, "reduce_mean", side_effect=fake_reduce):
        decoder.loss(stage1, stage2, data_mixed)
    # 2 det layers (1.0 each) + 2 skipped map layers (0.0 each) => exact 4 collective calls!
    assert reduce_calls == [1.0, 1.0, 0.0, 0.0], reduce_calls
    # Motion selected only row 1 (value 200.0) and MUST receive assign-row-20, NOT assign-row-10!
    assert captured_motion["gt_len"] == 1
    assert captured_motion["gt_vals"] == [200.0]
    assert captured_motion["det_indices"] == ["assign-row-20"], captured_motion

    # Also test all-false det rank resets det_sampler.indices and still executes 2 det + 2 map collectives.
    reduce_calls.clear()
    data_empty = {
        **data_mixed,
        "gt_task_valid": [
            {"det": False, "map": False, "motion": False},
            {"det": False, "map": False, "motion": False},
        ],
    }
    with patch.object(upd, "reduce_mean", side_effect=fake_reduce):
        decoder.loss(stage1, stage2, data_empty)
    assert reduce_calls == [0.0, 0.0, 0.0, 0.0], reduce_calls
    assert decoder.det_sampler.indices == []


def check_vae_and_qwen_completeness():
    from unidrivevla.models.unidrivevla.dense_heads import modules as head_modules
    from unidrivevla.models.unidrivevla.dense_heads import unidrivevla_vlm_qwenvl3 as qwen_wrapper

    class TinyVAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Linear(2, 2)
            self.decoder = nn.Linear(2, 2)
            self.class_embeds = nn.Embedding(9, 2)

    with tempfile.TemporaryDirectory(prefix="unidrive-vae-check-") as tmp:
        root = Path(tmp)
        vae = TinyVAE()
        # Prefixed DDP checkpoint module.vae.* must load cleanly.
        prefixed = {f"module.vae.{k}": v for k, v in vae.state_dict().items()}
        ok_path = root / "ok.pth"
        torch.save({"state_dict": prefixed}, ok_path)
        bad_path = root / "bad.pth"
        torch.save({"state_dict": {"unrelated.weight": torch.zeros(2, 2)}}, bad_path)
        cfg = {"decoder_cfg": {"z_channels": 4}}
        with patch.object(head_modules, "build_head", side_effect=lambda _: TinyVAE()):
            dec = head_modules.OccLatentDecoder(qwen_dim=8, occworld_vae_config=cfg, pretrained_vae_path=str(ok_path))
            assert all(not p.requires_grad for p in dec.vae.parameters())
            try:
                head_modules.OccLatentDecoder(qwen_dim=8, occworld_vae_config=cfg, pretrained_vae_path=str(bad_path))
            except RuntimeError as exc:
                assert "decoder coverage check" in str(exc)
            else:
                raise AssertionError("unmatched VAE checkpoint was silently accepted")

        # Qwen3-VL: .bin-only HF directory and missing shard index must raise FileNotFoundError.
        bin_only = root / "bin_only"
        bin_only.mkdir()
        (bin_only / "config.json").write_text("{}", encoding="utf-8")
        (bin_only / "pytorch_model.bin").write_bytes(b"")

        missing_shard = root / "missing_shard"
        missing_shard.mkdir()
        (missing_shard / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"model.layers.0.weight": "model-00001-of-00002.safetensors"}}),
            encoding="utf-8",
        )

        class TinyCfg:
            def __init__(self):
                self.text_config = SimpleNamespace()
                self.vision_config = SimpleNamespace()
                self.tie_word_embeddings = True

        class TinyDims:
            hidden_size = 4
            intermediate_size = 8
            num_attention_heads = 2
            head_dim = 2
            num_hidden_layers = 1
            num_key_value_heads = 2

        class TinyQwen(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.config = config
                self.weight = nn.Parameter(torch.zeros(2, 2))

        with patch.object(qwen_wrapper, "CONFIG_MAPPING", {"qwen3_vl": TinyCfg, "qwen3_vl_text": TinyCfg}), \
                patch.object(qwen_wrapper, "Qwen3VLForConditionalGeneration", TinyQwen):
            for bad_dir in (bin_only, missing_shard):
                try:
                    qwen_wrapper.Qwen3VLWithExpertModel(TinyDims(), TinyDims(), TinyDims(), str(bad_dir))
                except FileNotFoundError:
                    pass
                else:
                    raise AssertionError(f"incomplete HF dir {bad_dir} was accepted")


def check_rng_isolation_navsim_overrides_and_relocation():
    from unidrivevla.adapters import isolated_evaluation_state
    from unidrivevla.eval.navsim import NavsimEvaluator
    from unidrivevla.serve import _relocate_missing_assets

    # RNG state must be bit-identical before and after isolated_evaluation_state (even on exception).
    model = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    expected_py = random.random()
    expected_np = float(np.random.random())
    expected_th = float(torch.rand(()).item())

    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    with isolated_evaluation_state(model, eval_seed=777):
        _ = random.random(), np.random.random(), torch.rand(10)
    assert random.random() == expected_py
    assert float(np.random.random()) == expected_np
    assert float(torch.rand(()).item()) == expected_th

    # NAV03: NavsimEvaluator.data_overrides shares path/filter keys from evaluator.overrides with eval_loader.
    section = OmegaConf.create({
        "split": "navtest",
        "split_overrides": ["train_test_split.scene_filter.max_scenes=10"],
        "overrides": [
            "navsim_log_path=/custom/logs",
            "sensor_blobs_path=/custom/blobs",
            "train_test_split.scene_filter.max_scenes=5",
            "worker=sequential",
        ],
    })
    ev = NavsimEvaluator(OmegaConf.create({"seed": 42}), section, Path(tempfile.gettempdir()))
    shared = ev.data_overrides()
    assert "train_test_split=navtest" in shared
    assert "navsim_log_path=/custom/logs" in shared
    assert "sensor_blobs_path=/custom/blobs" in shared
    assert "train_test_split.scene_filter.max_scenes=5" in shared
    assert "worker=sequential" not in shared

    # B2D05: _relocate_missing_assets resolves missing saved paths from env vars.
    with tempfile.TemporaryDirectory(prefix="unidrive-reloc-") as tmp:
        root = Path(tmp)
        vlm_dir = root / "qwen"
        vlm_dir.mkdir()
        anc_dir = root / "anchors" / "native" / "b2d"
        anc_dir.mkdir(parents=True)
        agent_cfg = OmegaConf.create({
            "vlm_path": "/nonexistent/machine-a/qwen",
            "profile": {"name": "b2d", "frame": "lidar", "anchors_dir": "/nonexistent/machine-a/b2d"},
        })
        with patch.dict(os.environ, {
            "VLM_PRETRAINED_PATH": str(vlm_dir),
            "UNIDRIVE_NATIVE_ANCHORS_ROOT": str(root / "anchors"),
        }):
            _relocate_missing_assets(agent_cfg)
        assert agent_cfg.vlm_path == str(vlm_dir)
        assert agent_cfg.profile.anchors_dir == str(anc_dir)


def check_b2d_physical_collision_and_lead_submodule_dirty():
    from unidrivevla.closedloop.lead_runner import LEAD_MAIN_SHA, _verify_lead_checkout
    from unidrivevla.eval.planning_metrics import _b2d_physical_eval_coll, _b2d_physical_occupancy

    # B2D02 + B2D03: class 0 (car) placed at origin (0, 0) must trigger physical collision at pred=(0, 0).
    main_boxes = np.array([[0.0, 0.0, 0.0, 4.5, 2.0, 1.5, 0.0, 0.0, 0.0]], dtype=np.float64)
    attrs = np.zeros((1, 34), dtype=np.float64)
    attrs[0, 12:18] = 1.0
    attrs[0, 27] = 0.0  # car
    phys_occ = _b2d_physical_occupancy(main_boxes, attrs)
    assert bool(phys_occ[0, 100, 100]), "car at (0, 0) must rasterize at grid origin (100, 100)"
    pred = np.zeros((6, 2), dtype=np.float64)
    gt = np.full((6, 2), 20.0, dtype=np.float64)
    center, box = _b2d_physical_eval_coll(pred, gt, phys_occ)
    assert bool(center.all()) and bool(box.all())

    # L19: modified tracked file inside evaluator submodule must be rejected even if submodule HEAD matches.
    def dirty_sub_git(cmd, **_kw):
        if cmd[-2:] == ["rev-parse", "HEAD"]:
            return SimpleNamespace(returncode=0, stdout=LEAD_MAIN_SHA)
        if "submodule" in cmd:
            return SimpleNamespace(returncode=0, stdout="  abcdef 3rd_party/leaderboard/standard\n")
        if "status" in cmd and "3rd_party" in cmd[2]:
            return SimpleNamespace(returncode=0, stdout=" M leaderboard/leaderboard_evaluator.py\n")
        return SimpleNamespace(returncode=0, stdout="")

    try:
        _verify_lead_checkout("/fake/lead", "standard", runner=dirty_sub_git)
    except RuntimeError as exc:
        assert "submodule" in str(exc)
    else:
        raise AssertionError("dirty evaluator submodule working tree was accepted")


if __name__ == "__main__":
    check_profiles_and_motion_encoder()
    check_decoder_collectives_motion_alignment_and_temp_mask()
    check_vae_and_qwen_completeness()
    check_rng_isolation_navsim_overrides_and_relocation()
    check_b2d_physical_collision_and_lead_submodule_dirty()
    print("OK: NAVSIM, B2D, and LEAD review fixes verified")
