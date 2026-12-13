"""CPU regression checks for the Option A cross-repo framework merge modules.

Default invocation (`--suite all`) runs every check (for `tests/run_checks.py` in the full training env).
Use `--suite core` for PyTorch/NumPy/PIL verification or `--suite yaml_pyarrow` for YAML/Parquet tests.
"""

from __future__ import annotations

import argparse
import gzip
import importlib
import importlib.util
import io
import json
import math
from pathlib import Path
import pickle
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PACKAGE = ROOT / "drivevla"


def _load_module_direct(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _import_leaf(dotted: str, rel_path: str):
    if importlib.util.find_spec("omegaconf") is not None:
        return importlib.import_module(dotted)
    return _load_module_direct(f"_leaf_{dotted.replace('.', '_')}", PACKAGE / rel_path)


# --------------------------------------------------------------------------- 1. Anti-leakage

def check_anti_leakage_core():
    mod = _import_leaf("drivevla.data.anti_leakage", "data/anti_leakage.py")
    u1 = "12345678-1234-5678-1234-567812345678"
    u2 = "abcdefab-cdef-abcd-efab-cdefabcdefab"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        txt = root / "ex.txt"
        txt.write_text(f"# comment\n{u1}  # inline\nclip_manual\n", encoding="utf-8")
        assert mod.load_clip_ids_from_file(txt) == {u1, "clip_manual"}

        js = root / "ex.json"
        js.write_text(json.dumps({"excluded_clips": ["clip_j1", "clip_j2"]}), encoding="utf-8")
        assert mod.load_clip_ids_from_file(js) == {"clip_j1", "clip_j2"}

        csv_f = root / "ex.csv"
        csv_f.write_text("clip_id,split\nclip_c1,val\nclip_c2,test\n", encoding="utf-8")
        assert mod.load_clip_ids_from_file(csv_f) == {"clip_c1", "clip_c2"}

        nurec = root / "nurec" / "123D" / "logs" / "nurec_val"
        nurec.mkdir(parents=True)
        (nurec / f"scene_{u2.upper()}.usdz").write_bytes(b"")
        found = mod.extract_nurec_clip_ids(root / "nurec")
        assert u2 in found

        excluded, sources = mod.resolve_excluded_clips(
            exclude_clips=["extra_clip"],
            exclude_clips_file=txt,
            nurec_root=root / "nurec",
        )
        assert u1 in excluded and u2 in excluded and "extra_clip" in excluded and len(sources) == 3
        assert mod.is_clip_excluded(f"prefix_{u2.upper()}_001", excluded)
        assert not mod.is_clip_excluded("clean_train_clip_042", excluded)


def check_anti_leakage_yaml_parquet():
    import pyarrow as pa
    import pyarrow.parquet as pq
    import yaml

    mod = _import_leaf("drivevla.data.anti_leakage", "data/anti_leakage.py")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        yml = root / "ex.yaml"
        yml.write_text(yaml.safe_dump({"clip_ids": ["clip_y1", "clip_y2"]}), encoding="utf-8")
        assert mod.load_clip_ids_from_file(yml) == {"clip_y1", "clip_y2"}

        pq_file = root / "ex.parquet"
        pq.write_table(pa.table({"clip_id": ["clip_p1", "clip_p2"]}), pq_file)
        assert mod.load_clip_ids_from_file(pq_file) == {"clip_p1", "clip_p2"}


# --------------------------------------------------------------------------- 2. Camera Rectification

def check_camera_rectification():
    mod = _import_leaf("drivevla.data.camera_rectification", "data/camera_rectification.py")
    target = mod.VirtualCameraTarget.from_fov(64, 48, hfov_deg=60.0)
    k_virt = target.intrinsic_matrix()
    assert k_virt.shape == (3, 3) and k_virt[0, 0] > 0 and abs(k_virt[2, 2] - 1.0) < 1e-12

    # Pinhole identity-like rectification + K_virtual parity
    src_pin = mod.PinholeIntrinsics(width=64, height=48, fx=k_virt[0, 0], fy=k_virt[1, 1], cx=k_virt[0, 2], cy=k_virt[1, 2])
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    img[12:36, 16:48, 0] = 200
    img[12:36, 16:48, 1] = 100
    reg = mod.RectifierRegistry(max_entries=2)
    r_pin = reg.get(src_pin, target)
    out_img, out_k = r_pin.rectify_with_intrinsic(img)
    assert out_img.shape == (48, 64, 3) and out_img.dtype == np.uint8
    assert np.allclose(out_k, k_virt, atol=1e-12)
    assert np.allclose(out_img[16:32, 20:44], img[16:32, 20:44], atol=1)

    # F-theta fisheye rectification + PIL input
    src_ft = mod.FThetaIntrinsics(width=64, height=48, cx=31.5, cy=23.5, fw_poly=(0.0, 45.0, 0.0, 0.0))
    r_ft = reg.get(src_ft, target)
    pil_in = Image.fromarray(img, mode="RGB")
    pil_out, ft_k = r_ft.rectify_with_intrinsic(pil_in)
    assert isinstance(pil_out, Image.Image) and pil_out.size == (64, 48)
    assert np.allclose(ft_k, k_virt, atol=1e-12)
    # Center pixel of optical axis stays intact
    assert int(np.asarray(pil_out)[24, 32, 0]) >= 190

    # LRU cache hit & eviction
    assert reg.get(src_pin, target) is r_pin
    t2 = mod.VirtualCameraTarget.from_fov(32, 24, hfov_deg=70.0)
    _ = reg.get(src_pin, t2)
    assert len(reg._cache) == 2


# --------------------------------------------------------------------------- 3. LMDB Store & Action Norm

def check_lmdb_store_core():
    # Load leaf dependencies safely when omegaconf is absent
    _import_leaf("drivevla.data.cache_manifest", "data/cache_manifest.py")
    _import_leaf("drivevla.data.local_mirror", "data/local_mirror.py")
    mod = _import_leaf("drivevla.data.lmdb_store", "data/lmdb_store.py")

    arr = np.full((32, 48, 3), 128, dtype=np.uint8)
    arr[:, :24, 0] = 220
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=95)
    raw = buf.getvalue()

    pil_ref = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    decoded_pil = mod.decode_image_bytes(raw, decoder="pil", output="pil")
    decoded_np = mod.decode_image_bytes(raw, decoder="pil", output="numpy")
    decoded_cv2_pil = mod.decode_image_bytes(raw, decoder="cv2", output="pil")
    decoded_cv2_np = mod.decode_image_bytes(raw, decoder="cv2", output="numpy")
    assert isinstance(decoded_pil, Image.Image) and isinstance(decoded_cv2_pil, Image.Image)
    assert isinstance(decoded_np, np.ndarray) and isinstance(decoded_cv2_np, np.ndarray)
    assert np.array_equal(decoded_np, pil_ref), "PIL decode_image_bytes must be bit-identical to PIL.Image.open"
    assert mod.decode_image_bytes(raw, output="bytes") == raw

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        assert not mod.is_lmdb_split(root)
        (root / "index.json").write_text("{}", encoding="utf-8")
        (root / "shards").mkdir()
        assert mod.is_lmdb_split(root)

        # Exercise full LMDBShardWriter (including MapFullError uncommitted-txn replay!),
        # LMDBShardReader (__len__, __getitem__, lazy views), and verify.check_lmdb_parity.
        real_lmdb = importlib.util.find_spec("lmdb") is not None
        installed_stub = False
        if not real_lmdb:
            import types

            class _FakeMapFullError(Exception):
                pass

            _stores = {}

            class _FakeTxn:
                def __init__(self, env, write=False):
                    self.env = env
                    self.write = write
                    self.staged = {}

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    if self.write and exc_type is None:
                        self.commit()

                def put(self, key, val):
                    projected = self.env.used_bytes + sum(len(k) + len(v) for k, v in self.staged.items()) + len(key) + len(val)
                    if projected > self.env.map_size:
                        raise _FakeMapFullError("simulated map full")
                    self.staged[bytes(key)] = bytes(val)

                def get(self, key):
                    return self.env.data.get(bytes(key))

                def commit(self):
                    self.env.data.update(self.staged)
                    self.env.used_bytes = sum(len(k) + len(v) for k, v in self.env.data.items())
                    self.staged.clear()

                def abort(self):
                    self.staged.clear()

            class _FakeEnv:
                def __init__(self, path, map_size=1024):
                    self.path = str(Path(path).resolve())
                    self.data = _stores.setdefault(self.path, {})
                    self.map_size = int(map_size)
                    self.used_bytes = sum(len(k) + len(v) for k, v in self.data.items())

                def begin(self, write=False, buffers=False):
                    return _FakeTxn(self, write=write)

                def info(self):
                    return {"map_size": self.map_size}

                def set_mapsize(self, new_size):
                    self.map_size = int(new_size)

                def sync(self):
                    pass

                def close(self):
                    pass

            fake_lmdb = types.ModuleType("lmdb")
            fake_lmdb.MapFullError = _FakeMapFullError
            fake_lmdb.open = lambda path, map_size=1024, **kw: _FakeEnv(path, map_size=map_size)
            sys.modules["lmdb"] = fake_lmdb
            installed_stub = True

        try:
            lmdb_dir = root / "split_train"
            # Tiny initial_map_size forces MapFullError mid-transaction (commit_interval=256)!
            writer = mod.LMDBShardWriter(
                lmdb_dir, source="test", split="train",
                shard_size=2, keep_clips_contiguous=True,
                initial_map_size=256 if not real_lmdb else 64 * 1024, commit_interval=256,
            )
            expected_samples = []
            for i in range(4):
                feat = {
                    "command": "straight",
                    "timestamp": float(i) * 0.5,
                    "cameras": [{"view": "front", "size": (32, 48)}, {"view": "back", "size": (32, 48)}],
                }
                tgt = {"trajectory": np.ones((6, 3), dtype=np.float32) * (i + 1)}
                writer.write_sample(
                    f"tok_{i:03d}", feat, tgt,
                    eval_data={"gt_idx": i},
                    image_bytes={"front": raw, "back": raw},
                    clip_id="clip_a" if i < 2 else "", frame_idx=i, visual_token_cost=128.0,
                )
                expected_samples.append((
                    {
                        "command": "straight",
                        "timestamp": float(i) * 0.5,
                        "cameras": [{"view": "front", "size": (32, 48)}, {"view": "back", "size": (32, 48)}],
                        "camera_paths": [("front", pil_ref), ("back", pil_ref)],
                    },
                    tgt,
                    f"tok_{i:03d}",
                ))
            index_path = writer.finalize()
            assert index_path.is_file()
            idx_doc = json.loads(index_path.read_text(encoding="utf-8"))
            assert idx_doc["schema"] == "drivevla.lmdb" and idx_doc["schema_version"] == 1
            assert idx_doc["num_samples"] == 4
            man_doc = json.loads((lmdb_dir / "cache_manifest.json").read_text(encoding="utf-8"))
            assert man_doc["schema"] == "drivevla.cache_manifest" and man_doc["schema_version"] == 1
            assert man_doc["signature"]["schema"] == "drivevla.lmdb"

            with mod.LMDBShardReader(lmdb_dir, image_decoder="pil", image_output="numpy") as reader:
                assert len(reader) == 4, "ALL 4 samples must survive MapFullError mid-transaction resize"
                # Empty clip_ids must stay individual single-frame sequences!
                seqs = reader.sequences()
                assert [0, 1] in seqs and [2] in seqs and [3] in seqs and len(seqs) == 3, f"bad sequences: {seqs}"
                for i in range(4):
                    toki = f"tok_{i:03d}"
                    fi, ti, ei, imgs = reader.read_sample(toki, views=("front",), include_eval=True, image_output="numpy")
                    assert "camera_paths" not in fi, "lmdb_store must never mutate business keys like camera_paths"
                    assert list(imgs.keys()) == ["front"] and np.array_equal(imgs["front"], pil_ref)
                    assert np.allclose(ti["trajectory"], np.ones((6, 3), dtype=np.float32) * (i + 1))
                    assert ei == {"gt_idx": i} and reader.read_eval(toki) == {"gt_idx": i}

            # Compat aliases: mirror_root, default views, selected_views
            mirror_dir = root / "nvme_mirror"
            with mod.LMDBShardReader(
                lmdb_dir,
                mirror_root=mirror_dir if real_lmdb else None,
                views=("front",),
                image_decoder="pil",
                image_output="numpy",
            ) as reader_compat:
                if real_lmdb:
                    assert reader_compat.mirror_root == reader_compat.local_mirror_root == mirror_dir.resolve()
                _, _, _, default_imgs = reader_compat.read_sample("tok_000")
                assert list(default_imgs.keys()) == ["front"]
                _, _, _, sel_imgs = reader_compat.read_sample("tok_000", selected_views=("back",))
                assert list(sel_imgs.keys()) == ["back"]
            with mod.LMDBShardReader(lmdb_dir, mirror_root=mirror_dir) as reader_mirror_attr:
                assert reader_mirror_attr.mirror_root == reader_mirror_attr.local_mirror_root == mirror_dir.resolve()

            # Canonical dataset injects embedded RGB into features["cameras"][i]["image"]
            with mod.LMDBCanonicalDataset(lmdb_dir, views=("front",)) as ds:
                f0, t0, tok0 = ds[0]
                assert tok0 == "tok_000" and np.array_equal(f0["cameras"][0]["image"], pil_ref)

            # Verify tools/verify.py:check_lmdb_parity actually executes end-to-end!
            if "drivevla.data.lmdb_store" not in sys.modules:
                sys.modules["drivevla.data.lmdb_store"] = mod
            verify_mod = _import_leaf("drivevla.tools.verify", "tools/verify.py")
            lmdb_rep = verify_mod.check_lmdb_parity(lmdb_dir, expected_samples, image_decoder="pil", float_atol=0.0)
            assert lmdb_rep["passed"] and lmdb_rep["samples"] == 4 and lmdb_rep["max_abs_diff"] == 0.0

            # Verify check_lmdb_parity compares embedded images even when camera_paths is present in got_feat!
            lmdb_with_paths = root / "split_with_paths"
            img_file = root / "ref_front.png"
            Image.fromarray(pil_ref).save(img_file)
            w2 = mod.LMDBShardWriter(lmdb_with_paths, source="test", split="val", shard_size=2, initial_map_size=64 * 1024)
            w2.write_sample(
                "tok_p0",
                {"camera_paths": [("front", str(img_file))]},
                {"trajectory": np.ones((4, 2), dtype=np.float32)},
                image_bytes={"front": raw},
            )
            w2.finalize()
            ok_p = verify_mod.check_lmdb_parity(
                lmdb_with_paths,
                [({"camera_paths": [("front", str(img_file))]}, {"trajectory": np.ones((4, 2), dtype=np.float32)}, "tok_p0")],
                image_decoder="pil",
                float_atol=0.0,
            )
            assert ok_p["passed"]
            drifted_file = root / "drifted_front.png"
            drifted_arr = pil_ref.copy()
            drifted_arr[0, 0, 0] = (int(drifted_arr[0, 0, 0]) + 5) % 256
            Image.fromarray(drifted_arr).save(drifted_file)
            w3 = mod.LMDBShardWriter(root / "split_drifted", source="test", split="val", shard_size=2, initial_map_size=64 * 1024)
            w3.write_sample(
                "tok_p0",
                {"camera_paths": [("front", str(drifted_file))]},
                {"trajectory": np.ones((4, 2), dtype=np.float32)},
                image_bytes={"front": raw},
            )
            w3.finalize()
            try:
                verify_mod.check_lmdb_parity(
                    root / "split_drifted",
                    [({"camera_paths": [("front", str(drifted_file))]}, {"trajectory": np.ones((4, 2), dtype=np.float32)}, "tok_p0")],
                    image_decoder="pil",
                    float_atol=0.0,
                )
                raise AssertionError("expected check_lmdb_parity to catch embedded image mismatch even when camera_paths exists")
            except AssertionError as exc:
                assert "mismatch" in str(exc)

            # Verify action_norm unpacks LMDBShardReader's 4-tuple cleanly!
            action_norm_mod = _import_leaf("drivevla.data.action_norm", "data/action_norm.py")
            lmdb_stats = action_norm_mod.compute_action_norm_stats(root, split="split_train", margin=0.05)
            assert lmdb_stats["samples"] == 4 and lmdb_stats["poses"] == 6
            assert np.allclose(lmdb_stats["observed_min"], [1.0, 1.0, 1.0], atol=1e-6)
            assert np.allclose(lmdb_stats["observed_max"], [4.0, 4.0, 4.0], atol=1e-6)
        finally:
            if installed_stub:
                sys.modules.pop("lmdb", None)


def check_lmdb_parquet_index():
    import pyarrow.parquet as pq

    _import_leaf("drivevla.data.cache_manifest", "data/cache_manifest.py")
    _import_leaf("drivevla.data.local_mirror", "data/local_mirror.py")
    mod = _import_leaf("drivevla.data.lmdb_store", "data/lmdb_store.py")
    with tempfile.TemporaryDirectory() as tmp:
        pq_path = Path(tmp) / "index.parquet"
        records = [
            {"token": "t0", "shard": "shard_00000.lmdb", "clip_id": "c0", "frame_idx": 0, "timestamp_us": 1000, "visual_token_cost": 64.0, "scenario_tags": ["turn"], "has_eval": True},
            {"token": "t1", "shard": "shard_00000.lmdb", "clip_id": "c0", "frame_idx": 1, "timestamp_us": 501000, "visual_token_cost": 96.0, "scenario_tags": [], "has_eval": False},
        ]
        written = mod._write_index_parquet(pq_path, records)
        assert written is not None and written.is_file()
        rows = pq.read_table(written).to_pylist()
        assert len(rows) == 2 and rows[0]["token"] == "t0" and rows[1]["visual_token_cost"] == 96.0


def check_action_norm():
    mod = _import_leaf("drivevla.data.action_norm", "data/action_norm.py")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        trajs = [
            np.array([[1.0, 0.0, 0.0], [2.0, 0.5, 0.1], [3.0, 1.0, 0.2]], dtype=np.float32),
            np.array([[2.0, -0.5, -0.1], [4.0, -1.0, -0.2], [6.0, -1.5, -0.3]], dtype=np.float32),
        ]
        for idx, traj in enumerate(trajs):
            d = root / f"sample_{idx}"
            d.mkdir()
            with gzip.open(d / "targets.gz", "wb") as stream:
                pickle.dump({"trajectory": traj}, stream)
        stats = mod.compute_action_norm_stats(root, margin=0.1)
        assert stats["samples"] == 2 and stats["poses"] == 3
        assert np.allclose(stats["observed_min"], [1.0, -1.5, -0.3], atol=1e-6)
        assert np.allclose(stats["observed_max"], [6.0, 1.0, 0.2], atol=1e-6)
        assert stats["action_norm_min"][0] < stats["observed_min"][0]
        assert stats["action_norm_max"][0] > stats["observed_max"][0]
        # Deltas: sample 0 has [1,0],[1,0.5],[1,0.5]; sample 1 has [2,-0.5],[2,-0.5],[2,-0.5]
        # Mean delta_x = 1.5
        assert abs(stats["delta_mean"][0] - 1.5) < 1e-6
        assert stats["delta_std"][0] > 0.4

        # Guard against short trajectories (< poses) and mixed 2D/3D trajectory dims
        mixed_root = root / "mixed"
        mixed_root.mkdir()
        mixed_trajs = [
            np.array([[1.0, 2.0, 0.1], [2.0, 3.0, 0.2], [3.0, 4.0, 0.3]], dtype=np.float32),  # 3x3
            np.array([[0.5, -1.0], [1.5, -2.0], [2.5, -3.0]], dtype=np.float32),             # 3x2
            np.array([[9.0, 9.0, 0.0]], dtype=np.float32),                                   # short (< 3)
        ]
        for idx, traj in enumerate(mixed_trajs):
            d = mixed_root / f"m_{idx}"
            d.mkdir()
            with gzip.open(d / "targets.gz", "wb") as stream:
                pickle.dump({"trajectory": traj}, stream)
        m_stats = mod.compute_action_norm_stats(mixed_root, poses=3, margin=0.0)
        assert m_stats["samples"] == 2 and m_stats["poses"] == 3
        assert len(m_stats["observed_min"]) == 2
        assert np.allclose(m_stats["observed_min"], [0.5, -3.0], atol=1e-6)
        assert np.allclose(m_stats["observed_max"], [3.0, 4.0], atol=1e-6)


def check_action_norm_lmdb():
    if importlib.util.find_spec("lmdb") is None:
        return  # optional dependency absent in this Python environment
    import lmdb  # real lmdb regression test for yaml_pyarrow suite

    assert hasattr(lmdb, "open") and hasattr(lmdb, "MapFullError")
    _import_leaf("drivevla.data.cache_manifest", "data/cache_manifest.py")
    _import_leaf("drivevla.data.local_mirror", "data/local_mirror.py")
    lmdb_mod = _import_leaf("drivevla.data.lmdb_store", "data/lmdb_store.py")
    sys.modules["drivevla.data.lmdb_store"] = lmdb_mod
    action_norm = _import_leaf("drivevla.data.action_norm", "data/action_norm.py")

    img_buf = io.BytesIO()
    Image.fromarray(np.full((16, 24, 3), 90, dtype=np.uint8), mode="RGB").save(img_buf, format="JPEG", quality=90)
    raw_jpg = img_buf.getvalue()

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        split_dir = root / "train"
        writer = lmdb_mod.LMDBShardWriter(
            split_dir, source="navsim", split="train", shard_size=2, initial_map_size=64 * 1024,
        )
        trajs = [
            np.array([[1.0, 0.0, 0.0], [2.0, 0.5, 0.1], [3.0, 1.0, 0.2], [4.0, 1.5, 0.3]], dtype=np.float32),
            np.array([[2.0, -0.5, -0.1], [4.0, -1.0, -0.2], [6.0, -1.5, -0.3], [8.0, -2.0, -0.4]], dtype=np.float32),
            np.array([[0.5, 0.0, 0.0], [1.5, 0.25, 0.05], [2.5, 0.5, 0.1], [3.5, 0.75, 0.15]], dtype=np.float32),
        ]
        for idx, traj in enumerate(trajs):
            writer.write_sample(
                f"nav_tok_{idx:03d}",
                {"command": "straight", "cameras": [{"view": "front", "size": (16, 24)}]},
                {"trajectory": traj},
                eval_data={"idx": idx},
                image_bytes={"front": raw_jpg},
            )
        writer.finalize()

        iterated = list(action_norm._iter_trajectories(root, "train"))
        assert len(iterated) == 3 and all(a is not None and a.shape == (4, 3) for a in iterated)

        stats_split = action_norm.compute_action_norm_stats(root, split="train", margin=0.1)
        stats_direct = action_norm.compute_action_norm_stats(split_dir, margin=0.1)
        assert stats_split["samples"] == 3 and stats_split["poses"] == 4
        assert np.allclose(stats_split["observed_min"], [0.5, -2.0, -0.4], atol=1e-6)
        assert np.allclose(stats_split["observed_max"], [8.0, 1.5, 0.3], atol=1e-6)
        assert stats_split == stats_direct


# --------------------------------------------------------------------------- 4. Cost-balanced deal() + Sampler

def check_deal_and_weighted_sampler():
    import torch

    # Load registry leaf (or test deal directly if omegaconf absent)
    reg_path = PACKAGE / "data" / "registry.py"
    if importlib.util.find_spec("omegaconf") is not None:
        reg = importlib.import_module("drivevla.data.registry")
    else:
        # Execute pure deal + WeightedDistributedSampler via exec with dummy omegaconf stub
        import types
        dummy_oc = types.ModuleType("omegaconf")
        dummy_oc.DictConfig = type("_DummyDictConfig", (), {})
        dummy_oc.OmegaConf = SimpleNamespace(to_container=lambda x, resolve=True: dict(x))
        old = sys.modules.get("omegaconf")
        sys.modules["omegaconf"] = dummy_oc
        try:
            reg = _load_module_direct("_leaf_data_registry", reg_path)
        finally:
            if old is None:
                sys.modules.pop("omegaconf", None)
            else:
                sys.modules["omegaconf"] = old

    indices = list(range(8))
    costs = [100.0, 90.0, 80.0, 70.0, 10.0, 10.0, 10.0, 10.0]
    bins = reg.deal(indices, costs, world=4, per_rank=2)
    assert len(bins) == 4 and all(len(b) == 2 for b in bins)
    assert sorted(i for b in bins for i in b) == indices
    loads = [sum(costs[i] for i in b) for b in bins]
    assert max(loads) - min(loads) <= 30.0, f"expected balanced loads, got {loads}"

    weights = torch.ones(16)
    all_costs = [100.0 if i % 4 == 0 else 10.0 for i in range(16)]
    r0_legacy = list(reg.WeightedDistributedSampler(weights, rank=0, world=2, seed=5))
    r1_legacy = list(reg.WeightedDistributedSampler(weights, rank=1, world=2, seed=5))
    r0_bal = list(reg.WeightedDistributedSampler(weights, rank=0, world=2, seed=5, costs=all_costs, batch_size=2))
    r1_bal = list(reg.WeightedDistributedSampler(weights, rank=1, world=2, seed=5, costs=all_costs, batch_size=2))
    assert sorted(r0_legacy + r1_legacy) == sorted(r0_bal + r1_bal), "cost balancing must preserve global sample multiset"

    # P0 #2: make_loader(..., pad_eval=True) must pad ranks to equal batch counts on .sequences() datasets
    class _SeqDataset(torch.utils.data.Dataset):
        def __len__(self):
            return 5

        def __getitem__(self, idx):
            return {"x": torch.tensor([float(idx)])}, {"y": torch.tensor([float(idx)])}, f"tok_{idx}"

        def sequences(self):
            return [[0, 1, 2], [3, 4]]

    seq_ds = _SeqDataset()
    unpadded = [
        reg.make_loader(seq_ds, {"batch_size": 1, "num_workers": 0}, False, rank, 4, pad_eval=False)
        for rank in range(4)
    ]
    assert [len(ld) for ld in unpadded] == [2, 2, 1, 0]
    padded = [
        reg.make_loader(seq_ds, {"batch_size": 1, "num_workers": 0}, False, rank, 4, pad_eval=True)
        for rank in range(4)
    ]
    assert [len(ld) for ld in padded] == [2, 2, 2, 2]
    real_tokens = []
    pad_count = 0
    for ld in padded:
        for _, _, tokens in ld:
            for tok in tokens:
                if tok is None:
                    pad_count += 1
                else:
                    real_tokens.append(tok)
    assert sorted(real_tokens) == [f"tok_{i}" for i in range(5)] and pad_count == 3


# --------------------------------------------------------------------------- 5. Config Replay

def check_config_replay():
    import typing

    mod = _import_leaf("drivevla.config.replay", "config/replay.py")
    hints = typing.get_type_hints(mod.load_replay_config)
    assert "checkpoints" in hints
    base_cfg = {
        "data_loader": "navsim",
        "agent": {
            "_target_": "drivevla.adapters.unidrivevla.UniDriveVLAPolicy",
            "vlm_variant": "qwen3_vl",
            "with_motion": False,
            "train_vlm": True,
            "gradient_checkpointing": True,
            "vlm_path": "/old/path",
            "profile": {
                "name": "navsim",
                "frame": "ego",
                "horizon": 8,
                "pose_interval": 0.5,
                "cameras": ["front"],
                "view_tokens": ["<F>"],
                "commands": ["left", "straight", "right"],
                "status_layout": ["vel_x", "vel_y"],
                "prompt_style": "ego",
                "flow_noise_temperature": 1.0,
            },
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        run1 = root / "seed0"
        run2 = root / "seed1"
        run_bad = root / "seed_bad"
        for d in (run1, run2, run_bad):
            d.mkdir()
            (d / "final.ckpt").write_bytes(b"ckpt")

        saved = mod.save_run_config(
            {**base_cfg, "_unidrivevla_meta": {"legacy": 1}, "_recogdrive_meta": {"legacy": 2}},
            run1,
            navsim_tree="2.0",
        )
        assert saved.is_file() and saved.name == "config.yaml"
        import yaml
        saved_doc = yaml.safe_load(saved.read_text(encoding="utf-8"))
        assert "_unidrivevla_meta" not in saved_doc and "_recogdrive_meta" not in saved_doc
        assert saved_doc[mod.META_KEY]["navsim_tree"] == "2.0"
        assert mod.discover_run_config(run1 / "final.ckpt") == saved.resolve()

        # Legacy hydra discovery
        hydra_cfg = run2 / "code" / "hydra" / "config.yaml"
        hydra_cfg.parent.mkdir(parents=True)
        hydra_cfg.write_text(yaml.safe_dump(base_cfg), encoding="utf-8")
        assert mod.discover_run_config(run2 / "final.ckpt") == hydra_cfg.resolve()

        replayed, cfgs = mod.load_replay_config(
            [run1 / "final.ckpt", run2 / "final.ckpt"],
            overrides=["agent.profile.flow_noise_temperature=0.0", "evaluator.navsim.split=navtest"],
        )
        assert len(cfgs) == 2
        assert replayed["agent"]["train_vlm"] is False
        assert replayed["agent"]["gradient_checkpointing"] is False
        assert replayed["agent"]["profile"]["flow_noise_temperature"] == 0.0
        assert replayed["evaluator"]["navsim"]["split"] == "navtest"

        # Reject locked agent override
        try:
            mod.load_replay_config(run1 / "final.ckpt", overrides=["agent.vlm_variant=evil"])
            raise AssertionError("expected ValueError on locked agent override")
        except ValueError as exc:
            assert "locked" in str(exc)

        # Reject multi-seed mismatch
        bad_cfg = json.loads(json.dumps(base_cfg))
        bad_cfg["agent"]["profile"]["horizon"] = 6
        mod.save_run_config(bad_cfg, run_bad)
        try:
            mod.load_replay_config([run1 / "final.ckpt", run_bad / "final.ckpt"])
            raise AssertionError("expected ValueError on multi-seed locked field mismatch")
        except ValueError as exc:
            assert "mismatch" in str(exc)


# --------------------------------------------------------------------------- 6. Muon Optimizer

def check_muon_optimizer():
    import torch
    from torch import nn

    mod = _import_leaf("drivevla.train.optim", "train/optim.py")
    torch.manual_seed(0)
    # fp32 linear + bias
    model = nn.Sequential(nn.Linear(16, 32), nn.SiLU(), nn.Linear(32, 8))
    opt = mod.Muon(model.parameters(), lr=5e-3, weight_decay=0.01)
    x = torch.randn(4, 16)
    y = torch.randn(4, 8)
    losses = []
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(x), y)
        losses.append(float(loss.item()))
        loss.backward()
        opt.step()
    assert losses[-1] < losses[0], f"Muon failed to decrease loss: {losses}"

    # bf16 master weight creation + state_dict reload preserves fp32 master
    bf_lin = nn.Linear(16, 16, dtype=torch.bfloat16)
    opt_bf = mod.Muon(bf_lin.parameters(), lr=1e-3)
    out = bf_lin(torch.randn(2, 16, dtype=torch.bfloat16)).float().pow(2).mean()
    out.backward()
    opt_bf.step()
    assert opt_bf.state[bf_lin.weight]["master"].dtype == torch.float32
    assert opt_bf.state[bf_lin.bias]["master"].dtype == torch.float32
    sd = opt_bf.state_dict()
    opt_bf2 = mod.Muon(bf_lin.parameters(), lr=1e-3)
    opt_bf2.load_state_dict(sd)
    assert opt_bf2.state[bf_lin.weight]["master"].dtype == torch.float32


# --------------------------------------------------------------------------- 7. Adapter Template

def check_adapter_template():
    import torch

    mod = _import_leaf("drivevla.adapters.template", "adapters/template.py")
    policy = mod.EgoMLPPolicy(num_poses=8, interval_length=0.5, history_poses=4, hidden_dim=32)
    assert policy.trajectory_sampling.num_poses == 8
    assert policy.trajectory_sampling.interval_length == 0.5

    transform = policy.worker_transform(train=True)
    feat, tgt = transform(
        {
            "history_trajectory": np.zeros((4, 3), dtype=np.float32),
            "ego_velocity": np.array([5.0, 0.0, 0.0], dtype=np.float32),
            "ego_acceleration": np.zeros(3, dtype=np.float32),
        },
        {"trajectory": np.ones((8, 3), dtype=np.float32)},
    )
    batch_f = {k: v.unsqueeze(0).repeat(2, *([1] * v.ndim)) for k, v in feat.items()}
    batch_t = {k: v.unsqueeze(0).repeat(2, *([1] * v.ndim)) for k, v in tgt.items()}

    policy.train()
    out_train = policy(batch_f, batch_t)
    assert torch.isfinite(out_train.loss)
    opt = policy.get_optimizers()
    opt.zero_grad()
    out_train.loss.backward()
    opt.step()

    policy.eval()
    with torch.no_grad():
        out_eval = policy(batch_f)
    assert out_eval["pred_traj"].shape == (2, 8, 3)
    assert torch.isfinite(policy.compute_loss(batch_f, batch_t, out_eval))

    # NaN kinematics sanitization + checkpoint_path round-trip via initialize()
    feat_nan, _ = transform(
        {
            "history_trajectory": np.full((4, 3), np.nan, dtype=np.float32),
            "ego_velocity": np.array([np.nan, 1.0, np.nan], dtype=np.float32),
            "ego_acceleration": np.array([0.0, np.nan, np.nan], dtype=np.float32),
        },
        {},
    )
    assert torch.isfinite(feat_nan["history_trajectory"]).all()
    assert torch.isfinite(feat_nan["ego_kinematics"]).all()

    ckpt_mod = _import_leaf("drivevla.distributed.checkpoint", "distributed/checkpoint.py")
    ckpt_ext = ".safetensors" if importlib.util.find_spec("safetensors") is not None else ".ckpt"
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / f"ego_mlp{ckpt_ext}"
        ckpt_mod.save_model_checkpoint(ckpt_path, policy.state_dict())
        reloaded = mod.EgoMLPPolicy(
            num_poses=8, interval_length=0.5, history_poses=4, hidden_dim=32,
            checkpoint_path=str(ckpt_path),
        )
        reloaded.initialize(strict=True)
        for k, v in policy.state_dict().items():
            assert torch.allclose(reloaded.state_dict()[k], v)

    # Guard against drivevla/train/ package shadowing drivevla/train.py in CLI dispatch
    import ast
    train_init_src = (PACKAGE / "train" / "__init__.py").read_text(encoding="utf-8")
    tree = ast.parse(train_init_src)
    fn_names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert "main" in fn_names, "drivevla/train/__init__.py must define callable main()"
    if importlib.util.find_spec("hydra") is not None:
        train_pkg = _import_leaf("drivevla.train", "train/__init__.py")
        assert callable(getattr(train_pkg, "main", None)), "drivevla.train must export callable main"


# --------------------------------------------------------------------------- 8. Eval Runner Helpers

def check_eval_runner_helpers():
    mod = _import_leaf("drivevla.eval.runner", "eval/runner.py")
    # Circular heading wraparound: +179 deg & -179 deg -> +-180 deg (pi), NOT 0!
    a1 = np.array([[1.0, 2.0, math.radians(179.0)], [2.0, 4.0, math.radians(10.0)]], dtype=np.float32)
    a2 = np.array([[3.0, 6.0, math.radians(-179.0)], [4.0, 8.0, math.radians(-10.0)]], dtype=np.float32)
    avg = mod.average_trajectories([{"s0": a1, "only1": a1}, {"s0": a2, "only2": a2}])
    assert list(avg.keys()) == ["s0"]
    assert np.allclose(avg["s0"][:, :2], [[2.0, 4.0], [3.0, 6.0]], atol=1e-5)
    assert abs(abs(float(avg["s0"][0, 2])) - math.pi) < 1e-4
    assert abs(float(avg["s0"][1, 2])) < 1e-5

    # Dict-valued prediction ensemble (e.g. LEAD)
    d_avg = mod.average_trajectories([
        {"s0": {"pred_traj": a1[:, :2], "pred_target_speed_scalar": 4.0}},
        {"s0": {"pred_traj": a2[:, :2], "pred_target_speed_scalar": 6.0}},
    ])
    assert np.allclose(d_avg["s0"]["pred_traj"], [[2.0, 4.0], [3.0, 6.0]], atol=1e-5)
    assert abs(d_avg["s0"]["pred_target_speed_scalar"] - 5.0) < 1e-6

    agg = mod.aggregate_seed_metrics({
        "seed_00": {"nuscenes": {"ADE": 0.50, "ok": True}},
        "seed_01": {"nuscenes": {"ADE": 0.70, "error_free": 1.0}},
        "seed_02": {"nuscenes": {"error": "boom"}},
    })
    assert abs(agg["nuscenes"]["ADE"]["mean"] - 0.60) < 1e-9
    assert agg["nuscenes"]["ADE"]["n"] == 2 and agg["nuscenes"]["ADE"]["std"] > 0.1
    md = mod.format_summary_markdown({
        "mode": "multi_seed", "benchmarks": ["nuscenes"], "checkpoints": ["a", "b"],
        "aggregate_mean_std": agg, "errors": [{"seed": "seed_02", "benchmark": "nuscenes", "error": "boom"}],
    })
    assert "UniDriveVLA Evaluation Summary" in md and "0.6000 ±" in md and "boom" in md


# --------------------------------------------------------------------------- 9. AlpaSim Helpers

def check_alpasim_helpers():
    mod = _import_leaf("drivevla.closedloop.alpasim", "closedloop/alpasim.py")
    rect_mod = _import_leaf("drivevla.data.camera_rectification", "data/camera_rectification.py")

    straight_wp = np.array([[5.0, 0.1], [12.0, 0.2], [20.0, 0.0]])
    left_wp = np.array([[5.0, 0.5], [12.0, 3.5], [20.0, 8.0]])
    right_wp = np.array([[5.0, -0.5], [12.0, -3.5], [20.0, -8.0]])
    assert mod.route_command_name(straight_wp, 10.0) == "straight"
    assert mod.route_command_name(left_wp, 10.0) == "left"
    assert mod.route_command_name(right_wp, 10.0) == "right"
    assert mod.route_command(left_wp, 10.0) == 0

    yaw = math.pi / 2.0
    mat = mod.pose_to_matrix(10.0, 20.0, 0.5, (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)))
    assert np.allclose(mat[:3, :3].T @ mat[:3, :3], np.eye(3), atol=1e-9)
    assert abs(mod.quaternion_yaw((math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))) - yaw) < 1e-9

    world = mod.ego_to_world_poses(np.array([[2.0, 0.0], [4.0, 0.0]]), np.array([10.0, 20.0, math.pi / 2.0]))
    assert np.allclose(world[:, :2], [[10.0, 22.0], [10.0, 24.0]], atol=1e-6)
    assert np.allclose(world[:, 2], [math.pi / 2.0, math.pi / 2.0], atol=1e-6)

    # Decode JPEG + rectifier K_virtual preservation
    arr = np.full((48, 64, 3), 180, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=95)
    target = rect_mod.VirtualCameraTarget.from_fov(64, 48, hfov_deg=60.0)
    rectifier = rect_mod.FThetaRectifier(
        rect_mod.FThetaIntrinsics(64, 48, 31.5, 23.5, fw_poly=(0.0, 45.0)), target
    )
    rgb, k_mat = mod.decode_camera_observation(
        ("camera_front_wide_120fov", buf.getvalue()),
        view="front",
        rectifiers={"camera_front_wide_120fov": rectifier},
    )
    assert rgb.shape == (48, 64, 3) and rgb.dtype == np.uint8
    assert k_mat is not None and np.allclose(k_mat, target.intrinsic_matrix(), atol=1e-12)


# --------------------------------------------------------------------------- 10. Dual-Layer Vis Report

def check_vis_report_core():
    mod = _import_leaf("drivevla.vis.report", "vis/report.py")

    # Camera looking along ego +x: cam_x = -ego_y, cam_y = -ego_z, cam_z = ego_x
    ego2cam = np.array([
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)
    sensor2ego = np.linalg.inv(ego2cam)
    k_mat = np.array([[100.0, 0.0, 64.0], [0.0, 100.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    uv, valid = mod.project_ego_points_to_camera(np.array([[10.0, 0.0, 0.0], [-5.0, 0.0, 0.0]]), k_mat, sensor2ego, (96, 128))
    assert valid.tolist() == [True, False]
    assert np.allclose(uv[0], [64.0, 48.0], atol=1e-6)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cam_img = np.full((96, 128, 3), 40, dtype=np.uint8)
        frame = mod.VisFrame(
            token="scene_worst",
            cameras=[{"view": "front", "image": cam_img, "intrinsic": k_mat, "sensor2ego": sensor2ego}],
            gt_traj=np.array([[4.0, 0.0], [8.0, 0.2], [12.0, 0.5]]),
            pred_traj=np.array([[4.0, 0.5], [8.0, 2.5], [12.0, 4.5]]),
            sample_trajs_fan=np.array([[[4.0, 0.2], [8.0, 1.5], [12.0, 3.0]]]),
            pred_route=np.array([[2.0, 0.0], [10.0, 0.0]]),
            boxes_3d=np.array([[10.0, 0.0, 0.0, 4.5, 2.0, 1.6, 0.0]]),
            map_polylines=[("divider", np.array([[2.0, -1.8], [15.0, -1.8]]))],
            speed_f32=8.5,
            target_speed_f32=6.0,
            min_ttc=1.2,
            violation_flags=["collision"],
            reasoning_text="Slowing for lead vehicle.",
        )
        png = mod.render_calibration_overlay(frame, root / "calib.png")
        assert png.is_file() and png.stat().st_size > 200
        with Image.open(png) as im:
            assert im.size == (128, 96)

        good_frame = mod.VisFrame(
            token="scene_good",
            gt_traj=np.array([[4.0, 0.0], [8.0, 0.0]]),
            pred_traj=np.array([[4.0, 0.05], [8.0, 0.05]]),
        )
        selected = mod.select_worst_k_scenes([good_frame, frame], worst_k=1, stratified_k=1)
        assert selected[0][0] == "worst" and selected[0][1].token == "scene_worst"
        assert selected[1][0] == "stratified" and selected[1][1].token == "scene_good"

        html_out = mod.generate_html_report([good_frame, frame], root / "report.html", summary_metrics={"ADE": 1.25})
        text = html_out.read_text(encoding="utf-8")
        assert "<svg" in text and "scene_worst" in text and "collision" in text and "Slowing for lead vehicle." in text

        # Unified cross-repo public adapters (real signature-compatible functions, NOT broken raw aliases)
        assert mod.project_points_to_image is not mod.project_ego_points_to_camera
        assert mod.render_calib_check is not mod.render_calibration_overlay
        assert mod.generate_worst_k_html is not mod.generate_html_report
        for alias in ("project_points_to_image", "render_calib_check", "generate_worst_k_html"):
            assert alias in mod.__all__
        vis_init_src = (PACKAGE / "vis" / "__init__.py").read_text(encoding="utf-8")
        for alias in ("project_points_to_image", "render_calib_check", "generate_worst_k_html"):
            assert alias in vis_init_src

        # 1. project_points_to_image takes (points_ego, K, ego2cam, *, min_depth_m=0.2) directly
        uv2, valid2 = mod.project_points_to_image(
            np.array([[10.0, 0.0, 0.0], [0.1, 0.0, 0.0], [-5.0, 0.0, 0.0], [10.0, float("nan"), 0.0]]),
            k_mat,
            ego2cam,
            min_depth_m=0.2,
        )
        assert valid2.tolist() == [True, False, False, False]
        assert np.allclose(uv2[0], [64.0, 48.0], atol=1e-6)

        # 2. render_calib_check renders onto a single camera image and returns PIL.Image.Image
        calib_out = root / "calib_single.png"
        calib_img = mod.render_calib_check(
            cam_img,
            k_mat,
            ego2cam,
            trajectory=np.array([[4.0, 0.0, 0.0], [8.0, 0.2, 0.1], [12.0, 0.5, 0.2]]),
            boxes_3d=np.array([[10.0, 0.0, 0.0, 4.5, 2.0, 1.6, 0.0]]),
            map_polylines=[np.array([[2.0, -1.8], [15.0, -1.8]])],
            ground_z=0.0,
            out_path=calib_out,
        )
        assert isinstance(calib_img, Image.Image) and calib_img.size == (128, 96)
        assert calib_out.is_file() and calib_out.stat().st_size > 200
        assert not np.array_equal(np.asarray(calib_img), cam_img)

        # 3. generate_worst_k_html accepts output_dir + recogdrive-style records & VisFrame
        triage_dir = root / "worst_k_dir"
        records = [
            {
                "token": "rec_high",
                "score": 0.95,
                "front_image": cam_img,
                "gt_traj": np.array([[4.0, 0.0], [8.0, 0.0]]),
                "pred_traj": np.array([[4.0, 0.05], [8.0, 0.05]]),
                "history": np.array([[-2.0, 0.0], [0.0, 0.0]]),
            },
            {
                "token": "rec_worst",
                "score": 0.12,
                "front_image": cam_img,
                "gt_traj": np.array([[4.0, 0.0], [8.0, 0.0]]),
                "pred_traj": np.array([[4.0, 2.0], [8.0, 4.0]]),
                "sample_fan": [np.array([[4.0, 1.0], [8.0, 2.0]])],
                "map_polylines": [np.array([[2.0, -1.5], [10.0, -1.5]])],
                "violations": ["offroad"],
                "command": "turn_left",
            },
            mod.VisFrame(
                token="vf_mid",
                gt_traj=np.array([[4.0, 0.0], [8.0, 0.0]]),
                pred_traj=np.array([[4.0, 0.5], [8.0, 1.0]]),
                metrics={"score": 0.45},
            ),
        ]
        triage_html = mod.generate_worst_k_html(
            records, triage_dir, top_k=2, sort_by="score", ascending=True, title="Triage Check"
        )
        assert triage_html == triage_dir / "report.html" and triage_html.is_file()
        triage_text = triage_html.read_text(encoding="utf-8")
        assert "Triage Check" in triage_text and "rec_worst" in triage_text and "vf_mid" in triage_text
        assert "rec_high" not in triage_text and "offroad" in triage_text and "turn_left" in triage_text
        assert triage_text.index("rec_worst") < triage_text.index("vf_mid")


def check_vis_report_from_shards():
    sharding = _import_leaf("drivevla.eval.sharding", "eval/sharding.py")
    vis = _import_leaf("drivevla.vis.report", "vis/report.py")
    # Ensure vis.generate_eval_report resolves read_trajectories_table even without omegaconf
    if "drivevla.eval.sharding" not in sys.modules:
        sys.modules["drivevla.eval.sharding"] = sharding
    with tempfile.TemporaryDirectory() as tmp:
        eval_dir = Path(tmp) / "eval_run"
        eval_dir.mkdir()
        (eval_dir / "summary.json").write_text(
            json.dumps({"aggregate_mean_std": {"nuscenes": {"ADE": {"mean": 0.42, "std": 0.01, "n": 2}}}}),
            encoding="utf-8",
        )
        preds = {
            "tok_0": {
                "pred_traj": np.array([[2.0, 0.0], [4.0, 0.1]]),
                "gt_traj": np.array([[2.0, 0.0], [4.0, 0.0]]),
                "violation_flags": [],
                "is_emergency": False,
            },
            "tok_1": {
                "pred_traj": np.array([[2.0, 1.5], [4.0, 3.5]]),
                "gt_traj": np.array([[2.0, 0.0], [4.0, 0.0]]),
                "violation_flags": ["collision", "ttc_low"],
                "reasoning_text": "Emergency braking for crossing pedestrian",
                "metrics": {"ADE": 1.75, "EPDMS": 0.25},
                "is_emergency": True,
            },
        }
        shard_path = sharding.write_trajectories_table(
            preds, eval_dir / "trajectories_shard_000_of_001.parquet", shard_index=0, num_shards=1
        )
        merged = sharding.merge_and_verify_shards([shard_path], expected_num_scenes=2)
        assert merged["tok_1"]["violation_flags"] == ["collision", "ttc_low"]
        assert merged["tok_1"]["reasoning_text"] == "Emergency braking for crossing pedestrian"
        assert merged["tok_1"]["metrics"] == {"ADE": 1.75, "EPDMS": 0.25}
        assert merged["tok_1"]["is_emergency"] is True
        assert merged["tok_0"]["violation_flags"] == [] and merged["tok_0"]["is_emergency"] is False
        out_html = vis.generate_eval_report(eval_dir, eval_dir / "report.html", worst_k=1, stratified_k=1)
        content = out_html.read_text(encoding="utf-8")
        assert "tok_1" in content and "nuscenes/ADE" in content and "<svg" in content
        assert "collision" in content and "Emergency braking for crossing pedestrian" in content


# --------------------------------------------------------------------------- 11. 4-Stage Verifier & CLI

def check_verify_4stage():
    mod = _import_leaf("drivevla.tools.verify", "tools/verify.py")
    reports = mod.run_all_self_tests()
    assert all(reports[k]["passed"] for k in ("stage1", "stage2", "stage3", "stage4"))

    # Confirm 1-pixel uint8 drift fails Stage 1 loudly
    a = {"img": np.zeros((4, 4, 3), dtype=np.uint8)}
    b = {"img": np.zeros((4, 4, 3), dtype=np.uint8)}
    b["img"][0, 0, 0] = 1
    try:
        mod.check_batch_parity(a, b, float_atol=0.0, int_exact=True)
        raise AssertionError("expected Stage 1 AssertionError on 1-pixel uint8 drift")
    except AssertionError as exc:
        assert "exact non-float mismatch" in str(exc)


def check_cli_and_trainer_hooks():
    cli = _import_leaf("drivevla.cli", "cli.py")
    assert cli.SUBCOMMANDS == ("train", "eval", "infer", "serve", "cache")
    assert "recipes" not in cli.SUBCOMMANDS and "verify" not in cli.SUBCOMMANDS and "soup" not in cli.SUBCOMMANDS
    parsed = cli.build_parser().parse_args([
        "eval", "-c", "s0.safetensors", "s1.safetensors", "-b", "nuscenes", "navsim",
        "-o", "out_eval", "--ensemble", "--html-report", "--require-cache-manifest",
        "--training-config", "cfg.yaml", "evaluator.navsim.split=navtest",
    ])
    assert parsed.command == "eval" and parsed.ensemble is True and parsed.html_report is True
    assert parsed.require_cache_manifest is True and parsed.config == "cfg.yaml"
    assert parsed.checkpoint == ["s0.safetensors", "s1.safetensors"] and parsed.benchmarks == ["nuscenes", "navsim"]

    trainer_src = (PACKAGE / "train" / "trainer.py").read_text(encoding="utf-8")
    assert "save_run_config" in trainer_src and "SIGTERM" in trainer_src and "prev_sigterm" in trainer_src
    assert "save_model_checkpoint" in trainer_src and "clear_state_dict_cache" in trainer_src
    runner_src = (PACKAGE / "eval" / "runner.py").read_text(encoding="utf-8")
    assert "use_model_init_dtypes" in runner_src and 'set_float32_matmul_precision("highest")' in runner_src
    assert "contract_warnings" in runner_src and "require_cache_manifest" in runner_src
    navsim_src = (PACKAGE / "eval" / "navsim.py").read_text(encoding="utf-8")
    assert "GlobalHydra" in navsim_src and "skipping partial-shard official replay scoring" in navsim_src
    cli_src = (PACKAGE / "cli.py").read_text(encoding="utf-8")
    assert "alpasim" in cli_src and "--protocol" in cli_src and "lead_server" in cli_src and "cache_pack" in cli_src


# --------------------------------------------------------------------------- 12. Package Rename & Closed-Loop Evaluators

def check_package_rename_and_legacy_compat():
    import re

    # 1. Zero legacy PR-numbered filenames or code symbols inside drivevla/, and zero check_*.py inside drivevla/tools/
    legacy_tag = "pr" + "10"
    legacy_files = [
        p.relative_to(PACKAGE).as_posix()
        for p in PACKAGE.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts and legacy_tag in p.name.lower()
    ]
    assert not legacy_files, f"stale legacy-numbered filenames remain: {legacy_files}"
    legacy_code_hits = [
        p.relative_to(PACKAGE).as_posix()
        for p in PACKAGE.rglob("*")
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.suffix in (".py", ".yaml", ".sh", ".json")
        and legacy_tag in p.read_text(encoding="utf-8", errors="ignore").lower()
    ]
    assert not legacy_code_hits, f"stale legacy-numbered identifiers remain in files: {legacy_code_hits}"
    stale_tool_checks = [
        p.name for p in (PACKAGE / "tools").glob("check_*.py")
    ] + (["run_checks.py"] if (PACKAGE / "tools" / "run_checks.py").exists() else [])
    assert not stale_tool_checks, f"check scripts should live in drivevla/tests/, not tools/: {stale_tool_checks}"

    # 2. Zero top-level unidrivevla imports inside drivevla/
    bad_imports = []
    import_re = re.compile(r"^\s*(?:from|import)\s+unidrivevla\b", re.MULTILINE)
    for py_path in PACKAGE.rglob("*.py"):
        if "__pycache__" in py_path.parts:
            continue
        text = py_path.read_text(encoding="utf-8")
        if import_re.search(text):
            bad_imports.append(py_path.relative_to(PACKAGE).as_posix())
    assert not bad_imports, f"stale top-level unidrivevla imports remain: {bad_imports}"

    # 3. normalize_legacy_target preserves drivevla.models.unidrivevla.* and migrates unidrivevla.*
    adapters_init = (PACKAGE / "adapters" / "__init__.py").read_text(encoding="utf-8")
    assert "def normalize_legacy_target(" in adapters_init
    assert "DRIVEVLA_VLM_PATH" in adapters_init and "UNIDRIVE_VLM_PATH" in adapters_init

    # 4. Closed-loop protocol index & templates exist
    cl_pkg = importlib.import_module("drivevla.closedloop")
    assert set(cl_pkg.PROTOCOLS) == {"neuroncap", "alpasim", "hugsim", "bench2drive", "lead"}
    assert set(cl_pkg.SERVER_PROTOCOLS) == {"neuroncap", "alpasim", "lead"}
    assert (PACKAGE / "config" / "eval" / "odyssey_template.yaml").is_file()
    assert (PACKAGE / "config" / "eval" / "navsafe_template.yaml").is_file()


def check_legacy_config_replay_migration():
    import yaml

    mod = _import_leaf("drivevla.config.replay", "config/replay.py")
    legacy_cfg = {
        "_unidrivevla_meta": {"version": 1},
        "_recogdrive_meta": {"version": 1},
        "data_loader": "navsim",
        "agent": {
            "_target_": "unidrivevla.adapters.unidrivevla.UniDriveVLAPolicy",
            "vlm_variant": "qwen3_vl",
            "with_motion": False,
            "train_vlm": True,
            "gradient_checkpointing": True,
            "profile": {
                "name": "navsim",
                "frame": "ego",
                "horizon": 8,
                "pose_interval": 0.5,
                "cameras": ["front"],
                "view_tokens": ["<F>"],
                "commands": ["left", "straight", "right"],
                "status_layout": ["vel_x", "vel_y"],
                "prompt_style": "ego",
            },
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ckpt = root / "last.ckpt"
        ckpt.write_bytes(b"ckpt")
        (root / "resolved_config.yaml").write_text(
            yaml.safe_dump(legacy_cfg) + "\ncreated_at: 2026-01-02T03:04:05Z\n",
            encoding="utf-8",
        )
        replayed, _ = mod.load_replay_config(ckpt)
        assert replayed["agent"]["_target_"] == "drivevla.adapters.unidrivevla.UniDriveVLAPolicy"
        assert "_unidrivevla_meta" not in replayed and "_recogdrive_meta" not in replayed
        assert isinstance(replayed["created_at"], str) and "2026-01-02" in replayed["created_at"]

    # P0 #3: normalize_legacy_config must recursively rewrite nested non-dict Mapping / non-list Sequence (DictConfig/ListConfig)
    from collections.abc import Mapping as _Mapping, Sequence as _Sequence

    class _FakeDictConfig(_Mapping):
        def __init__(self, d):
            self._d = d
        def __getitem__(self, k):
            return self._d[k]
        def __iter__(self):
            return iter(self._d)
        def __len__(self):
            return len(self._d)

    class _FakeListConfig(_Sequence):
        def __init__(self, xs):
            self._xs = list(xs)
        def __getitem__(self, i):
            return self._xs[i]
        def __len__(self):
            return len(self._xs)

    nested = _FakeDictConfig({
        "_recogdrive_meta": {"v": 1},
        "agent": _FakeDictConfig({
            "_target_": "recogdrive.adapters.Foo",
            "hooks": _FakeListConfig([
                _FakeDictConfig({"_target_": "unidrivevla.hooks.Bar"}),
            ]),
        }),
    })
    norm = mod.normalize_legacy_config(nested)
    assert "_recogdrive_meta" not in norm
    assert norm["agent"]["_target_"] == "drivevla.adapters.Foo"
    assert norm["agent"]["hooks"][0]["_target_"] == "drivevla.hooks.Bar"


def check_closedloop_and_odyssey_evaluators():
    import socket
    import types

    saved_modules = {}
    try:
        if importlib.util.find_spec("omegaconf") is not None:
            importlib.import_module("drivevla.eval")
            cl = importlib.import_module("drivevla.eval.closedloop")
            od = importlib.import_module("drivevla.eval.odyssey")
            reg = importlib.import_module("drivevla.eval.registry")
        else:
            for mod_name in ("drivevla.eval", "drivevla.eval.registry", "drivevla.eval.closedloop", "drivevla.eval.odyssey"):
                saved_modules[mod_name] = sys.modules.get(mod_name)
            eval_pkg = types.ModuleType("drivevla.eval")
            eval_pkg.__path__ = [str(PACKAGE / "eval")]
            eval_pkg.__package__ = "drivevla.eval"
            sys.modules["drivevla.eval"] = eval_pkg
            reg = _load_module_direct("drivevla.eval.registry", PACKAGE / "eval" / "registry.py")
            cl = _load_module_direct("drivevla.eval.closedloop", PACKAGE / "eval" / "closedloop.py")
            od = _load_module_direct("drivevla.eval.odyssey", PACKAGE / "eval" / "odyssey.py")

        _run_closedloop_and_odyssey_checks(cl, od, reg, socket)
    finally:
        for mod_name, prev in saved_modules.items():
            if prev is None:
                sys.modules.pop(mod_name, None)
            else:
                sys.modules[mod_name] = prev


def _run_closedloop_and_odyssey_checks(cl, od, reg, socket):

    for name in ("neuroncap", "alpasim", "hugsim", "navsafe", "lead_closedloop", "b2d_closedloop", "odyssey"):
        assert name in reg.EVALUATORS, f"evaluator {name!r} not registered"

    # Placeholder expansion & text/JSON parsing
    assert cl._expand("{output_dir}/{protocol}", {"output_dir": "/tmp/a", "protocol": "navsafe"}) == "/tmp/a/navsafe"
    alpasim_txt = (
        "collision_at_fault: mean = 0.05\n"
        "offroad: mean = 0.02\n"
        "| Overall | collision_rear | duration_frac_20s |\n"
        "| model | 0.01 | 0.98 |\n"
    )
    parsed_txt = cl._text_values(alpasim_txt)
    assert abs(parsed_txt["collision_at_fault"] - 0.05) < 1e-9
    assert abs(parsed_txt["duration_frac_20s"] - 0.98) < 1e-9

    # Reject bool & NaN metrics
    try:
        cl._finite_metrics({"bad": True})
        raise AssertionError("expected ValueError on bool metric")
    except ValueError:
        pass
    try:
        cl._finite_metrics({"bad": float("nan")})
        raise AssertionError("expected ValueError on NaN metric")
    except ValueError:
        pass

    # End-to-end closedloop.run() with fake simulator + nested CARLA JSON
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "run_b2d"
        sim_code = (
            "import json, pathlib, sys; "
            "p = pathlib.Path(sys.argv[1]); "
            "p.write_text(json.dumps({'_checkpoint': {'global_record': {'scores': "
            "{'score_composed': 72.5, 'score_route': 95.0, 'score_penalty': 0.763}}}}), encoding='utf-8')"
        )
        cfg = {
            "protocol": "b2d_closedloop",
            "policy_owned_by_simulator": True,
            "simulator_command": [sys.executable, "-c", sim_code, str(out_dir / "leaderboard_results.json")],
            "result_file": "leaderboard_results.json",
            "metrics": cl.DEFAULT_METRICS["b2d_closedloop"],
            "simulator_env": [],
            "policy_env": [],
            "checkpoint": str(Path(tmp) / "dummy.ckpt"),
        }
        res = cl.run(cfg, out_dir)
        assert abs(res["driving_score"] - 72.5) < 1e-6 and abs(res["route_completion"] - 95.0) < 1e-6
        assert (out_dir / "drivevla_result.json").is_file()
        status = json.loads((out_dir / "closedloop_run_status.json").read_text(encoding="utf-8"))
        assert status["success"] is True

        # End-to-end closedloop.run() with a live HTTP /alive policy subprocess + simulator subprocess
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            free_port = s.getsockname()[1]
        policy_code = (
            "from http.server import BaseHTTPRequestHandler, HTTPServer\n"
            "import sys\n"
            "class H(BaseHTTPRequestHandler):\n"
            "  def log_message(self, *a): pass\n"
            "  def do_GET(self):\n"
            "    self.send_response(200 if self.path == '/alive' else 404); self.end_headers(); self.wfile.write(b'true')\n"
            "HTTPServer(('127.0.0.1', int(sys.argv[1])), H).serve_forever(poll_interval=0.1)\n"
        )
        ncap_sim = (
            "import json, pathlib, sys, urllib.request; "
            "r = urllib.request.urlopen(f'http://127.0.0.1:{sys.argv[1]}/alive', timeout=5); "
            "assert r.status == 200; "
            "pathlib.Path(sys.argv[2]).write_text(json.dumps({'ncap_score': 3.75}), encoding='utf-8')"
        )
        out_ncap = Path(tmp) / "run_ncap"
        ncap_cfg = {
            "protocol": "neuroncap",
            "policy_owned_by_simulator": False,
            "policy_command": [sys.executable, "-c", policy_code, str(free_port)],
            "policy_host": "127.0.0.1",
            "policy_port": free_port,
            "readiness": "http",
            "policy_startup_timeout_s": 15,
            "simulator_timeout_s": 15,
            "simulator_command": [sys.executable, "-c", ncap_sim, str(free_port), str(out_ncap / "metrics.json")],
            "result_file": "metrics.json",
            "metrics": cl.DEFAULT_METRICS["neuroncap"],
            "simulator_env": [],
            "policy_env": [],
        }
        ncap_res = cl.run(ncap_cfg, out_ncap)
        assert abs(ncap_res["ncap_score"] - 3.75) < 1e-6

        # Odyssey JSON + CSV parsing
        od_dir = Path(tmp) / "odyssey"
        od_dir.mkdir()
        (od_dir / "metrics.json").write_text(
            json.dumps({"RouteDS": 64.2, "SDC": 0.91, "PLCA": 0.88, "PLCS": 0.85, "Eff": 0.92, "Comf": 0.95}),
            encoding="utf-8",
        )
        ev = od.OdysseyEvaluator.__new__(od.OdysseyEvaluator)
        ev.section = {"result_file": "metrics.json", "metrics": {}}
        od_json = ev.read_result(od_dir)
        assert abs(od_json["route_ds"] - 64.2) < 1e-6 and abs(od_json["comfort"] - 0.95) < 1e-6

        (od_dir / "scores.csv").write_text("RouteDS,SDC,Eff\n50.0,0.8,0.85\n68.4,0.93,0.91\n", encoding="utf-8")
        ev.section = {"result_file": "scores.csv", "metrics": {}}
        od_csv = ev.read_result(od_dir)
        assert abs(od_csv["route_ds"] - 68.4) < 1e-6 and abs(od_csv["efficiency"] - 0.91) < 1e-6


def check_unified_vqa_and_safetensors_meta():
    import json as _json

    # 1. Unified VQA JSONL normalizer (conversations + question/answer + image_root traversal guard)
    if importlib.util.find_spec("torch") is not None:
        vqa_mod = _import_leaf("drivevla.data.vqa", "data/vqa.py")
        with tempfile.TemporaryDirectory() as tmp:
            img_root = Path(tmp) / "imgs"
            img_root.mkdir()
            (img_root / "a.jpg").write_bytes(b"jpg")
            paths, convs = vqa_mod.normalize_vqa_record(
                {"images": ["a.jpg"], "question": "What is ahead?", "answer": "A car."},
                image_root=img_root,
            )
            assert len(paths) == 1 and Path(paths[0]).name == "a.jpg"
            assert convs[0]["from"] == "human" and "<image>" in convs[0]["value"] and convs[1]["value"] == "A car."
            try:
                vqa_mod.normalize_vqa_record(
                    {"image": "../escape.jpg", "question": "q", "answer": "a"},
                    image_root=img_root,
                )
                raise AssertionError("expected path traversal rejection")
            except ValueError as exc:
                assert "escapes" in str(exc)

    # 2. Real safetensors 0-tensor metadata header round-trip (on envs with safetensors installed)
    if importlib.util.find_spec("safetensors") is not None:
        from safetensors import safe_open
        from safetensors.numpy import save_file as np_save_file

        with tempfile.TemporaryDirectory() as tmp:
            sf_path = Path(tmp) / "last.safetensors"
            meta_payload = {
                "_drivevla_meta_encoding": "json",
                "agent_config": _json.dumps({"_target_": "drivevla.adapters.unidrivevla.UniDriveVLAPolicy", "with_motion": False}),
                "compute_parameter_dtypes": _json.dumps({"w": "bfloat16"}),
            }
            np_save_file({"w": np.ones((2, 3), dtype=np.float32)}, str(sf_path), metadata=meta_payload)
            with safe_open(str(sf_path), framework="numpy") as h:
                raw_m = h.metadata()
                assert raw_m["_drivevla_meta_encoding"] == "json"
                assert _json.loads(raw_m["agent_config"])["_target_"] == "drivevla.adapters.unidrivevla.UniDriveVLAPolicy"
                assert _json.loads(raw_m["compute_parameter_dtypes"]) == {"w": "bfloat16"}

    # 3. Checkpoint tied-storage dedup, metadata encoding, legacy .ckpt & legacy_root resume fallback (when torch installed)
    if importlib.util.find_spec("torch") is not None:
        import torch

        ckpt_mod = _import_leaf("drivevla.distributed.checkpoint", "distributed/checkpoint.py")
        base = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        tied = base.view(2, 3)
        prepared = ckpt_mod._prepare_safetensors_state({"a": base, "b": tied})
        assert prepared["a"].untyped_storage().data_ptr() != prepared["b"].untyped_storage().data_ptr()
        assert torch.equal(prepared["a"], prepared["b"])
        enc = ckpt_mod._encode_safetensors_metadata({"k": [1, {"nested": True}]})
        assert enc[ckpt_mod.META_ENCODING_KEY] == "json"
        assert ckpt_mod._decode_safetensors_metadata(enc) == {"k": [1, {"nested": True}]}
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "legacy.ckpt"
            ckpt_mod.save_model_checkpoint(p, {"w": base}, metadata={"compute_parameter_dtypes": {"w": "float32"}})
            assert ckpt_mod.read_checkpoint_metadata(p)["compute_parameter_dtypes"] == {"w": "float32"}
            st, md = ckpt_mod.load_model_checkpoint(p, map_location="cpu")
            assert torch.equal(st["w"], base) and md["compute_parameter_dtypes"] == {"w": "float32"}
            # Legacy resume directory fallback (output_dir/checkpoints -> output_dir/resume)
            legacy_step = Path(tmp) / "checkpoints" / "step_00000010"
            legacy_step.mkdir(parents=True)
            (legacy_step / ckpt_mod.DONE_FILE).write_bytes(b"ok")
            ctx = SimpleNamespace(rank=0, world_size=1, is_main=True, barrier=lambda: None, gloo_group=lambda: None)
            rc = ckpt_mod.ResumeCheckpointer(Path(tmp) / "resume", ctx, async_save=False, legacy_root=Path(tmp) / "checkpoints")
            assert rc.latest() == legacy_step


def check_navsim_preflight():
    import os
    from unittest.mock import patch

    mod = _import_leaf("drivevla.navsim_preflight", "navsim_preflight.py")

    # is_navsim_active coverage
    assert mod.is_navsim_active({"data_loader": "navsim"})
    assert mod.is_navsim_active({"data_loader": "nuscenes", "evaluator": {"name": "navsim"}})
    assert mod.is_navsim_active({"data_loader": "nuscenes", "evaluator": {"name": ["nuscenes", "navsim"]}})
    assert mod.is_navsim_active({"data_loader": "multidomain", "multidomain": {"sources": [{"name": "navsim"}]}})
    assert not mod.is_navsim_active({"data_loader": "nuscenes", "evaluator": {"name": "nuscenes"}})

    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=False):
        os.environ.pop("NAVSIM_TREE", None)
        os.environ.pop("NAVSIM_DEVKIT_ROOT", None)
        root = Path(tmp)

        # 1. Missing log dir fails
        rep_missing = mod.check_navsim_preflight({"navsim_log_path": str(root / "no_such_logs")})
        assert rep_missing["ok"] is False
        assert rep_missing["checks"]["navsim_log_path"]["exists"] is False
        assert any("not found" in err for err in rep_missing["errors"])

        # 2. Empty log dir fails
        empty_logs = root / "empty_logs"
        empty_logs.mkdir()
        rep_empty = mod.check_navsim_preflight({"navsim_log_path": str(empty_logs)})
        assert rep_empty["ok"] is False
        assert any(".pkl" in err for err in rep_empty["errors"])

        # 3. Valid log + camera check passes (both sensor_blobs_path and original_sensor_path)
        logs_dir = root / "logs"
        logs_dir.mkdir()
        sensors_dir = root / "sensors"
        (sensors_dir / "log0").mkdir(parents=True)
        cam_f0 = sensors_dir / "log0" / "cam_f0.jpg"
        cam_b0 = sensors_dir / "log0" / "cam_b0.jpg"
        cam_f0.write_bytes(b"fake-jpeg-front")
        cam_b0.write_bytes(b"fake-jpeg-back")
        log_frames = [
            {
                "token": "tok_0",
                "cams": {
                    "cam_f0": {"data_path": "log0/cam_f0.jpg"},
                    "cam_b0": {"data_path": "log0/cam_b0.jpg"},
                },
            }
        ]
        with (logs_dir / "log0.pkl").open("wb") as stream:
            pickle.dump(log_frames, stream)

        rep_ok = mod.check_navsim_preflight({
            "navsim_log_path": str(logs_dir),
            "sensor_blobs_path": str(sensors_dir),
        }, max_camera_checks=8)
        assert rep_ok["ok"] is True and not rep_ok["errors"], rep_ok
        assert rep_ok["checks"]["navsim_log_path"]["num_logs"] == 1
        assert rep_ok["checks"]["sensor_blobs_path"]["checked"] == 2
        assert rep_ok["checks"]["sensor_blobs_path"]["present"] == 2
        assert rep_ok["checks"]["sensor_blobs_path"]["missing"] == []

        rep_v2 = mod.check_navsim_preflight({
            "navsim_log_path": str(logs_dir),
            "original_sensor_path": str(sensors_dir),
        }, max_camera_checks=1)
        assert rep_v2["ok"] is True and rep_v2["checks"]["original_sensor_path"]["checked"] == 1

        # 4. Missing camera file fails
        cam_b0.unlink()
        rep_missing_cam = mod.check_navsim_preflight({
            "navsim_log_path": str(logs_dir),
            "sensor_blobs_path": str(sensors_dir),
        })
        assert rep_missing_cam["ok"] is False
        assert len(rep_missing_cam["checks"]["sensor_blobs_path"]["missing"]) == 1
        assert any("camera files" in err for err in rep_missing_cam["errors"])
        cam_b0.write_bytes(b"fake-jpeg-back")

        # 5. Metric cache CSV check (missing metadata, valid entries, missing entry on disk)
        mc_dir = root / "metric_cache"
        mc_dir.mkdir()
        rep_no_csv = mod.check_navsim_preflight({"metric_cache_path": str(mc_dir)})
        assert rep_no_csv["ok"] is False and any("CSV" in err for err in rep_no_csv["errors"])

        (mc_dir / "metadata").mkdir()
        mc_entry_0 = mc_dir / "log0" / "tok_0" / "metric_cache.pkl"
        mc_entry_1 = mc_dir / "log0" / "tok_1" / "metric_cache.pkl"
        mc_entry_0.parent.mkdir(parents=True)
        mc_entry_1.parent.mkdir(parents=True)
        mc_entry_0.write_bytes(b"mc0")
        mc_entry_1.write_bytes(b"mc1")
        (mc_dir / "metadata" / "metric_cache_metadata.csv").write_text(
            f"file_name\n{mc_entry_0.as_posix()}\n{mc_entry_1.as_posix()}\n",
            encoding="utf-8",
        )
        rep_mc_ok = mod.check_navsim_preflight({"metric_cache_path": str(mc_dir)})
        assert rep_mc_ok["ok"] is True and rep_mc_ok["checks"]["metric_cache_path"]["indexed_entries"] == 2
        assert rep_mc_ok["checks"]["metric_cache_path"]["sampled_present"] == 2

        mc_entry_1.unlink()
        rep_mc_miss = mod.check_navsim_preflight({"metric_cache_path": str(mc_dir)})
        assert rep_mc_miss["ok"] is False
        assert len(rep_mc_miss["checks"]["metric_cache_path"]["sampled_missing"]) == 1

        # 6. use_cache_without_dataset=True checks LMDB cache + manifest without failing on absent raw logs
        lmdb_cache = root / "sample_cache"
        (lmdb_cache / "train" / "shards").mkdir(parents=True)
        (lmdb_cache / "train" / "index.json").write_text("{}", encoding="utf-8")
        (lmdb_cache / "train" / "cache_manifest.json").write_text("{}", encoding="utf-8")
        rep_cache = mod.check_navsim_preflight({
            "data_loader": "navsim",
            "use_cache_without_dataset": True,
            "cache_path": str(lmdb_cache),
            "navsim_log_path": str(root / "unmounted_logs"),
        })
        assert rep_cache["ok"] is True, rep_cache
        assert rep_cache["checks"]["cache_path"]["layout"] == "lmdb"
        assert rep_cache["checks"]["cache_path"]["has_manifest"] is True
        assert rep_cache["warnings"]  # missing raw logs downgraded to warning in cache_only mode

        (lmdb_cache / "train" / "cache_manifest.json").unlink()
        rep_req_manifest = mod.check_navsim_preflight({
            "data_loader": "navsim",
            "use_cache_without_dataset": True,
            "cache_path": str(lmdb_cache),
            "contract": {"require_cache_manifest": True},
        })
        assert rep_req_manifest["ok"] is False and any("cache_manifest.json" in e for e in rep_req_manifest["errors"])


def check_cli_preflight_and_navsim_options():
    import contextlib
    import os
    import types
    from unittest.mock import patch

    cli = _import_leaf("drivevla.cli", "cli.py")
    _import_leaf("drivevla.contract", "contract.py")
    _import_leaf("drivevla.navsim_devkit", "navsim_devkit.py")
    _import_leaf("drivevla.navsim_preflight", "navsim_preflight.py")

    # 1. CLI flag parsing for train / infer / eval
    tree, pcfg, chk, rest = cli.parse_hydra_cli_flags(
        ["--navsim-tree", "2.0", "--print-config", "data=navsim", "train.max_steps=1"],
        allow_preflight=True,
    )
    assert (tree, pcfg, chk, rest) == ("2.0", True, False, ["data=navsim", "train.max_steps=1"])

    tree, pcfg, chk, rest = cli.parse_hydra_cli_flags(
        ["--navsim-tree=1.1", "--check-only", "data=navsim"],
        allow_preflight=True,
    )
    assert (tree, pcfg, chk, rest) == ("1.1", False, True, ["data=navsim"])

    tree, pcfg, chk, rest = cli.parse_hydra_cli_flags(
        ["--navsim-tree", "2.0", "agent.checkpoint_path=ckpt.safetensors"],
        allow_preflight=False,
    )
    assert (tree, pcfg, chk, rest) == ("2.0", False, False, ["agent.checkpoint_path=ckpt.safetensors"])

    try:
        cli.parse_hydra_cli_flags(["--navsim-tree", "3.0"], allow_preflight=True)
        raise AssertionError("expected ValueError for invalid --navsim-tree")
    except ValueError:
        pass

    eval_parsed = cli.build_parser().parse_args([
        "eval", "-c", "s0.safetensors", "-b", "navsim", "-o", "out", "--navsim-tree", "2.0",
    ])
    assert eval_parsed.navsim_tree == "2.0"

    # 2. --print-config & --check-only never invoke prepare_run_paths and set NAVSIM_TREE before ensure_navsim_on_path
    good_navsim_profile = {
        "name": "navsim", "frame": "ego", "horizon": 8, "pose_interval": 0.5,
        "cameras": [f"c{i}" for i in range(8)], "view_tokens": [f"<V{i}>" for i in range(8)],
        "commands": ["r", "l", "s", "u"], "command_prompts": ["R", "L", "S", "U"],
        "status_layout": ["vel_x", "vel_y", "acc_x", "acc_y"], "prompt_style": "ego",
        "infer_use_gt_ego_status": True,
    }
    observed_env_tree = []

    def _spy_ensure(tree_arg=None):
        observed_env_tree.append((tree_arg, os.environ.get("NAVSIM_TREE")))
        return None

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        logs_dir = root / "logs"
        logs_dir.mkdir()
        with (logs_dir / "l0.pkl").open("wb") as stream:
            pickle.dump([{"token": "t0", "cams": {}}], stream)
        valid_cfg = {
            "data_loader": "navsim",
            "train_test_split": "navtrain",
            "navsim_log_path": str(logs_dir),
            "agent": {"profile": good_navsim_profile},
        }
        orig_tree = os.environ.get("NAVSIM_TREE")
        try:
            os.environ.pop("NAVSIM_TREE", None)
            with patch.object(cli, "_compose_train_config", return_value=valid_cfg), \
                    patch("drivevla.navsim_devkit.ensure_navsim_on_path", side_effect=_spy_ensure), \
                    patch("drivevla.run_paths.prepare_run_paths", side_effect=AssertionError("must not call prepare_run_paths")):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = cli.main(["train", "--navsim-tree", "2.0", "--print-config", "data=navsim"])
                assert rc == 0 and "navsim" in buf.getvalue()
                assert observed_env_tree[-1] == ("2.0", "2.0")

                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    rc2 = cli.main(["train", "--navsim-tree", "1.1", "--check-only", "data=navsim"])
                assert rc2 == 0, buf2.getvalue()
                report = json.loads(buf2.getvalue())
                assert report["ok"] is True and report["contract"]["ok"] is True and report["navsim_preflight"]["ok"] is True
                assert ("1.1", "1.1") in observed_env_tree and observed_env_tree[-1] == (None, "1.1")

            bad_cfg = {**valid_cfg, "navsim_log_path": str(root / "missing_logs")}
            with patch.object(cli, "_compose_train_config", return_value=bad_cfg), \
                    patch("drivevla.navsim_devkit.ensure_navsim_on_path", return_value=None):
                buf3 = io.StringIO()
                with contextlib.redirect_stdout(buf3):
                    rc3 = cli.main(["train", "--check-only", "data=navsim"])
                assert rc3 == 1
                bad_report = json.loads(buf3.getvalue())
                assert bad_report["ok"] is False and bad_report["navsim_preflight"]["ok"] is False

            with patch.object(cli, "_dispatch_hydra", return_value=0) as disp:
                assert cli.main(["infer", "--navsim-tree", "2.0", "data=navsim"]) == 0
                disp.assert_called_once_with("drivevla.infer", "infer", ["data=navsim"], navsim_tree="2.0")
        finally:
            if orig_tree is None:
                os.environ.pop("NAVSIM_TREE", None)
            else:
                os.environ["NAVSIM_TREE"] = orig_tree

    # 3. NavsimEvaluator final_in_process default False vs opt-in True
    eval_pkg = types.ModuleType("drivevla.eval")
    eval_pkg.__path__ = [str(PACKAGE / "eval")]
    with patch.dict(sys.modules, {"drivevla.eval": eval_pkg}):
        _load_module_direct("drivevla.eval.registry", PACKAGE / "eval" / "registry.py")
        navsim_mod = _load_module_direct("drivevla.eval.navsim", PACKAGE / "eval" / "navsim.py")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ckpt = root / "last.safetensors"
        ckpt.write_bytes(b"ckpt")

        ev_default = navsim_mod.NavsimEvaluator({}, {"split": "navtest", "on_end": True}, root / "default")
        assert ev_default.final_in_process is False and ev_default.in_process is False
        missing_res = ev_default.finish(None)
        assert missing_res and missing_res[0][0] == "final" and "missing final evaluation checkpoint" in missing_res[0][1]["error"]
        submitted = []
        with patch.object(ev_default, "submit", side_effect=lambda c, t: submitted.append((c, t))):
            ev_default.finish(ckpt)
        assert submitted == [(ckpt, "final")]

        ev_inproc = navsim_mod.NavsimEvaluator(
            {}, {"split": "navtest", "on_end": True, "final_in_process": True}, root / "inproc"
        )
        assert ev_inproc.final_in_process is True and ev_inproc.in_process is True
        submitted_inproc = []
        with patch.object(ev_inproc, "submit", side_effect=lambda c, t: submitted_inproc.append((c, t))):
            res_inproc = ev_inproc.finish(ckpt)
        assert submitted_inproc == [] and res_inproc == []
        assert ev_inproc.on_end is True

    # 4. CI run_checks registration, README links, score_navsim --preflight-only, train.yaml schema
    run_checks = _import_leaf("drivevla.tests.run_checks", "tests/run_checks.py")
    assert "navsim_vendored" in run_checks.CHECKS
    assert (PACKAGE / "tests" / "check_navsim_vendored.py").is_file()
    readme_text = (PACKAGE.parent / "README.md").read_text(encoding="utf-8")
    assert "drivevla/README.md" in readme_text and "drivevla/docs/ROADMAP.md" in readme_text
    assert "unidrivevla/README.md" not in readme_text and "unidrivevla/docs/ROADMAP.md" not in readme_text
    assert (PACKAGE / "README.md").is_file() and (PACKAGE / "docs" / "ROADMAP.md").is_file()
    score_src = (PACKAGE / "tools" / "score_navsim.py").read_text(encoding="utf-8")
    assert "--preflight-only" in score_src
    train_yaml_text = (PACKAGE / "config" / "train.yaml").read_text(encoding="utf-8")
    assert "final_in_process: false" in train_yaml_text

    # 5. CLI eval comma benchmarks, --allow-agent-override, JSON stdout, exit code 1 on errors, and serve --protocol anywhere
    captured_eval = {}

    def _fake_run_eval(**kwargs):
        captured_eval.clear()
        captured_eval.update(kwargs)
        return {"errors": [], "benchmarks": kwargs["benchmarks"]}

    def _fake_run_eval_err(**kwargs):
        return {"errors": [{"benchmark": "navsim", "error": "failed"}]}

    fake_runner_mod = types.ModuleType("drivevla.eval.runner")
    fake_runner_mod.run_evaluation = _fake_run_eval
    with patch.dict(sys.modules, {"drivevla.eval.runner": fake_runner_mod}), \
            patch("drivevla.navsim_devkit.ensure_navsim_on_path", return_value=None):
        buf_ok = io.StringIO()
        with contextlib.redirect_stdout(buf_ok):
            rc_ok = cli.main([
                "eval", "-c", "s0.safetensors", "-b", "navsim,nuscenes", "-o", "out_eval",
                "--allow-agent-override", "foo", "--allow-agent-override", "bar",
            ])
        assert rc_ok == 0
        assert captured_eval["benchmarks"] == ["navsim", "nuscenes"]
        assert captured_eval["allow_agent_overrides"] == ["foo", "bar"]
        assert json.loads(buf_ok.getvalue())["benchmarks"] == ["navsim", "nuscenes"]

        fake_runner_mod.run_evaluation = _fake_run_eval_err
        buf_err = io.StringIO()
        with contextlib.redirect_stdout(buf_err):
            rc_err = cli.main(["eval", "-c", "s0.safetensors", "-b", "navsim", "-o", "out_eval"])
        assert rc_err == 1
        assert json.loads(buf_err.getvalue())["errors"][0]["error"] == "failed"

    serve_calls = []
    fake_lead = types.ModuleType("drivevla.closedloop.lead_server")
    fake_lead.main = lambda argv: (serve_calls.append(("lead", list(argv))), 0)[1]
    fake_alpa = types.ModuleType("drivevla.closedloop.alpasim")
    fake_alpa.main = lambda argv: (serve_calls.append(("alpasim", list(argv))), 0)[1]
    with patch.dict(sys.modules, {"drivevla.closedloop.lead_server": fake_lead, "drivevla.closedloop.alpasim": fake_alpa}):
        assert cli.main(["serve", "--port", "9000", "--protocol", "lead", "--host", "0.0.0.0"]) == 0
        assert cli.main(["serve", "--port", "9001", "--protocol=alpasim"]) == 0
    assert serve_calls == [
        ("lead", ["--port", "9000", "--host", "0.0.0.0"]),
        ("alpasim", ["--port", "9001"]),
    ]

    # 6. contract.py uses train_split on train and val_split on infer
    contract = _import_leaf("drivevla.contract", "contract.py")
    cm = _import_leaf("drivevla.data.cache_manifest", "data/cache_manifest.py")
    lmdb_store = _import_leaf("drivevla.data.lmdb_store", "data/lmdb_store.py")
    with tempfile.TemporaryDirectory() as tmp, \
            patch.dict(sys.modules, {"drivevla.data.cache_manifest": cm, "drivevla.data.lmdb_store": lmdb_store}):
        croot = Path(tmp)
        for sp in ("custom_train", "custom_val"):
            (croot / sp / "shards").mkdir(parents=True)
            (croot / sp / "index.json").write_text("[]", encoding="utf-8")
        # Write manifest ONLY in custom_val -> train mode must fail on custom_train, infer mode must pass!
        cm.write_cache_manifest(croot / "custom_val", cm.build_cache_signature(source="navsim", split="custom_val"))
        cfg_splits = {
            "data_loader": "navsim",
            "navsim": {"cache_root": str(croot), "train_split": "custom_train", "val_split": "custom_val"},
            "agent": {"profile": good_navsim_profile},
        }
        contract.validate_runtime_contract(cfg_splits, mode="infer", require_cache_manifest=True)
        try:
            contract.validate_runtime_contract(cfg_splits, mode="train", require_cache_manifest=True)
            raise AssertionError("expected ContractError because custom_train lacks cache_manifest.json")
        except contract.ContractError as exc:
            assert "custom_train" in str(exc)

    # 7. eval/runner.py compat kwargs, vlm_path before contract check, fresh_eval_dir in _run_ensemble,
    #    eval/registry.py average_row accepts tuple expected_scenes, check_gpu_closure package path
    import inspect
    runner_mod = _import_leaf("drivevla.eval.runner", "eval/runner.py")
    sig = inspect.signature(runner_mod.run_evaluation)
    for kw in ("training_config", "navsim_tree", "allow_agent_overrides"):
        assert kw in sig.parameters, f"run_evaluation missing compat kwarg {kw}"
    runner_src = (PACKAGE / "eval" / "runner.py").read_text(encoding="utf-8")
    assert 'fresh_eval_dir(evaluator.root, "ensemble")' in runner_src
    assert runner_src.index("cfg.agent.vlm_path = str(resolved_vlm)") < runner_src.index("validate_runtime_contract(")

    reg_mod = _load_module_direct("drivevla.eval.registry", PACKAGE / "eval" / "registry.py")
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "pdm.csv"
        csv_path.write_text("token,valid,score\ns0,True,0.8\ns1,True,0.9\naverage,True,0.85\n", encoding="utf-8")
        row = reg_mod.average_row(csv_path, ("average",), ("s0", "s1"))
        assert abs(row["score"] - 0.85) < 1e-9

    gpu_closure_src = (PACKAGE / "tests" / "check_gpu_closure.py").read_text(encoding="utf-8")
    assert 'root / "code/drivevla"' in gpu_closure_src and 'root / "code/unidrivevla"' not in gpu_closure_src


def check_checkpoint_and_train_args_parity():
    import types
    from unittest.mock import patch
    import torch

    # 1. cache_manifest preserves dataset signature["schema"] across fingerprint/write/read/diff
    cm = _import_leaf("drivevla.data.cache_manifest", "data/cache_manifest.py")
    s1 = cm.build_cache_signature(source="lead", split="train", schema="drivevla.lmdb")
    s2 = cm.build_cache_signature(source="lead", split="train", schema="legacy.v0")
    assert s1["schema"] == "drivevla.lmdb"
    assert s1["fingerprint"] != s2["fingerprint"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        cm.write_cache_manifest(root, s1, overwrite=True)
        loaded = cm.read_cache_manifest(root)
        assert loaded is not None
        assert loaded["schema"] == cm.MANIFEST_SCHEMA
        assert loaded["signature"]["schema"] == "drivevla.lmdb"
        assert loaded["fingerprint"] == s1["fingerprint"]
        diffs = cm.diff_cache_signatures(s2, loaded)
        assert any("'schema'" in d for d in diffs), diffs
        # Top-level flat envelope schema == MANIFEST_SCHEMA is still stripped
        assert "schema" not in cm._extract_signature({"schema": cm.MANIFEST_SCHEMA, "source": "navsim", "horizon": 8})

    # 2. checkpoint.py legacy .ckpt weights_only=False fallback + ResumeCheckpointer.save() unconditional barrier
    ckpt_mod = _import_leaf("drivevla.distributed.checkpoint", "distributed/checkpoint.py")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        legacy = root / "legacy.ckpt"
        torch.save({"state_dict": {"w": torch.tensor([1.0, 2.0])}, "meta": {"epoch": 3}}, legacy)
        orig_load = torch.load
        calls = []

        def _strict_first_load(path, *args, **kwargs):
            calls.append(kwargs.get("weights_only"))
            if kwargs.get("weights_only") is True:
                raise pickle.UnpicklingError("simulated PyTorch 2.6 weights_only rejection")
            return orig_load(path, *args, **kwargs)

        with patch.object(torch, "load", side_effect=_strict_first_load):
            state, meta = ckpt_mod.load_model_checkpoint(legacy)
            assert torch.equal(state["w"], torch.tensor([1.0, 2.0]))
            assert meta["meta"] == {"epoch": 3}
            assert calls == [True, False]
            calls.clear()
            meta_only = ckpt_mod.read_checkpoint_metadata(legacy)
            assert meta_only["meta"] == {"epoch": 3}
            assert False in calls

        # ResumeCheckpointer.save() must barrier even when rank_state is None
        events = []

        class _FakeCtx:
            is_main = True
            rank = 0
            world_size = 1

            def barrier(self):
                events.append("barrier")

            def gloo_group(self):
                return None

        cp = ckpt_mod.ResumeCheckpointer(root / "dcp", _FakeCtx(), async_save=False)
        model = torch.nn.Linear(2, 2)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        import torch.distributed.checkpoint as real_dcp
        with patch.object(real_dcp, "save", side_effect=lambda *a, **kw: events.append("dcp.save")), \
                patch.object(ckpt_mod, "training_state", return_value={"model": {}, "optim": {}}):
            cp.save(step=5, model=model, optimizer=opt, extra={"step": 5}, rank_state=None)
        assert "barrier" in events and events.index("barrier") < events.index("dcp.save"), events

    # 3. TrainArgs find_unused_parameters property, conflict detection in from_cfg, save_every_n_steps < 0 validation
    args_path = PACKAGE / "train" / "args.py"

    def _select_path(obj, dotted):
        cur = obj
        for part in dotted.split("."):
            if not isinstance(cur, dict) or part not in cur:
                return None
            cur = cur[part]
        return cur

    dummy_oc = types.ModuleType("omegaconf")
    dummy_oc.DictConfig = dict
    dummy_oc.OmegaConf = SimpleNamespace(
        select=_select_path,
        to_container=lambda x, resolve=True: dict(x),
    )
    old_oc = sys.modules.get("omegaconf")
    sys.modules["omegaconf"] = dummy_oc
    try:
        args_mod = _load_module_direct("_leaf_train_args", args_path)
    finally:
        if old_oc is None:
            sys.modules.pop("omegaconf", None)
        else:
            sys.modules["omegaconf"] = old_oc

    ta = args_mod.TrainArgs(find_unused_parameters=True)
    assert ta.find_unused_parameters is True and ta.ddp_find_unused_parameters is True
    ta.find_unused_parameters = False
    assert ta.find_unused_parameters is False and ta.ddp_find_unused_parameters is False

    ta_cfg = args_mod.TrainArgs.from_cfg({"train": {"find_unused_parameters": True}})
    assert ta_cfg.find_unused_parameters is True
    try:
        args_mod.TrainArgs.from_cfg({"train": {"find_unused_parameters": True, "ddp_find_unused_parameters": False}})
        raise AssertionError("expected ValueError on conflicting find_unused_parameters in from_cfg")
    except ValueError as exc:
        assert "Conflicting" in str(exc)

    bad_ta = args_mod.TrainArgs(save_every_n_steps=-1)
    try:
        bad_ta.validate(world_size=1)
        raise AssertionError("expected ValueError for save_every_n_steps < 0")
    except ValueError as exc:
        assert "save_every_n_steps" in str(exc)


# --------------------------------------------------------------------------- Suite Runner

from types import SimpleNamespace

CORE_CHECKS = (
    ("anti_leakage_core", check_anti_leakage_core),
    ("camera_rectification", check_camera_rectification),
    ("lmdb_store_core", check_lmdb_store_core),
    ("action_norm", check_action_norm),
    ("deal_and_weighted_sampler", check_deal_and_weighted_sampler),
    ("muon_optimizer", check_muon_optimizer),
    ("adapter_template", check_adapter_template),
    ("eval_runner_helpers", check_eval_runner_helpers),
    ("alpasim_helpers", check_alpasim_helpers),
    ("vis_report_core", check_vis_report_core),
    ("verify_4stage", check_verify_4stage),
    ("cli_and_trainer_hooks", check_cli_and_trainer_hooks),
    ("package_rename_and_legacy_compat", check_package_rename_and_legacy_compat),
    ("closedloop_and_odyssey_evaluators", check_closedloop_and_odyssey_evaluators),
    ("unified_vqa_and_safetensors_meta", check_unified_vqa_and_safetensors_meta),
    ("navsim_preflight", check_navsim_preflight),
    ("cli_preflight_and_navsim_options", check_cli_preflight_and_navsim_options),
    ("checkpoint_and_train_args_parity", check_checkpoint_and_train_args_parity),
)

YAML_PYARROW_CHECKS = (
    ("anti_leakage_yaml_parquet", check_anti_leakage_yaml_parquet),
    ("lmdb_parquet_index", check_lmdb_parquet_index),
    ("lmdb_store_real", check_lmdb_store_core),
    ("action_norm", check_action_norm),
    ("action_norm_lmdb", check_action_norm_lmdb),
    ("config_replay", check_config_replay),
    ("legacy_config_replay_migration", check_legacy_config_replay_migration),
    ("eval_runner_helpers", check_eval_runner_helpers),
    ("alpasim_helpers", check_alpasim_helpers),
    ("vis_report_core", check_vis_report_core),
    ("vis_report_from_shards", check_vis_report_from_shards),
    ("cli_and_trainer_hooks", check_cli_and_trainer_hooks),
    ("package_rename_and_legacy_compat", check_package_rename_and_legacy_compat),
    ("closedloop_and_odyssey_evaluators", check_closedloop_and_odyssey_evaluators),
    ("unified_vqa_and_safetensors_meta", check_unified_vqa_and_safetensors_meta),
    ("navsim_preflight", check_navsim_preflight),
    ("cli_preflight_and_navsim_options", check_cli_preflight_and_navsim_options),
)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "core", "yaml_pyarrow"), default="all")
    args = parser.parse_args(argv)
    if args.suite == "core":
        selected = CORE_CHECKS
    elif args.suite == "yaml_pyarrow":
        selected = YAML_PYARROW_CHECKS
    else:
        seen = set()
        selected = []
        for name, fn in (*CORE_CHECKS, *YAML_PYARROW_CHECKS):
            if name not in seen:
                seen.add(name)
                selected.append((name, fn))
    for name, fn in selected:
        fn()
        print(f"PASS {name}")
    print(f"ALL {len(selected)} CHECKS PASSED (suite={args.suite})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
