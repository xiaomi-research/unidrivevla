"""Unified Sharded LMDB hot sample store (``drivevla.lmdb``, ``schema_version: 1``).

Shared cross-repo physical storage contract:

    <cache_root>/<split>/
      cache_manifest.json   # atomic JSON manifest (unsealed before write, sealed on finalize)
      index.json            # {"schema": "drivevla.lmdb", "schema_version": 1, "samples": [...]}
      index.parquet         # written automatically when pyarrow is available
      shards/
        shard_00000.lmdb/
          data.mdb          # keys: {token}/features, {token}/targets, {token}/eval, {token}/img/{view}

Key guarantees:
- Decoupled image storage: writer never mutates ``features["camera_paths"]`` or
  ``features["cameras"]``; ``read_sample()`` always returns a 4-tuple
  ``(features, targets, eval_data, images)`` where ``images`` is ``{view: decoded}``.
- Typed decoding: ``decode_image_bytes(raw, decoder=..., output="pil"|"numpy"|"bytes")``
  guarantees consistent return types across PIL, OpenCV, and TurboJPEG backends.
- Clip-contiguous sharding: ``keep_clips_contiguous=True`` avoids splitting a clip
  across shard boundaries (up to a 1.5x safety cap).
- Fork-safe LRU LMDB handles, page-aligned Linux ``madvise(MADV_WILLNEED)``, and
  node-local SSD mirroring via ``drivevla.data.local_mirror``.
"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import ctypes
import gzip
import io
import json
import logging
import os
from pathlib import Path
import pickle
import shutil
import sys
import threading
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from drivevla.data.cache_manifest import (
    MANIFEST_FILENAME,
    build_cache_signature,
    check_cache_manifest,
    seal_cache_manifest,
    unseal_cache_manifest,
)
from drivevla.data.local_mirror import mirror_to_local

logger = logging.getLogger("drivevla.lmdb_store")

LMDB_SCHEMA = "drivevla.lmdb"
LMDB_SCHEMA_VERSION = 1
ACCEPTED_LMDB_SCHEMAS = frozenset({LMDB_SCHEMA, "unidrivevla.lmdb.v2"})

SHARDS_DIRNAME = "shards"
INDEX_JSON_NAME = "index.json"
INDEX_PARQUET_NAME = "index.parquet"
EMBEDDED_VIEWS_KEY = "_drivevla_embedded_views"
LEGACY_EMBEDDED_VIEWS_KEYS = ("_lmdb_image_views", "_embedded_views")

DEFAULT_SHARD_SIZE = 4096
DEFAULT_MAX_OPEN_ENVS = 128
MADV_WILLNEED = 3

_LIBC = None
_PAGE_SIZE = 4096
if sys.platform.startswith("linux"):
    try:
        if hasattr(os, "sysconf"):
            _PAGE_SIZE = int(os.sysconf("SC_PAGE_SIZE"))
        _LIBC = ctypes.CDLL("libc.so.6", use_errno=True)
        _LIBC.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        _LIBC.madvise.restype = ctypes.c_int
    except OSError:
        _LIBC = None


def _require_lmdb():
    try:
        import lmdb
        return lmdb
    except ImportError as exc:
        raise ImportError("LMDB hot store requires `lmdb` (`pip install lmdb`).") from exc


def advise_will_need(buf: Any) -> bool:
    """Issue page-aligned Linux ``madvise(MADV_WILLNEED)`` on an LMDB mmap buffer."""
    if _LIBC is None or buf is None:
        return False
    try:
        arr = np.frombuffer(buf, dtype=np.uint8)
        if arr.size == 0:
            return False
        addr = int(arr.ctypes.data)
        start = addr - (addr % _PAGE_SIZE)
        length = (addr + int(arr.size)) - start
        return _LIBC.madvise(ctypes.c_void_p(start), ctypes.c_size_t(length), ctypes.c_int(MADV_WILLNEED)) == 0
    except (TypeError, ValueError, BufferError):
        return False


def is_lmdb_split(split_root: Union[str, Path]) -> bool:
    root = Path(split_root)
    return (root / INDEX_JSON_NAME).is_file() and (root / SHARDS_DIRNAME).is_dir()


def resolve_local_cache_dir(mirror_root: Optional[Union[str, Path]] = None) -> Optional[Path]:
    raw = (
        mirror_root
        if mirror_root is not None
        else (
            os.environ.get("DRIVEVLA_LOCAL_CACHE_DIR")
            or os.environ.get("UNIDRIVE_LOCAL_CACHE_DIR")
            or os.environ.get("RECOGDRIVE_LOCAL_CACHE_DIR")
        )
    )
    if not raw:
        return None
    text = str(raw).strip()
    return Path(text).expanduser().resolve() if text else None


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _write_index_parquet(path: Path, records: Sequence[Mapping[str, Any]]) -> Optional[Path]:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        return None
    cols = {
        "token": [str(r["token"]) for r in records],
        "shard": [str(r["shard"]) for r in records],
        "clip_id": [str(r.get("clip_id") or "") for r in records],
        "frame_idx": [int(r.get("frame_idx") or 0) for r in records],
        "timestamp_us": [int(r.get("timestamp_us") or 0) for r in records],
        "visual_token_cost": [float(r.get("visual_token_cost") or 0.0) for r in records],
        "scenario_tags": [",".join(str(t) for t in (r.get("scenario_tags") or ())) for r in records],
        "has_eval": [bool(r.get("has_eval", False)) for r in records],
    }
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        pq.write_table(pa.table(cols), tmp)
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return path


_TURBOJPEG_SINGLETON = None
_TURBOJPEG_PID: Optional[int] = None


def _get_turbojpeg():
    """Return a fork-safe process-local TurboJPEG decoder instance."""
    global _TURBOJPEG_SINGLETON, _TURBOJPEG_PID
    pid = os.getpid()
    if _TURBOJPEG_SINGLETON is None or _TURBOJPEG_PID != pid:
        from turbojpeg import TurboJPEG

        _TURBOJPEG_SINGLETON = TurboJPEG()
        _TURBOJPEG_PID = pid
    return _TURBOJPEG_SINGLETON


def decode_image_bytes(raw: bytes, *, decoder: str = "pil", output: str = "pil") -> Any:
    """Decode raw JPEG/PNG bytes with explicit backend and guaranteed output type.

    ``output`` controls the exact return type:
    - ``"bytes"``: raw ``bytes`` without decoding
    - ``"pil"``: RGB ``PIL.Image.Image``
    - ``"numpy"``: contiguous ``(H, W, 3)`` ``uint8`` RGB ``np.ndarray``
    """
    out_mode = str(output).lower()
    if out_mode not in ("pil", "numpy", "bytes"):
        raise ValueError(f"Unsupported image_output {output!r}; expected 'pil', 'numpy', or 'bytes'")
    if out_mode == "bytes":
        return bytes(raw)

    mode = str(decoder).lower()
    if mode == "pil":
        from PIL import Image

        img = Image.open(io.BytesIO(raw)).convert("RGB")
        if out_mode == "pil":
            return img
        return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))

    if mode == "cv2":
        import cv2

        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("cv2.imdecode failed on embedded image bytes")
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if out_mode == "numpy":
            return rgb
        from PIL import Image

        return Image.fromarray(rgb, mode="RGB")

    if mode == "turbojpeg":
        try:
            from turbojpeg import TJPF_RGB

            rgb = np.ascontiguousarray(_get_turbojpeg().decode(raw, pixel_format=TJPF_RGB))
            if out_mode == "numpy":
                return rgb
            from PIL import Image

            return Image.fromarray(rgb, mode="RGB")
        except ImportError:
            return decode_image_bytes(raw, decoder="pil", output=out_mode)

    raise ValueError(f"Unsupported image_decoder {decoder!r}; expected 'pil', 'cv2', or 'turbojpeg'")


def decode_jpeg_bytes(raw: bytes, *, decoder: str = "pil", output: str = "pil") -> Any:
    """Alias for ``decode_image_bytes`` preserving backward compatibility."""
    return decode_image_bytes(raw, decoder=decoder, output=output)


def _image_to_encoded_bytes(value: Any, *, jpeg_quality: int = 95) -> bytes:
    """Encode a PIL Image, uint8 RGB array, or existing file path into raw bytes."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, (str, Path)):
        path = Path(value)
        if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
            return path.read_bytes()
        from PIL import Image

        with Image.open(path) as img:
            buf = io.BytesIO()
            img.convert("RGB").save(buf, format="JPEG", quality=jpeg_quality)
            return buf.getvalue()
    if isinstance(value, np.ndarray):
        from PIL import Image

        arr = np.asarray(value, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) uint8 RGB image array, got {arr.shape}")
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=jpeg_quality)
        return buf.getvalue()
    if hasattr(value, "save") and hasattr(value, "convert"):
        buf = io.BytesIO()
        value.convert("RGB").save(buf, format="JPEG", quality=jpeg_quality)
        return buf.getvalue()
    raise TypeError(f"Unsupported image input type for LMDB embedding: {type(value).__name__}")


class LMDBShardWriter:
    """Writes ``(features, targets, eval, image_bytes)`` into bounded, clip-contiguous LMDB shards."""

    def __init__(
        self,
        split_root: Union[str, Path],
        *,
        source: str = "dataset",
        split: str = "train",
        shard_size: int = DEFAULT_SHARD_SIZE,
        keep_clips_contiguous: bool = True,
        initial_map_size: Optional[int] = None,
        commit_interval: int = 256,
        cache_signature: Optional[Mapping[str, Any]] = None,
        overwrite: bool = False,
    ) -> None:
        self._lmdb = _require_lmdb()
        self.split_root = Path(split_root)
        self.shards_root = self.split_root / SHARDS_DIRNAME
        self.source = str(source)
        self.split = str(split)
        self.shard_size = max(1, int(shard_size))
        self.keep_clips_contiguous = bool(keep_clips_contiguous)
        self.max_shard_size = max(self.shard_size, int(self.shard_size * 1.5))
        self.commit_interval = max(1, int(commit_interval))
        self.cache_signature = dict(cache_signature) if cache_signature is not None else None
        if initial_map_size is None:
            initial_map_size = 512 * 1024 * 1024 if os.name == "nt" else 8 * 1024 * 1024 * 1024
        self._initial_map_size = int(initial_map_size)

        existing = (
            (self.split_root / INDEX_JSON_NAME).exists()
            or (self.shards_root.is_dir() and any(self.shards_root.iterdir()))
        )
        if existing and not overwrite:
            raise FileExistsError(
                f"LMDB split already exists at {self.split_root}; pass overwrite=True to replace it"
            )

        self.split_root.mkdir(parents=True, exist_ok=True)
        # Unseal first so interrupted builds can never be mistaken for complete caches.
        unseal_cache_manifest(self.split_root)
        (self.split_root / INDEX_JSON_NAME).unlink(missing_ok=True)
        (self.split_root / INDEX_PARQUET_NAME).unlink(missing_ok=True)
        if self.shards_root.exists():
            shutil.rmtree(self.shards_root)
        self.shards_root.mkdir(parents=True, exist_ok=True)

        self._shard_idx = -1
        self._shard_name = ""
        self._shard_count = 0
        self._current_clip_id: Optional[str] = None
        self._env = None
        self._pending: List[Tuple[bytes, bytes]] = []
        self._records: List[Dict[str, Any]] = []
        self._seen_tokens: set[str] = set()
        self._finalized = False

    def _open_next_shard(self) -> None:
        self._close_current_shard()
        self._shard_idx += 1
        self._shard_name = f"shard_{self._shard_idx:05d}.lmdb"
        self._shard_count = 0
        shard_dir = self.shards_root / self._shard_name
        if shard_dir.exists():
            shutil.rmtree(shard_dir)
        shard_dir.mkdir(parents=True, exist_ok=True)
        self._env = self._lmdb.open(
            str(shard_dir),
            map_size=self._initial_map_size,
            subdir=True,
            max_dbs=1,
            lock=True,
            map_async=False,
            writemap=False,
        )

    def _close_current_shard(self) -> None:
        if self._pending and self._env is not None:
            self._put_pairs(self._pending)
            self._pending.clear()
        if self._env is not None:
            self._env.sync()
            self._env.close()
            self._env = None

    def _put_pairs(self, pairs: Sequence[Tuple[bytes, bytes]]) -> None:
        assert self._env is not None
        while True:
            try:
                with self._env.begin(write=True) as txn:
                    for key, value in pairs:
                        txn.put(key, value)
                return
            except self._lmdb.MapFullError:
                info = self._env.info()
                new_size = max(int(info["map_size"]) * 2, int(info["map_size"]) + 512 * 1024 * 1024)
                self._env.set_mapsize(new_size)

    def _should_rollover(self, clip_id: str) -> bool:
        if self._env is None:
            return True
        if self._shard_count < self.shard_size:
            return False
        if not self.keep_clips_contiguous or not clip_id:
            return True
        if self._current_clip_id is not None and clip_id != self._current_clip_id:
            return True
        return self._shard_count >= self.max_shard_size

    def write_sample(
        self,
        token: str,
        features: Mapping[str, Any],
        targets: Mapping[str, Any],
        *,
        eval_data: Optional[Mapping[str, Any]] = None,
        image_bytes: Optional[Mapping[str, bytes]] = None,
        clip_id: str = "",
        frame_idx: int = 0,
        timestamp_us: int = 0,
        visual_token_cost: float = 0.0,
        scenario_tags: Sequence[str] = (),
    ) -> None:
        if self._finalized:
            raise RuntimeError("Cannot write to an already finalized LMDBShardWriter")
        tok = str(token)
        if not tok:
            raise ValueError("Sample token must be a non-empty string")
        if tok in self._seen_tokens:
            raise ValueError(f"Duplicate sample token in LMDB split {self.split!r}: {tok!r}")
        self._seen_tokens.add(tok)

        clip_str = str(clip_id or "")
        if self._should_rollover(clip_str):
            self._open_next_shard()
        self._current_clip_id = clip_str or None

        # Never mutate caller's dict or strip business keys like `camera_paths` / `cameras`.
        feat_dict = dict(features)
        pairs: List[Tuple[bytes, bytes]] = []
        if image_bytes:
            view_names = [str(v) for v in image_bytes.keys()]
            feat_dict[EMBEDDED_VIEWS_KEY] = view_names
            for view, raw in image_bytes.items():
                pairs.append((f"{tok}/img/{view}".encode("utf-8"), bytes(raw)))

        pairs.append((f"{tok}/features".encode("utf-8"), pickle.dumps(feat_dict, protocol=pickle.HIGHEST_PROTOCOL)))
        pairs.append((f"{tok}/targets".encode("utf-8"), pickle.dumps(dict(targets), protocol=pickle.HIGHEST_PROTOCOL)))
        has_eval = eval_data is not None
        if has_eval:
            pairs.append((f"{tok}/eval".encode("utf-8"), pickle.dumps(dict(eval_data), protocol=pickle.HIGHEST_PROTOCOL)))

        self._pending.extend(pairs)
        self._shard_count += 1
        self._records.append({
            "token": tok,
            "shard": self._shard_name,
            "clip_id": clip_str,
            "frame_idx": int(frame_idx),
            "timestamp_us": int(timestamp_us),
            "visual_token_cost": float(visual_token_cost),
            "scenario_tags": [str(t) for t in scenario_tags],
            "has_eval": bool(has_eval),
        })
        if self._shard_count % self.commit_interval == 0:
            self._put_pairs(self._pending)
            self._pending.clear()

    def finalize(self) -> Path:
        if self._finalized:
            return self.split_root / INDEX_JSON_NAME
        self._close_current_shard()
        num_shards = self._shard_idx + 1 if self._shard_idx >= 0 else 0
        index_payload = {
            "schema": LMDB_SCHEMA,
            "schema_version": LMDB_SCHEMA_VERSION,
            "source": self.source,
            "split": self.split,
            "num_samples": len(self._records),
            "num_shards": num_shards,
            "samples": self._records,
        }
        index_path = self.split_root / INDEX_JSON_NAME
        _atomic_write_json(index_path, index_payload)
        _write_index_parquet(self.split_root / INDEX_PARQUET_NAME, self._records)

        sig = (
            dict(self.cache_signature)
            if self.cache_signature is not None
            else build_cache_signature(source=self.source, split=self.split, schema=LMDB_SCHEMA)
        )
        sig.setdefault("source", self.source)
        sig.setdefault("split", self.split)
        sig.setdefault("schema", LMDB_SCHEMA)
        seal_cache_manifest(
            self.split_root,
            sig,
            metadata={
                "storage_format": LMDB_SCHEMA,
                "storage_schema_version": LMDB_SCHEMA_VERSION,
                "num_samples": len(self._records),
                "num_shards": num_shards,
            },
        )
        self._finalized = True
        return index_path

    def __enter__(self) -> "LMDBShardWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.finalize()
        else:
            # Never emit index.json or seal cache_manifest.json on failure.
            if self._env is not None:
                try:
                    self._env.close()
                except Exception:
                    pass
                self._env = None


class LMDBShardReader:
    """Fork-safe, LRU-bounded sharded LMDB reader with typed image decoding and NVMe staging."""

    def __init__(
        self,
        split_root: Union[str, Path],
        *,
        max_open_envs: int = DEFAULT_MAX_OPEN_ENVS,
        local_mirror_root: Optional[Union[str, Path]] = None,
        mirror_root: Optional[Union[str, Path]] = None,
        views: Optional[Sequence[str]] = None,
        image_decoder: str = "pil",
        image_output: str = "pil",
    ) -> None:
        if local_mirror_root is not None and mirror_root is not None and Path(local_mirror_root) != Path(mirror_root):
            raise ValueError("Pass only one of local_mirror_root or mirror_root")
        effective_mirror = local_mirror_root if local_mirror_root is not None else mirror_root
        self._lmdb = _require_lmdb()
        self.split_root = Path(split_root).expanduser().resolve()
        self.shards_root = self.split_root / SHARDS_DIRNAME
        index_path = self.split_root / INDEX_JSON_NAME
        if not index_path.is_file():
            raise FileNotFoundError(f"LMDB split index not found: {index_path}")
        raw_index = json.loads(index_path.read_text(encoding="utf-8"))

        if isinstance(raw_index, list):
            # Read-only compatibility with legacy raw-list index.json
            samples = raw_index
            self.schema = LMDB_SCHEMA
            self.source = ""
            self.split = self.split_root.name
        elif isinstance(raw_index, dict):
            schema = str(raw_index.get("schema") or LMDB_SCHEMA)
            if schema not in ACCEPTED_LMDB_SCHEMAS:
                raise ValueError(f"Unsupported LMDB index schema {schema!r} in {index_path}")
            samples = raw_index.get("samples", [])
            self.schema = schema
            self.source = str(raw_index.get("source") or "")
            self.split = str(raw_index.get("split") or self.split_root.name)
        else:
            raise ValueError(f"Invalid LMDB index payload in {index_path}")

        self.records: List[Dict[str, Any]] = list(samples)
        self.tokens: List[str] = [str(r["token"]) for r in self.records]
        self._token_to_shard: Dict[str, str] = {str(r["token"]): str(r["shard"]) for r in self.records}
        self._token_to_idx: Dict[str, int] = {tok: i for i, tok in enumerate(self.tokens)}
        self._eval_tokens = {str(r["token"]) for r in self.records if r.get("has_eval")}

        self.max_open_envs = max(1, int(max_open_envs))
        self.local_mirror_root = resolve_local_cache_dir(effective_mirror)
        self.mirror_root = self.local_mirror_root
        self.views: Optional[Tuple[str, ...]] = tuple(str(v) for v in views) if views is not None else None
        self.image_decoder = str(image_decoder).lower()
        self.image_output = str(image_output).lower()

        self._envs: Optional[OrderedDict[str, Any]] = None
        self._envs_pid: Optional[int] = None
        self._lock: Optional[threading.RLock] = None

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_envs"] = None
        state["_envs_pid"] = None
        state["_lock"] = None
        return state

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__dict__.update(state)

    def has_eval(self, token: str) -> bool:
        return token in self._eval_tokens

    def __len__(self) -> int:
        return len(self.tokens)

    def sequences(self) -> List[List[int]]:
        """Group frames by non-empty ``clip_id`` ordered by ``(frame_idx, timestamp_us, token)``.

        Samples with empty ``clip_id == ""`` are kept as individual single-frame sequences
        so unrelated scenes are never stitched into a synthetic clip.
        """
        grouped: Dict[str, List[Tuple[int, int, str, int]]] = {}
        singles: List[List[int]] = []
        for idx, rec in enumerate(self.records):
            clip = str(rec.get("clip_id") or "").strip()
            if not clip:
                singles.append([idx])
            else:
                grouped.setdefault(clip, []).append(
                    (int(rec.get("frame_idx") or 0), int(rec.get("timestamp_us") or 0), str(rec["token"]), idx)
                )
        out: List[List[int]] = []
        for clip in sorted(grouped):
            rows = sorted(grouped[clip], key=lambda item: (item[0], item[1], item[2]))
            out.append([item[3] for item in rows])
        out.extend(singles)
        return out

    def visual_token_costs(self) -> List[float]:
        return [float(r.get("visual_token_cost") or 0.0) for r in self.records]

    def _ensure_lock(self) -> threading.RLock:
        if self._lock is None:
            self._lock = threading.RLock()
        return self._lock

    def _ensure_env_pool(self) -> OrderedDict[str, Any]:
        pid = os.getpid()
        if self._envs is None or self._envs_pid != pid:
            self._envs = OrderedDict()
            self._envs_pid = pid
        return self._envs

    def _open_shard(self, shard_name: str):
        with self._ensure_lock():
            pool = self._ensure_env_pool()
            if shard_name in pool:
                pool.move_to_end(shard_name)
                return pool[shard_name]
            shard_path = self.shards_root / shard_name
            if self.local_mirror_root is not None:
                shard_path = mirror_to_local(shard_path, self.local_mirror_root)
            env = self._lmdb.open(
                str(shard_path),
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                subdir=True,
                max_dbs=1,
                max_readers=512,
            )
            pool[shard_name] = env
            while len(pool) > self.max_open_envs:
                _, evicted = pool.popitem(last=False)
                evicted.close()
            return env

    def read_sample(
        self,
        token: str,
        *,
        decode_images: bool = True,
        views: Optional[Sequence[str]] = None,
        selected_views: Optional[Sequence[str]] = None,
        include_eval: bool = False,
        image_decoder: Optional[str] = None,
        image_output: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]], Dict[str, Any]]:
        """Read one sample, returning ``(features, targets, eval_data, images)``.

        Does not mutate business keys such as ``features["camera_paths"]`` or ``features["cameras"]``.
        When ``views`` (or ``selected_views``) is specified, lazily decodes only the requested camera views.
        """
        if views is not None and selected_views is not None and tuple(str(v) for v in views) != tuple(str(v) for v in selected_views):
            raise ValueError("Pass only one of views or selected_views")
        active_views = views if views is not None else (selected_views if selected_views is not None else self.views)
        shard = self._token_to_shard[token]
        decoder = self.image_decoder if image_decoder is None else str(image_decoder).lower()
        out_mode = self.image_output if image_output is None else str(image_output).lower()
        wanted_views = {str(v) for v in active_views} if active_views is not None else None
        raw_images: List[Tuple[str, bytes]] = []
        eval_raw = None

        with self._ensure_lock():
            env = self._open_shard(shard)
            with env.begin(write=False) as txn:
                feat_raw = txn.get(f"{token}/features".encode("utf-8"))
                tgt_raw = txn.get(f"{token}/targets".encode("utf-8"))
                if feat_raw is None or tgt_raw is None:
                    raise KeyError(f"Incomplete LMDB record for token {token!r} in {shard}")
                features = pickle.loads(feat_raw)
                targets = pickle.loads(tgt_raw)

                stored_views = features.pop(EMBEDDED_VIEWS_KEY, None)
                if stored_views is None:
                    for legacy_key in LEGACY_EMBEDDED_VIEWS_KEYS:
                        stored_views = features.pop(legacy_key, None)
                        if stored_views is not None:
                            break
                if stored_views is not None and decode_images:
                    for view in stored_views:
                        view_name = str(view)
                        if wanted_views is not None and view_name not in wanted_views:
                            continue
                        img_raw = txn.get(f"{token}/img/{view_name}".encode("utf-8"))
                        if img_raw is None:
                            raise KeyError(f"Missing embedded image {view_name!r} for token {token!r}")
                        raw_images.append((view_name, bytes(img_raw)))

                if include_eval:
                    raw = txn.get(f"{token}/eval".encode("utf-8"))
                    if raw is not None:
                        eval_raw = bytes(raw)

        images: Dict[str, Any] = {
            view: decode_image_bytes(raw_b, decoder=decoder, output=out_mode)
            for view, raw_b in raw_images
        }
        eval_data = pickle.loads(eval_raw) if eval_raw is not None else None
        return features, targets, eval_data, images

    def __getitem__(self, index: int) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
        token = self.tokens[index]
        features, targets, _, _ = self.read_sample(token, decode_images=False)
        return features, targets, token

    def read_eval(self, token: str) -> Dict[str, Any]:
        if token not in self._eval_tokens:
            return {}
        shard = self._token_to_shard[token]
        with self._ensure_lock():
            env = self._open_shard(shard)
            with env.begin(write=False) as txn:
                raw = txn.get(f"{token}/eval".encode("utf-8"))
                return pickle.loads(raw) if raw is not None else {}

    def prefetch(
        self,
        tokens: Sequence[str],
        *,
        views: Optional[Sequence[str]] = None,
        max_workers: int = 4,
    ) -> None:
        """Issue non-blocking page-aligned ``madvise(MADV_WILLNEED)`` readahead."""
        if _LIBC is None or not tokens:
            return
        active_views = views if views is not None else self.views
        suffixes = ["features", "targets"] + ([f"img/{v}" for v in active_views] if active_views else [])

        def _advise_one(tok: str) -> None:
            shard = self._token_to_shard.get(tok)
            if shard is None:
                return
            with self._ensure_lock():
                env = self._open_shard(shard)
                with env.begin(write=False, buffers=True) as txn:
                    for suffix in suffixes:
                        buf = txn.get(f"{tok}/{suffix}".encode("utf-8"))
                        if buf is not None:
                            advise_will_need(buf)

        if max_workers <= 1 or len(tokens) <= 4:
            for tok in tokens:
                _advise_one(tok)
            return
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            list(pool.map(_advise_one, tokens))

    def close(self) -> None:
        with self._ensure_lock():
            if self._envs is not None:
                for env in self._envs.values():
                    env.close()
                self._envs.clear()

    def __enter__(self) -> "LMDBShardReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class LMDBCanonicalDataset:
    """DriveVLA canonical dataset backed by ``LMDBShardReader``.

    Injects embedded RGB numpy arrays into ``features["cameras"][i]["image"]`` while
    preserving camera intrinsics, extrinsics, and sizes untouched; supports both
    embedded-image and external-path LMDB splits transparently.
    """

    def __init__(
        self,
        split_root: Union[str, Path],
        *,
        source: Optional[str] = None,
        split: Optional[str] = None,
        views: Optional[Sequence[str]] = None,
        image_decoder: str = "pil",
        local_mirror_root: Optional[Union[str, Path]] = None,
        mirror_root: Optional[Union[str, Path]] = None,
        max_open_envs: int = DEFAULT_MAX_OPEN_ENVS,
    ) -> None:
        self.split_root = Path(split_root).expanduser().resolve()
        self.reader = LMDBShardReader(
            self.split_root,
            max_open_envs=max_open_envs,
            local_mirror_root=local_mirror_root,
            mirror_root=mirror_root,
            views=views,
            image_decoder=image_decoder,
            image_output="numpy",
        )
        self.source = source or self.reader.source
        self.split = split or self.reader.split
        self.views = tuple(str(v) for v in views) if views is not None else None
        self.tokens = self.reader.tokens

    def __len__(self) -> int:
        return len(self.reader)

    def check_signature(self, expected_signature: Mapping[str, Any], *, require_manifest: bool = False):
        return check_cache_manifest(
            self.split_root,
            expected_signature,
            require_manifest=require_manifest,
        )

    def validate_sampling(self, expected_interval_us: int, expected_horizon: int) -> None:
        """Verify horizon and sampling interval against manifest metadata when recorded."""
        from drivevla.data.cache_manifest import read_cache_manifest

        manifest = read_cache_manifest(self.split_root)
        if manifest is None:
            return
        sig = manifest.get("signature") or {}
        if "sample_interval_us" in sig and int(sig["sample_interval_us"]) != int(expected_interval_us):
            raise ValueError(
                f"LMDB cache at {self.split_root} has sample_interval_us={sig['sample_interval_us']}, "
                f"expected {expected_interval_us}"
            )
        if "horizon" in sig and int(sig["horizon"]) < int(expected_horizon):
            raise ValueError(
                f"LMDB cache at {self.split_root} has horizon={sig['horizon']} < expected {expected_horizon}"
            )

    def sequences(self) -> List[List[int]]:
        return self.reader.sequences()

    def eval_info(self, token: str) -> Dict[str, Any]:
        info = self.reader.read_eval(token)
        if info:
            return info
        _, targets, _, _ = self.reader.read_sample(token, decode_images=False)
        return {
            "trajectory": np.asarray(targets["trajectory"], dtype=np.float64),
            "mask": np.asarray(targets["trajectory_mask"], dtype=np.float64),
        }

    def __getitem__(self, index: int) -> Tuple[Dict[str, Any], Dict[str, Any], str]:
        token = self.tokens[index]
        features, targets, _, images = self.reader.read_sample(
            token,
            decode_images=True,
            views=self.views,
            include_eval=False,
            image_output="numpy",
        )
        if images and isinstance(features.get("cameras"), list):
            updated_cams = []
            for cam in features["cameras"]:
                cam_copy = dict(cam)
                view = cam_copy.get("view")
                if view in images:
                    cam_copy["image"] = images[view]
                updated_cams.append(cam_copy)
            features["cameras"] = updated_cams
        return features, targets, token

    def close(self) -> None:
        self.reader.close()

    def __enter__(self) -> "LMDBCanonicalDataset":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def pack_external_cache_to_lmdb(
    external_cache_root: Union[str, Path],
    source: str,
    split: str,
    out_split_root: Union[str, Path],
    *,
    embed_images: bool = True,
    shard_size: int = DEFAULT_SHARD_SIZE,
    overwrite: bool = False,
) -> Path:
    """Convert a legacy ``ExternalCache`` split (``splits/<split>/``) into unified ``drivevla.lmdb``."""
    from drivevla.data.external import ExternalCacheDataset

    ds = ExternalCacheDataset(external_cache_root, source, split)
    first_features = ds[0][0] if len(ds) else {}
    views = [str(c["view"]) for c in first_features.get("cameras", []) if isinstance(c, Mapping) and "view" in c]
    sig = build_cache_signature(
        source=source,
        split=split,
        cameras=views or None,
        schema=LMDB_SCHEMA,
    )
    with LMDBShardWriter(
        out_split_root,
        source=source,
        split=split,
        shard_size=shard_size,
        cache_signature=sig,
        overwrite=overwrite,
    ) as writer:
        for idx in range(len(ds)):
            features, targets, token = ds[idx]
            img_map: Dict[str, bytes] = {}
            if embed_images and isinstance(features.get("cameras"), list):
                for cam in features["cameras"]:
                    path = cam.get("path")
                    if path and Path(path).is_file():
                        img_map[str(cam["view"])] = Path(path).read_bytes()
                    elif "image" in cam:
                        img_map[str(cam["view"])] = _image_to_encoded_bytes(cam["image"])
            clip_id = str(features.get("stream_id") or "")
            ts_us = int(round(float(features.get("timestamp", 0.0)) * 1e6)) if features.get("timestamp") else 0
            writer.write_sample(
                token,
                features,
                targets,
                eval_data=ds.eval_info(token),
                image_bytes=img_map or None,
                clip_id=clip_id,
                frame_idx=idx,
                timestamp_us=ts_us,
            )
    return Path(out_split_root) / INDEX_JSON_NAME


def _load_gz_pickle(path: Path) -> Any:
    with gzip.open(path, "rb") as stream:
        return pickle.load(stream)


def pack_gz_cache_to_lmdb(
    gz_split_root: Union[str, Path],
    out_split_root: Union[str, Path],
    *,
    source: str = "dataset",
    split: str = "train",
    embed_images: bool = False,
    shard_size: int = DEFAULT_SHARD_SIZE,
    overwrite: bool = False,
    cache_signature: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Pack a per-token ``.gz`` cache tree (generic ``{features,targets}.gz`` or NAVSIM
    ``unidrivevla_sample_{feature,target}.gz``) into ``drivevla.lmdb``."""
    src_root = Path(gz_split_root).expanduser().resolve()
    pair_candidates = (
        ("features.gz", "targets.gz"),
        ("unidrivevla_sample_feature.gz", "unidrivevla_sample_target.gz"),
    )
    token_entries: List[Tuple[Path, str, str]] = []
    for feat_name, tgt_name in pair_candidates:
        found = sorted(
            (p.parent, feat_name, tgt_name)
            for p in src_root.rglob(feat_name)
            if (p.parent / tgt_name).is_file()
        )
        if found:
            token_entries = found
            break
    if not token_entries:
        raise FileNotFoundError(
            f"No per-token .gz cache directories found under {src_root} "
            f"(checked {[f'{a}/{b}' for a, b in pair_candidates]})"
        )

    if cache_signature is not None:
        sig = dict(cache_signature)
    elif str(source).lower() == "navsim":
        sig = build_cache_signature(
            source="navsim",
            split=split,
            frame="ego",
            horizon=8,
            pose_interval=0.5,
            schema=LMDB_SCHEMA,
        )
    else:
        sig = build_cache_signature(source=source, split=split, schema=LMDB_SCHEMA)

    with LMDBShardWriter(
        out_split_root,
        source=source,
        split=split,
        shard_size=shard_size,
        cache_signature=sig,
        overwrite=overwrite,
    ) as writer:
        for idx, (tok_dir, feat_name, tgt_name) in enumerate(token_entries):
            token = tok_dir.name
            clip_id = tok_dir.parent.name if tok_dir.parent != src_root else ""
            features = _load_gz_pickle(tok_dir / feat_name)
            targets = _load_gz_pickle(tok_dir / tgt_name)
            eval_path = tok_dir / "eval.gz"
            eval_data = _load_gz_pickle(eval_path) if eval_path.is_file() else None
            img_map: Dict[str, bytes] = {}
            if embed_images:
                if isinstance(features.get("cameras"), list):
                    for cam in features["cameras"]:
                        path = cam.get("path")
                        if path and Path(path).is_file():
                            img_map[str(cam["view"])] = _image_to_encoded_bytes(Path(path))
                elif isinstance(features.get("camera_paths"), list):
                    for view, cam_ref in features["camera_paths"]:
                        img_map[str(view)] = _image_to_encoded_bytes(cam_ref)
            writer.write_sample(
                token,
                features,
                targets,
                eval_data=eval_data,
                image_bytes=img_map or None,
                clip_id=clip_id,
                frame_idx=idx,
            )
    return Path(out_split_root) / INDEX_JSON_NAME
