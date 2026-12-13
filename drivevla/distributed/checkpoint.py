"""Model export (``.safetensors`` + legacy ``.ckpt`` read compat) and sharded DCP resume state."""

from __future__ import annotations

from bisect import bisect_left
import json
import logging
import os
from pathlib import Path
import pickle
import re
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.distributed.checkpoint.api import CheckpointException

logger = logging.getLogger(__name__)

MODEL_CKPT_EXT = ".safetensors"
LEGACY_CKPT_EXTS = (".ckpt", ".pth", ".pt")
META_ENCODING_KEY = "_drivevla_meta_encoding"
META_ENCODING_VALUE = "json"

STEP_DIR = re.compile(r"^step_(\d+)(?:_e(\d+)_b(\d+))?$")
DONE_FILE = "trainer_state.pt"


def canonical(name: str) -> str:
    """Parameter name without DDP, compile, and activation-checkpoint wrapper prefixes, as in DCP state dicts."""
    name = name.replace("_checkpoint_wrapped_module.", "").replace("_orig_mod.", "")
    return name[len("module."):] if name.startswith("module.") else name


def clear_state_dict_cache() -> None:
    """Clear PyTorch 2.6 DCP FQN cache so released FSDP CUDA shards can be garbage-collected."""
    try:
        from torch.distributed.checkpoint import state_dict
    except ImportError:
        return
    clear = getattr(getattr(state_dict, "_get_fqns", None), "cache_clear", None)
    if callable(clear):
        clear()


def _encode_safetensors_metadata(metadata: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    if not metadata:
        return {}
    encoded: Dict[str, str] = {META_ENCODING_KEY: META_ENCODING_VALUE}
    for key, value in metadata.items():
        if str(key) == META_ENCODING_KEY:
            continue
        encoded[str(key)] = json.dumps(value, separators=(",", ":"), allow_nan=False)
    return encoded


def _decode_safetensors_metadata(raw: Optional[Mapping[str, str]]) -> Dict[str, Any]:
    if not raw:
        return {}
    is_json = raw.get(META_ENCODING_KEY) == META_ENCODING_VALUE
    out: Dict[str, Any] = {}
    for key, value in raw.items():
        if key == META_ENCODING_KEY:
            continue
        if is_json:
            try:
                out[key] = json.loads(value)
                continue
            except (TypeError, json.JSONDecodeError):
                pass
        out[key] = value
    return out


def _prepare_safetensors_state(state_dict: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
    """Convert tensors to CPU contiguous and clone tied/shared-storage views for safetensors."""
    clean: Dict[str, torch.Tensor] = {}
    seen_storages: set[int] = set()
    for key, value in state_dict.items():
        if not torch.is_tensor(value):
            raise TypeError(f"safetensors state_dict entry {key!r} must be a torch.Tensor, got {type(value).__name__}")
        if value.is_complex():
            raise ValueError(f"safetensors does not support complex dtype {value.dtype} for {key!r}")
        tensor = value.detach()
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        try:
            storage = tensor.untyped_storage()
            nbytes = int(storage.nbytes())
            storage_ptr = int(storage.data_ptr())
        except AttributeError:  # pragma: no cover - PyTorch < 2.0 fallback
            nbytes = int(tensor.numel() * tensor.element_size())
            storage_ptr = int(tensor.data_ptr())
        if nbytes > 0:
            if storage_ptr in seen_storages:
                tensor = tensor.clone()
                try:
                    storage_ptr = int(tensor.untyped_storage().data_ptr())
                except AttributeError:  # pragma: no cover
                    storage_ptr = int(tensor.data_ptr())
            seen_storages.add(storage_ptr)
        clean[str(key)] = tensor
    return clean


def save_model_checkpoint(
    path: Union[str, Path],
    state_dict: Mapping[str, torch.Tensor],
    *,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Atomically save a model checkpoint (``.safetensors`` canonical; legacy ``.ckpt``/``.pt`` if requested)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    try:
        if target.suffix.lower() == MODEL_CKPT_EXT:
            from safetensors.torch import save_file

            clean = _prepare_safetensors_state(state_dict)
            encoded_meta = _encode_safetensors_metadata(metadata)
            save_file(clean, str(tmp), metadata=encoded_meta or None)
        else:
            payload: Dict[str, Any] = {"state_dict": dict(state_dict)}
            if metadata:
                for key, value in metadata.items():
                    if key != "state_dict":
                        payload[str(key)] = value
            torch.save(payload, tmp)
        os.replace(str(tmp), str(target))
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return target


def _torch_load_legacy(
    path: Union[str, Path],
    *,
    map_location: Union[str, torch.device] = "cpu",
    mmap: bool = False,
) -> Any:
    """Load legacy PyTorch `.ckpt`/`.pt`/`.pth` safely, falling back to weights_only=False on PyTorch 2.6+."""
    target = str(path)
    if mmap:
        try:
            return torch.load(target, map_location=map_location, weights_only=True, mmap=True)
        except (TypeError, ValueError):
            pass
        except (pickle.UnpicklingError, RuntimeError):
            return torch.load(target, map_location=map_location, weights_only=False)
    try:
        return torch.load(target, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, TypeError, ValueError):
        return torch.load(target, map_location=map_location, weights_only=False)


def read_checkpoint_metadata(path: Union[str, Path]) -> Dict[str, Any]:
    """Read checkpoint metadata without loading tensors (0-tensor header read for ``.safetensors``)."""
    target = Path(path)
    if target.suffix.lower() == MODEL_CKPT_EXT:
        from safetensors import safe_open

        with safe_open(str(target), framework="numpy") as handle:
            return _decode_safetensors_metadata(handle.metadata())

    loaded = _torch_load_legacy(target, map_location="cpu", mmap=True)
    if not isinstance(loaded, dict):
        return {}
    if "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
        return {str(k): v for k, v in loaded.items() if k != "state_dict"}
    return {str(k): v for k, v in loaded.items() if not torch.is_tensor(v)}


def load_model_checkpoint(
    path: Union[str, Path],
    *,
    map_location: Union[str, torch.device] = "cpu",
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    """Load ``(state_dict, metadata)`` from either ``.safetensors`` or legacy ``.ckpt``/``.pth``/``.pt``."""
    target = Path(path)
    if target.suffix.lower() == MODEL_CKPT_EXT:
        from safetensors import safe_open

        device = str(map_location) if isinstance(map_location, torch.device) else str(map_location)
        state: Dict[str, torch.Tensor] = {}
        with safe_open(str(target), framework="pt", device=device) as handle:
            meta = _decode_safetensors_metadata(handle.metadata())
            for key in handle.keys():
                state[key] = handle.get_tensor(key)
        return state, meta

    loaded = _torch_load_legacy(target, map_location=map_location, mmap=False)
    if not isinstance(loaded, dict):
        raise TypeError(f"checkpoint {target} must be a mapping, got {type(loaded).__name__}")
    if "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
        state = dict(loaded["state_dict"])
        meta = {str(k): v for k, v in loaded.items() if k != "state_dict"}
        return state, meta
    if isinstance(loaded.get("module"), dict):
        state = dict(loaded["module"])
        meta = {str(k): v for k, v in loaded.items() if k != "module"}
        return state, meta
    state = {str(k): v for k, v in loaded.items() if torch.is_tensor(v)}
    meta = {str(k): v for k, v in loaded.items() if not torch.is_tensor(v)}
    return state, meta


def _is_sharded_model(model: nn.Module) -> bool:
    """Return True if any parameter or buffer is a DTensor / FSDP2 shard requiring collective gathering."""
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        DTensor = None
    for tensor in model.parameters():
        if (DTensor is not None and isinstance(tensor, DTensor)) or hasattr(tensor, "full_tensor"):
            return True
    for tensor in model.buffers():
        if (DTensor is not None and isinstance(tensor, DTensor)) or hasattr(tensor, "full_tensor"):
            return True
    return False


def _dcp_writer_threads() -> int:
    env_val = os.environ.get("DRIVEVLA_DCP_THREADS", "").strip()
    if env_val.isdigit() and int(env_val) >= 1:
        return int(env_val)
    from drivevla.train.runtime_ops import available_cpu_count

    return min(8, max(2, available_cpu_count()))


def _make_dcp_writer(path: Path):
    """Multi-threaded FileSystemWriter with larger staging copy-ahead for fast DCP saves."""
    from torch.distributed.checkpoint.filesystem import FileSystemWriter

    threads = _dcp_writer_threads()
    sync_files = os.environ.get("DRIVEVLA_DCP_SYNC_FILES", "1").strip().lower() not in ("0", "false", "no")
    try:
        return FileSystemWriter(
            str(path),
            single_file_per_rank=(threads <= 1),
            sync_files=sync_files,
            thread_count=threads,
            per_thread_copy_ahead=64_000_000,
            overwrite=True,
        )
    except TypeError:
        return FileSystemWriter(str(path))


def export_model_state(model: nn.Module, *, save_frozen_params: bool = True) -> Dict[str, torch.Tensor]:
    """Full, unsharded weights on rank 0 (CPU); empty dict elsewhere. Collective for sharded models."""
    if not _is_sharded_model(model):
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return {}
        frozen: set[str] = set()
        if not save_frozen_params:
            frozen = {
                canonical(name)
                for name, p in model.named_parameters(remove_duplicate=False)
                if not p.requires_grad
            }
        out: Dict[str, torch.Tensor] = {}
        for raw_key, value in model.state_dict().items():
            if not torch.is_tensor(value):
                continue
            key = canonical(raw_key)
            if frozen and key in frozen:
                continue
            tensor = value.detach()
            if tensor.device.type != "cpu":
                tensor = tensor.cpu()
            else:
                tensor = tensor.clone()
            if not tensor.is_contiguous():
                tensor = tensor.contiguous()
            out[key] = tensor
        return out

    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    return get_model_state_dict(
        model,
        options=StateDictOptions(
            full_state_dict=True,
            cpu_offload=True,
            ignore_frozen_params=not bool(save_frozen_params),
        ),
    )


def training_state(
    model: nn.Module,
    optimizer,
    ema=None,
    ignore_frozen_params: Optional[bool] = None,
    *,
    save_frozen_params: Optional[bool] = None,
):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_state_dict

    if save_frozen_params is not None:
        ignore_frozen = not bool(save_frozen_params)
    elif ignore_frozen_params is not None:
        ignore_frozen = bool(ignore_frozen_params)
    else:
        ignore_frozen = False
    model_sd, optim_sd = get_state_dict(
        model,
        optimizer,
        options=StateDictOptions(ignore_frozen_params=ignore_frozen),
    )
    state = {"model": model_sd, "optim": optim_sd}
    if ema is not None:
        state["ema"] = ema.state_dict()
    return state


def _prune_optimizer_slots(optimizer_state: dict, checkpoint_keys) -> None:
    """Drop get_state_dict's synthetic zero slots that the saved optimizer never initialized."""
    states = optimizer_state.get("state")
    if not isinstance(states, dict):
        raise TypeError("optimizer state must contain a mapping at 'state'")
    checkpoint_keys = set(checkpoint_keys)
    sorted_keys = sorted(checkpoint_keys)

    def exists(prefix):
        if prefix in checkpoint_keys:
            return True
        child_prefix = prefix + "."
        index = bisect_left(sorted_keys, child_prefix)
        return index < len(sorted_keys) and sorted_keys[index].startswith(child_prefix)

    def prune(value, prefix):
        if isinstance(value, dict):
            for name in list(value):
                child_prefix = f"{prefix}.{name}"
                if not exists(child_prefix):
                    del value[name]
                else:
                    prune(value[name], child_prefix)
            return bool(value)
        return prefix in checkpoint_keys

    for name in list(states):
        prune(states[name], f"optim.state.{name}")


def _atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as stream:
            torch.save(obj, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(tmp), str(path))
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


class ResumeCheckpointer:
    """Sharded model + optimizer state via torch.distributed.checkpoint, written in the background."""

    def __init__(
        self,
        root: Path,
        ctx,
        async_save: bool = True,
        keep_last: int = 1,
        *,
        legacy_root: Optional[Path] = None,
    ):
        if isinstance(keep_last, bool) or not isinstance(keep_last, int) or keep_last < 1:
            raise ValueError("ResumeCheckpointer keep_last must be an integer >= 1")
        self.root = Path(root)
        self.legacy_root = Path(legacy_root) if legacy_root is not None else None
        self.ctx = ctx
        self.async_save = async_save
        self.keep_last = int(keep_last)
        self.pending = None
        self._dcp_group = None

    def _checkpoint_group(self):
        if self._dcp_group is not None:
            return self._dcp_group
        if self.ctx.world_size > 1:
            import torch.distributed as dist

            self._dcp_group = dist.new_group(backend="gloo")
        else:
            self._dcp_group = self.ctx.gloo_group()
        return self._dcp_group

    def prune_old(self, *, keep: Optional[int] = None) -> int:
        """Remove completed DCP resume directories beyond the latest ``keep`` entries (main rank only)."""
        import shutil

        if not self.ctx.is_main:
            return 0
        limit = getattr(self, "keep_last", 1) if keep is None else max(1, int(keep))
        done = self.complete()
        if len(done) <= limit:
            return 0
        removed = 0
        for _, old in done[:-limit]:
            shutil.rmtree(old, ignore_errors=True)
            removed += 1
        return removed

    @staticmethod
    def _complete_in(directory: Path):
        if not directory.is_dir():
            return []
        return sorted(
            (
                (
                    int(m.group(1)),
                    int(m.group(2)) if m.group(2) is not None else -1,
                    int(m.group(3)) if m.group(3) is not None else -1,
                ),
                p,
            )
            for p in directory.iterdir()
            if (m := STEP_DIR.match(p.name)) and (p / DONE_FILE).is_file()
        )

    def complete(self):
        return self._complete_in(self.root)

    def latest(self) -> Optional[Path]:
        done = self.complete()
        if done:
            return done[-1][1]
        if self.legacy_root is not None:
            legacy_done = self._complete_in(self.legacy_root)
            if legacy_done:
                return legacy_done[-1][1]
        return None

    def barrier(self) -> None:
        barrier_fn = getattr(self.ctx, "barrier", None)
        if callable(barrier_fn):
            barrier_fn()
        elif getattr(self.ctx, "world_size", 1) > 1:
            raise RuntimeError("Distributed context with world_size > 1 must implement barrier()")

    def save(
        self,
        step: int,
        model: nn.Module,
        optimizer,
        extra: dict,
        ema=None,
        rank_state=None,
        position=None,
        *,
        save_frozen_params: bool = True,
    ) -> None:
        import torch.distributed.checkpoint as dcp

        self.wait()
        suffix = "" if position is None else f"_e{int(position[0]):04d}_b{int(position[1]):08d}"
        path = self.root / f"step_{step:08d}{suffix}"
        if self.ctx.is_main:
            self.prune_old(keep=max(1, getattr(self, "keep_last", 1)))
            path.mkdir(parents=True, exist_ok=True)
            (path / DONE_FILE).unlink(missing_ok=True)
        self.barrier()
        if rank_state is not None:
            rank_path = path / f"rank_{self.ctx.rank:05d}.pt"
            _atomic_torch_save(rank_state, rank_path)
            self.barrier()
        extra = {
            **extra,
            "ema": ema is not None,
            "model_state_complete": bool(save_frozen_params),
            "rank_state_complete": rank_state is not None,
            "world_size": self.ctx.world_size,
        }
        state = training_state(model, optimizer, ema, save_frozen_params=bool(save_frozen_params))
        group = self._checkpoint_group()
        storage_writer = _make_dcp_writer(path)

        if self.async_save:
            try:
                future = dcp.async_save(
                    state, checkpoint_id=str(path), storage_writer=storage_writer, process_group=group
                )
            except (Exception, CheckpointException) as exc:
                from concurrent.futures import Future

                future = Future()
                future.set_exception(exc)
            self.pending = (future, path, extra)
        else:
            error = None
            try:
                dcp.save(state, checkpoint_id=str(path), storage_writer=storage_writer, process_group=group)
            except (Exception, CheckpointException) as exc:
                error = exc
            self._finish(path, extra, data_error=error)

    def _gather_errors(self, error):
        if self.ctx.world_size == 1:
            return [error]
        import torch.distributed as dist

        errors = [None] * self.ctx.world_size
        dist.all_gather_object(errors, error, group=self._checkpoint_group())
        return errors

    def _check_errors(self, stage: str, error):
        message = None if error is None else f"{type(error).__name__}: {error}"
        errors = self._gather_errors(message)
        failed = [f"rank {rank}: {value}" for rank, value in enumerate(errors) if value is not None]
        if failed:
            raise RuntimeError(f"checkpoint {stage} failed ({'; '.join(failed)})") from error

    def _write_done(self, path: Path, extra: dict) -> None:
        _atomic_torch_save(extra, path / DONE_FILE)
        logger.info("Resume state written to %s", path)

    def _finish(self, path: Path, extra: dict, future=None, data_error=None) -> None:
        error = data_error
        if future is not None:
            try:
                future.result()
            except (Exception, CheckpointException) as exc:
                error = exc
        self._check_errors("data write", error)

        error = None
        if self.ctx.is_main:
            try:
                self._write_done(path, extra)
                self.prune_old()
            except Exception as exc:
                error = exc
        self._check_errors("completion marker write", error)

    def load(self, path: Path, model: nn.Module, optimizer, ema=None, require_rank_state: bool = False) -> dict:
        import torch.distributed.checkpoint as dcp
        from torch.distributed.checkpoint.filesystem import FileSystemReader
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict, set_state_dict

        extra = torch.load(path / DONE_FILE, map_location="cpu", weights_only=False)
        if require_rank_state:
            if not extra.get("rank_state_complete"):
                raise RuntimeError(f"checkpoint {path} has no per-rank state; exact resume needs a new checkpoint")
            if int(extra.get("world_size", -1)) != self.ctx.world_size:
                raise RuntimeError(
                    f"exact resume requires the saved world size {extra.get('world_size')} to match "
                    f"the current world size {self.ctx.world_size}"
                )
            rank_path = path / f"rank_{self.ctx.rank:05d}.pt"
            if not rank_path.is_file():
                legacy_rank_path = path / f"rank_state_{self.ctx.rank:05d}.pt"
                if legacy_rank_path.is_file():
                    rank_path = legacy_rank_path
            if not rank_path.is_file():
                raise RuntimeError(f"checkpoint {path} is missing rank state for rank {self.ctx.rank}")
            extra["_rank_state"] = torch.load(rank_path, map_location="cpu", weights_only=False)
        saved_ema = ema if extra.get("ema") else None
        ignore_frozen = not extra.get("model_state_complete", False)
        state = training_state(model, optimizer, saved_ema, ignore_frozen_params=ignore_frozen)
        reader = FileSystemReader(str(path))
        metadata = reader.read_metadata()
        if "optim" in state:
            _prune_optimizer_slots(state["optim"], metadata.state_dict_metadata)
        dcp.load(state, storage_reader=reader, process_group=self._checkpoint_group())
        if ignore_frozen:
            for key, value in get_model_state_dict(model).items():
                state["model"].setdefault(key, value)
        result = set_state_dict(
            model,
            optimizer,
            model_state_dict=state["model"],
            optim_state_dict=state["optim"],
            options=StateDictOptions(ignore_frozen_params=ignore_frozen, strict=False),
        )
        clear_state_dict_cache()
        for parameter, value in list(optimizer.state.items()):
            if isinstance(value, dict) and not value:
                optimizer.state.pop(parameter, None)
        frozen = {canonical(name) for name, p in model.named_parameters() if not p.requires_grad}
        missing = [key for key in result.missing_keys if canonical(key) not in frozen]
        if missing or result.unexpected_keys:
            raise RuntimeError(
                f"resume state {path} does not match the model: missing {missing[:8]}, "
                f"unexpected {list(result.unexpected_keys)[:8]}"
            )
        if ema is not None and saved_ema is None:
            logger.info("resume state %s has no EMA; the average restarts from the loaded weights", path)
            ema.reset()
        return extra

    def wait(self) -> None:
        if self.pending is not None:
            future, path, extra = self.pending
            try:
                self._finish(path, extra, future)
            finally:
                self.pending = None
                clear_state_dict_cache()
