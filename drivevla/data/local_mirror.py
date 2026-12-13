"""Atomic NFS -> local NVMe Copy-on-Read mirror with cross-process locking.

Safe for multi-rank DDP jobs sharing a single node's local NVMe scratch directory:
only one process copies each file/directory via `.partial.<pid> -> os.replace`,
while sibling ranks wait on the cross-process lock (`fcntl.flock` on POSIX, atomic
lockfile fallback on Windows) and then read the cached local copy directly.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Iterable, List, Optional, Union

logger = logging.getLogger(__name__)

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None


@contextlib.contextmanager
def _interprocess_lock(lock_path: Path, timeout_s: float = 300.0):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if _fcntl is not None:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
        try:
            deadline = time.monotonic() + float(timeout_s)
            while True:
                try:
                    _fcntl.flock(fd, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"timed out after {timeout_s}s waiting for mirror lock {lock_path}")
                    time.sleep(0.05)
            yield
        finally:
            try:
                _fcntl.flock(fd, _fcntl.LOCK_UN)
            finally:
                os.close(fd)
        return

    # Cross-platform lock-file fallback (Windows).
    deadline = time.monotonic() + float(timeout_s)
    fd = None
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_RDWR)
            os.write(fd, f"{os.getpid()}\n".encode("ascii"))
            break
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out after {timeout_s}s waiting for mirror lock {lock_path}")
            time.sleep(0.05)
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)
        try:
            lock_path.unlink()
        except OSError:
            pass


def _mirror_target(src: Path, mirror_root: Path) -> Path:
    resolved = src.expanduser().resolve()
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
    return mirror_root.expanduser().resolve() / digest / resolved.name


def _is_fresh_file(src: Path, dst: Path) -> bool:
    if not dst.is_file():
        return False
    try:
        s_stat = src.stat()
        d_stat = dst.stat()
    except OSError:
        return False
    return s_stat.st_size == d_stat.st_size and d_stat.st_mtime >= s_stat.st_mtime


def mirror_to_local(
    src_path: Union[str, Path],
    mirror_root: Optional[Union[str, Path]],
    *,
    lock_timeout_s: float = 300.0,
) -> Path:
    """Copy-on-Read mirror a file or directory to `mirror_root` atomically; no-op when `mirror_root` is falsy."""
    src = Path(src_path).expanduser().resolve()
    if not mirror_root:
        return src
    if not src.exists():
        raise FileNotFoundError(f"cannot mirror missing source path: {src}")

    root = Path(mirror_root).expanduser().resolve()
    target = _mirror_target(src, root)

    # Fast lock-free read check when already mirrored and up-to-date.
    if src.is_file() and _is_fresh_file(src, target):
        return target
    done_marker = target.parent / f".{target.name}.complete"
    if src.is_dir() and target.is_dir() and done_marker.is_file():
        return target

    lock_path = target.parent / f".{target.name}.lock"
    with _interprocess_lock(lock_path, timeout_s=lock_timeout_s):
        if src.is_file():
            if _is_fresh_file(src, target):
                return target
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.parent / f".{target.name}.{os.getpid()}.partial"
            try:
                with open(src, "rb") as fin, open(partial, "wb") as fout:
                    shutil.copyfileobj(fin, fout, length=1024 * 1024)
                    fout.flush()
                    os.fsync(fout.fileno())
                s_stat = src.stat()
                os.utime(partial, (s_stat.st_atime, s_stat.st_mtime))
                os.replace(str(partial), str(target))
            finally:
                if partial.exists():
                    partial.unlink(missing_ok=True)
            logger.info("mirrored file %s -> %s", src, target)
            return target

        if target.is_dir() and done_marker.is_file():
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        staging = target.parent / f".{target.name}.{os.getpid()}.staging"
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        try:
            shutil.copytree(src, staging)
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            os.replace(str(staging), str(target))
            done_marker.write_text("ok\n", encoding="utf-8")
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
        logger.info("mirrored directory %s -> %s", src, target)
        return target


def mirror_paths(
    paths: Iterable[Union[str, Path]],
    mirror_root: Optional[Union[str, Path]],
    *,
    lock_timeout_s: float = 300.0,
) -> List[Path]:
    """Mirror a sequence of paths to local NVMe, preserving order."""
    return [mirror_to_local(p, mirror_root, lock_timeout_s=lock_timeout_s) for p in paths]
