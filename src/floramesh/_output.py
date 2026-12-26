"""Publish a GLB or related OBJ/MTL pair after every byte has been staged."""

from __future__ import annotations

import errno
import os
import shutil
import tempfile
from pathlib import Path


def check_target(path: Path, *, overwrite: bool) -> None:
    if type(overwrite) is not bool:
        raise ValueError("overwrite must be a boolean")
    if path.is_symlink():
        raise ValueError(f"refusing to replace symlink {path}")
    if path.exists():
        if not path.is_file():
            raise ValueError(f"expected a regular file at {path}")
        if not overwrite:
            raise FileExistsError(f"{path} already exists. Use --overwrite or overwrite=True to replace it")


def _publish_new(staged: Path, target: Path) -> None:
    try:
        os.link(staged, target)
    except OSError as exc:
        if exc.errno not in (errno.ENOTSUP, errno.ENOSYS, errno.EPERM, errno.EINVAL):
            raise
        # Some removable and network filesystems cannot create hard links.
        # Reserve a new path exclusively before replacing that placeholder.
        with target.open("xb"):
            pass
        try:
            os.replace(staged, target)
        except BaseException:
            target.unlink(missing_ok=True)
            raise


def write_outputs(files: dict[Path, bytes], *, overwrite: bool) -> None:
    """Stage beside the targets, commit each file, and roll back ordinary I/O errors.

    A multi-file replace cannot be atomic against process crashes or concurrent
    writers. Publish the MTL before the referencing OBJ and retain backups if
    recovery itself fails.
    """
    parent = next(iter(files)).parent
    for target in files:
        check_target(target, overwrite=overwrite)
    parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".floramesh-", dir=parent))
    backups: dict[Path, Path] = {}
    committed: list[Path] = []
    cleanup = True
    try:
        for i, (target, payload) in enumerate(files.items()):
            staged = work / f"new-{i}"
            with staged.open("wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            if overwrite and target.exists():
                check_target(target, overwrite=True)
                shutil.copymode(target, staged)
                backup = work / f"old-{i}"
                shutil.copy2(target, backup)
                backups[target] = backup

        for i, target in enumerate(files):
            staged = work / f"new-{i}"
            if target in backups:
                os.replace(staged, target)
            else:
                # Exclusive publish, even if the target appeared after preflight.
                _publish_new(staged, target)
            committed.append(target)
    except BaseException:
        for target in reversed(committed):
            try:
                if target in backups:
                    os.replace(backups[target], target)
                else:
                    target.unlink(missing_ok=True)
            except OSError as exc:
                cleanup = False
                raise OSError(f"could not restore {target}. Recovery files retained in {work}") from exc
        raise
    finally:
        if cleanup:
            shutil.rmtree(work)
