from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

logger = logging.getLogger(__name__)

DEFAULT_SECURED_SOURCE = Path("/securedstorage/DATAsec/cole/Data-secured")
DEFAULT_FILE_SERVER_PATH = Path("/home/ramanlab/Fileserver/cole/Data-secured")
DEFAULT_BOX_REMOTE = "Box-Folder"
DEFAULT_BOX_FOLDER = "Data-Secured"
DEFAULT_STATE_FILE = Path("~/Documents/cole/cache/data_secured_sync_state.json")
DEFAULT_FULL_SYNC_EVERY_DAYS = 7.0
#: Slack subtracted from the last good sync's start when listing new files.
CTIME_MARGIN_S = 120.0


@dataclass(frozen=True)
class FileServerSyncConfig:
    enabled: bool = True
    path: Path = DEFAULT_FILE_SERVER_PATH


@dataclass(frozen=True)
class BoxSyncConfig:
    enabled: bool = True
    remote: str = DEFAULT_BOX_REMOTE
    folder: str = DEFAULT_BOX_FOLDER


@dataclass(frozen=True)
class DataSecuredSyncConfig:
    enabled: bool = False
    source: Path = DEFAULT_SECURED_SOURCE
    file_server: FileServerSyncConfig = field(default_factory=FileServerSyncConfig)
    box: BoxSyncConfig = field(default_factory=BoxSyncConfig)
    #: Push only files that landed since each destination's last good sync.
    incremental: bool = False
    state_file: Path = DEFAULT_STATE_FILE
    full_sync_every_days: float = DEFAULT_FULL_SYNC_EVERY_DAYS


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def load_data_secured_sync_config(raw_cfg: Mapping[str, Any]) -> DataSecuredSyncConfig:
    backups_cfg = _as_mapping(raw_cfg.get("backups"))
    sync_cfg = _as_mapping(backups_cfg.get("data_secured_sync"))
    file_server_cfg = _as_mapping(sync_cfg.get("file_server"))
    box_cfg = _as_mapping(sync_cfg.get("box"))

    folder = str(box_cfg.get("folder", DEFAULT_BOX_FOLDER)).strip("/")
    return DataSecuredSyncConfig(
        enabled=bool(sync_cfg.get("enabled", False)),
        source=Path(sync_cfg.get("source", DEFAULT_SECURED_SOURCE)).expanduser().resolve(),
        file_server=FileServerSyncConfig(
            enabled=bool(file_server_cfg.get("enabled", True)),
            path=Path(file_server_cfg.get("path", DEFAULT_FILE_SERVER_PATH)).expanduser().resolve(),
        ),
        box=BoxSyncConfig(
            enabled=bool(box_cfg.get("enabled", True)),
            remote=str(box_cfg.get("remote", DEFAULT_BOX_REMOTE)),
            folder=folder,
        ),
        incremental=bool(sync_cfg.get("incremental", False)),
        state_file=Path(sync_cfg.get("state_file", DEFAULT_STATE_FILE)).expanduser(),
        full_sync_every_days=float(
            sync_cfg.get("full_sync_every_days", DEFAULT_FULL_SYNC_EVERY_DAYS)
        ),
    )


def changed_files_since(source: Path | str, since: float) -> list[str]:
    """Relative paths of files under *source* whose ctime is at or after *since*.

    ctime, not mtime: secure_copy_and_cleanup copies with shutil.copy2, which
    keeps the ORIGINAL mtime, but the kernel sets ctime when the file lands here
    (and on any later rename/chmod -- an extra file pushed, never one missed).
    Killed-copy ``.*.partial`` leftovers are left out.
    """
    root = Path(source).expanduser().resolve()
    found: list[str] = []
    stack = [root]
    while stack:
        here = stack.pop()
        try:
            entries = list(os.scandir(here))
        except OSError as exc:
            logger.warning("Cannot list %s for the incremental sync: %s", here, exc)
            continue
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                stack.append(Path(entry.path))
                continue
            name = entry.name
            if name.startswith(".") and name.endswith(".partial"):
                continue
            try:
                ctime = entry.stat(follow_symlinks=False).st_ctime
            except OSError:
                continue
            if ctime >= since:
                found.append(Path(entry.path).relative_to(root).as_posix())
    return sorted(found)


def _read_state(path: Path) -> dict[str, dict[str, float]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except Exception as exc:  # a broken state file means "sync everything once"
        logger.warning("Unreadable sync state %s (%s); doing a full sync.", path, exc)
        return {}


def _write_state(path: Path, state: Mapping[str, Mapping[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def collect_relative_file_sample(source: Path | str, limit: int) -> list[str]:
    """Return up to *limit* relative file paths for a small verification sync."""

    if limit <= 0:
        return []

    source_path = Path(source).expanduser().resolve()
    if not source_path.is_dir():
        raise FileNotFoundError(f"Data-secured source is not a directory: {source_path}")

    preferred: list[str] = []
    fallback: list[str] = []
    for path in source_path.rglob("*"):
        if not path.is_file():
            continue
        if path.name.startswith(".") and path.name.endswith(".partial"):
            continue        # a killed secure copy's leftover, never data
        relative = path.relative_to(source_path).as_posix()
        if any(part.startswith(".") for part in Path(relative).parts):
            fallback.append(relative)
        else:
            preferred.append(relative)
            if len(preferred) >= limit:
                break

    sample = preferred[:limit]
    if len(sample) < limit:
        sample.extend(fallback[: limit - len(sample)])
    return sample


#: Temporary names secure_copy_and_cleanup copies under before renaming.
PARTIAL_EXCLUDE = ".*.partial"


def build_file_server_sync_command(
    source: Path | str,
    destination: Path | str,
    *,
    dry_run: bool = False,
    files_from: Path | str | None = None,
) -> list[str]:
    cmd = ["rsync", "-a", "--update", "--human-readable", "--itemize-changes"]
    # A leftover from a killed secure copy is never pushed on.
    cmd.extend(["--exclude", PARTIAL_EXCLUDE])
    if dry_run:
        cmd.append("--dry-run")
    if files_from is not None:
        cmd.extend(["--files-from", str(files_from)])
    cmd.extend([f"{Path(source).expanduser().resolve()}/", f"{Path(destination).expanduser().resolve()}/"])
    return cmd


def build_box_sync_command(
    source: Path | str,
    *,
    remote: str,
    folder: str,
    dry_run: bool = False,
    files_from: Path | str | None = None,
) -> list[str]:
    target = f"{remote}:{folder}" if folder else f"{remote}:"
    cmd = ["rclone", "copy"]
    # rclone refuses any filter flag next to --files-from; a sample list never names a
    # partial (collect_relative_file_sample leaves them out).
    if files_from is None:
        cmd.extend(["--exclude", PARTIAL_EXCLUDE])
    if dry_run:
        cmd.append("--dry-run")
    if files_from is not None:
        cmd.extend(["--files-from", str(files_from)])
    cmd.extend(
        [
            str(Path(source).expanduser().resolve()),
            target,
            "--update",
            "--create-empty-src-dirs",
            "--copy-links",
            "-v",
        ]
    )
    return cmd


def _write_files_from(sample_files: Sequence[str]) -> tempfile.TemporaryDirectory[str] | None:
    if not sample_files:
        return None
    tmpdir = tempfile.TemporaryDirectory(prefix="data_secured_sync_")
    files_from = Path(tmpdir.name) / "files_from.txt"
    files_from.write_text("\n".join(sample_files) + "\n", encoding="utf-8")
    return tmpdir


_SYNC_TIMEOUT_SECONDS = 4 * 60 * 60  # 4 hours hard limit per destination


def _run_command(label: str, cmd: Sequence[str]) -> bool:
    logger.info("%s sync command: %s", label, " ".join(cmd))
    try:
        result = subprocess.run(
            list(cmd),
            check=False,
            timeout=_SYNC_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        logger.error(
            "%s sync timed out after %d seconds. The process was killed.",
            label,
            _SYNC_TIMEOUT_SECONDS,
        )
        return False
    if result.returncode == 0:
        logger.info("%s sync completed.", label)
        return True
    logger.error("%s sync failed with exit code %s.", label, result.returncode)
    return False


def sync_data_secured(
    raw_cfg: Mapping[str, Any],
    *,
    dry_run: bool = False,
    sample_files: Sequence[str] | None = None,
    destinations: Sequence[str] | None = None,
    full: bool = False,
) -> dict[str, bool]:
    """Incrementally copy Data-secured to the file server and Box.

    This intentionally uses copy semantics rather than sync semantics so files
    missing from the destinations are not deleted.

    With ``incremental: true`` in the config, each destination is handed only the
    files that landed since its last successful sync (``changed_files_since``);
    the first run, ``full=True`` and every ``full_sync_every_days`` hand over the
    whole tree instead. A failed destination keeps its old mark, so its files are
    offered again next run. Dry runs and sample syncs never move the marks.
    """

    cfg = load_data_secured_sync_config(raw_cfg)
    if not cfg.enabled:
        logger.info("Data-secured sync disabled; skipping.")
        return {}
    if not cfg.source.is_dir():
        raise FileNotFoundError(f"Data-secured source is not a directory: {cfg.source}")

    selected = set(destinations or ("file_server", "box"))
    tmpdir = _write_files_from(sample_files or [])
    files_from = Path(tmpdir.name) / "files_from.txt" if tmpdir is not None else None

    if sample_files:
        logger.info("Running Data-secured verification sync with %d file(s).", len(sample_files))

    incremental = cfg.incremental and not sample_files
    track = incremental and not dry_run
    state = _read_state(cfg.state_file) if incremental else {}
    started = time.time()
    listed: dict[float, list[str]] = {}

    def plan(dest: str) -> tuple[bool, Path | None, list[str] | None]:
        """(is_full, files_from, file list) for one destination."""
        if not incremental:
            return False, files_from, None
        mark = state.get(dest) or {}
        last_ok, last_full = mark.get("last_ok"), mark.get("last_full")
        stale = (
            last_full is None
            or started - float(last_full) > cfg.full_sync_every_days * 86400
        )
        if full or last_ok is None or stale:
            why = "requested" if full else "no previous sync" if last_ok is None else (
                f"last full sync over {cfg.full_sync_every_days:g} days ago")
            logger.info("%s: full sync (%s).", dest, why)
            return True, None, None
        since = float(last_ok) - CTIME_MARGIN_S
        if since not in listed:
            t0 = time.time()
            listed[since] = changed_files_since(cfg.source, since)
            logger.info("Incremental sync: %d file(s) landed since %s (listed in %.1f s).",
                        len(listed[since]), time.strftime("%Y-%m-%d %H:%M:%S",
                                                          time.localtime(since)),
                        time.time() - t0)
        return False, None, listed[since]

    def record(dest: str, ok: bool, was_full: bool) -> None:
        if not (track and ok):
            return
        mark = dict(state.get(dest) or {})
        mark["last_ok"] = started
        if was_full:
            mark["last_full"] = started
        state[dest] = mark
        _write_state(cfg.state_file, state)

    def run(dest: str, label: str, build) -> None:
        was_full, ff, files = plan(dest)
        if files is not None and not files:
            logger.info("%s sync: nothing new since the last sync; skipped.", label)
            results[dest] = True
            record(dest, True, False)
            return
        own_dir = _write_files_from(files) if files else None
        try:
            if own_dir is not None:
                ff = Path(own_dir.name) / "files_from.txt"
            ok = _run_command(label, build(ff, bool(files)))
        finally:
            if own_dir is not None:
                own_dir.cleanup()
        results[dest] = ok
        record(dest, ok, was_full)

    results: dict[str, bool] = {}
    try:
        if "file_server" in selected and cfg.file_server.enabled:
            cfg.file_server.path.mkdir(parents=True, exist_ok=True)
            run("file_server", "File server", lambda ff, _inc: build_file_server_sync_command(
                cfg.source, cfg.file_server.path, dry_run=dry_run, files_from=ff))

        if "box" in selected and cfg.box.enabled:
            def box_cmd(ff, inc):
                cmd = build_box_sync_command(cfg.source, remote=cfg.box.remote,
                                             folder=cfg.box.folder, dry_run=dry_run,
                                             files_from=ff)
                # A short list: look each file up on Box instead of listing the
                # whole 277k-file remote tree first.
                return cmd + ["--no-traverse"] if inc else cmd
            run("box", "Box", box_cmd)
    finally:
        if tmpdir is not None:
            tmpdir.cleanup()

    if not results:
        logger.info("No Data-secured destinations enabled for the requested sync.")
    return results
