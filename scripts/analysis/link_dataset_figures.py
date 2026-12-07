#!/usr/bin/env python3
"""Link every pipeline figure of a set of datasets into one folder (user 2026-11-30).

Walks the figures root; any file or folder whose name contains one of ``names``
(a dataset, or a pair folder such as ``IAA-Odor10sP-24-1``) is linked into
``out_dir`` at the same relative path, so the figure-set names stay visible:

    <out_dir>/Graded-PER-Rasters/IAA-Odor10sP-Control-24-1  ->  <root>/Graded-PER-Rasters/...

A matching folder is linked whole and not descended into, so it follows whatever
the pipeline writes inside it later. Links, not copies: they never go stale.
Each run drops links whose target is gone and folders left empty by that, and
never touches a real file in ``out_dir``.

    python3 scripts/analysis/link_dataset_figures.py --out-dir DIR --name A --name B
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable

DEFAULT_ROOT = Path("/home/ramanlab/Documents/cole/Results/New-Opto-Fly-Figures")


def _matches(name: str, names: Iterable[str]) -> bool:
    return any(n in name for n in names)


def link_figures(root: Path, names: Iterable[str], out_dir: Path) -> int:
    """Link every matching file / folder under ``root`` into ``out_dir``; return the
    number of links in place afterwards."""
    root, out_dir = Path(root), Path(out_dir)
    names = [n for n in names if n]
    out_real = out_dir.resolve()
    wanted: dict[Path, Path] = {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        if here.resolve() == out_real or out_real in here.resolve().parents:
            dirnames[:] = []
            continue
        keep = []
        for d in sorted(dirnames):
            src = here / d
            if src.resolve() == out_real:
                continue
            if _matches(d, names):
                wanted[src.relative_to(root)] = src
            else:
                keep.append(d)
        dirnames[:] = keep
        for f in filenames:
            if _matches(f, names):
                src = here / f
                wanted[src.relative_to(root)] = src

    # drop links that point somewhere no longer wanted or no longer there
    if out_dir.exists():
        for p in sorted(out_dir.rglob("*"), key=lambda q: len(q.parts), reverse=True):
            if p.is_symlink():
                rel = p.relative_to(out_dir)
                if rel not in wanted or not p.exists():
                    p.unlink()
        for p in sorted(out_dir.rglob("*"), key=lambda q: len(q.parts), reverse=True):
            if p.is_dir() and not p.is_symlink() and not any(p.iterdir()):
                p.rmdir()

    for rel, src in wanted.items():
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink():
            if dst.resolve() == src.resolve():
                continue
            dst.unlink()
        elif dst.exists():
            continue                      # a real file or folder: never overwrite
        dst.symlink_to(src.resolve(), target_is_directory=src.is_dir())
    return sum(1 for p in out_dir.rglob("*") if p.is_symlink()) if out_dir.exists() else 0


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--name", action="append", required=True,
                    help="dataset or pair-folder name to link (repeatable)")
    a = ap.parse_args(argv)
    print(f"[link_dataset_figures] {link_figures(a.root, a.name, a.out_dir)} links in {a.out_dir}")


if __name__ == "__main__":
    main()
