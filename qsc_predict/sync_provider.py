"""Keep a private qlib provider in sync with the official price dataset.

The daily qlib update replaces ``~/.qlib/qlib_data/cn_data`` atomically, which throws
away every custom field bin (``circ_mv``, ``pe_ttm``, ...) dumped into it.  This script
mirrors calendars / instruments / price bins into a separate provider directory using
hard links (falling back to a copy), so the price side keeps following the official
dataset while the custom bins, dumped into the mirror, survive.

Nothing in the destination is ever deleted: a symbol that disappeared from the source
keeps its directory (and its custom bins).  Re-run it after every qlib data update,
then re-run the factor dump with ``--qlib-dir`` pointing at the mirror.

Usage::

    python qsc_predict/sync_provider.py                # sync to ~/.qlib/qlib_data/cn_data_fin
    python qsc_predict/sync_provider.py --force        # relink everything
    python qsc_predict/sync_provider.py --copy         # copy instead of hard-link
    python qsc_predict/AkShareObtainFinacialData.py dump \
        --qlib-dir ~/.qlib/qlib_data/cn_data_fin
"""

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path

DEFAULT_SRC = Path("~/.qlib/qlib_data/cn_data").expanduser()
DEFAULT_DST = Path("~/.qlib/qlib_data/cn_data_fin").expanduser()

logger = logging.getLogger("qsc_predict.sync_provider")


def _up_to_date(src: Path, dst: Path) -> bool:
    """True when ``dst`` already mirrors ``src`` (same inode, or same size and not older)."""
    if not dst.exists():
        return False
    try:
        if os.path.samefile(src, dst):
            return True
        a, b = src.stat(), dst.stat()
    except OSError:
        return False
    return a.st_size == b.st_size and int(a.st_mtime) <= int(b.st_mtime)


def _place(src: Path, dst: Path, copy: bool) -> str:
    """Hard-link (or copy) ``src`` to ``dst``, replacing an existing different file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy2(src, dst)
        return "copied"
    try:
        os.link(src, dst)
        return "linked"
    except OSError:  # different volume / filesystem without hard links
        shutil.copy2(src, dst)
        return "copied"


def sync(src: Path, dst: Path, copy: bool = False, force: bool = False) -> dict:
    """Mirror ``src`` into ``dst``; never removes anything from ``dst``."""
    if not (src / "calendars").is_dir() or not (src / "features").is_dir():
        raise RuntimeError(f"{src} does not look like a qlib provider (calendars/features missing)")
    if dst.exists() and src.resolve() == dst.resolve():
        raise ValueError("src and dst must be different directories")

    stats = {"linked": 0, "copied": 0, "skipped": 0}
    targets = list((src / "calendars").rglob("*"))
    targets += list((src / "instruments").rglob("*"))
    targets += list((src / "features").rglob("*.bin"))
    files = [p for p in targets if p.is_file()]

    for path in files:
        target = dst / path.relative_to(src)
        if not force and _up_to_date(path, target):
            stats["skipped"] += 1
            continue
        stats[_place(path, target, copy)] += 1

    for name in ("calendars", "instruments", "features"):
        if not (dst / name).is_dir():
            raise RuntimeError(f"sync incomplete: {dst / name} was not created")
    logger.info(
        "sync %s -> %s: %d linked, %d copied, %d unchanged (%d source files)",
        src,
        dst,
        stats["linked"],
        stats["copied"],
        stats["skipped"],
        len(files),
    )
    return stats


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Mirror a qlib provider, keeping custom field bins alive")
    parser.add_argument("--src", default=str(DEFAULT_SRC), help="official price dataset (read only)")
    parser.add_argument("--dst", default=str(DEFAULT_DST), help="private provider that also holds custom bins")
    parser.add_argument("--copy", action="store_true", help="copy files instead of hard-linking them")
    parser.add_argument("--force", action="store_true", help="re-link every file, ignoring timestamps")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        sync(Path(args.src).expanduser(), Path(args.dst).expanduser(), copy=args.copy, force=args.force)
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
