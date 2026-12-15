"""Check the downloaded dataset."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.io import eeg_path, read_participants  # noqa: E402
from src.utils import get_path, load_config, setup_logging  # noqa: E402


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg = load_config()
    log = setup_logging("00_check_data", cfg)
    raw_dir = get_path(cfg, "raw")

    log.info("Dataset dir: %s", raw_dir)
    top = sorted(p.name for p in raw_dir.iterdir())
    log.info("Top-level entries (%d): %s", len(top), [t for t in top if not t.startswith("sub-")])
    desc = raw_dir / "dataset_description.json"
    if desc.exists():
        d = json.loads(desc.read_text(encoding="utf-8"))
        log.info("dataset_description: Name=%s | BIDSVersion=%s | License=%s",
                 d.get("Name"), d.get("BIDSVersion"), d.get("License"))

    parts = read_participants(raw_dir, cfg)
    log.info("participants.tsv rows: %d (expected %d)", len(parts), cfg["dataset"]["n_expected"])
    log.info("Group counts: %s", parts["group"].value_counts().reindex(cfg["dataset"]["group_order"]).to_dict())

    ok = True
    for src in ("raw", "deriv"):
        sizes, missing = [], []
        for pid in parts["participant_id"]:
            p = eeg_path(raw_dir, pid, src)
            if p.exists():
                sizes.append(p.stat().st_size)
            else:
                missing.append(pid)
        tot = sum(sizes) / 1e9
        log.info("[%s] .set files found: %d / %d, total %.2f GB, per file %.1f-%.1f MB",
                 src, len(sizes), len(parts), tot, min(sizes) / 1e6, max(sizes) / 1e6)
        if missing:
            ok = False
            log.error("[%s] missing: %s", src, missing)
        sample = eeg_path(raw_dir, parts["participant_id"].iloc[0], src).parent
        log.info("[%s] files in %s: %s", src, sample.relative_to(raw_dir), sorted(f.name for f in sample.iterdir()))

    exp = cfg["dataset"]["n_per_group"]
    got = parts["group"].value_counts().to_dict()
    if any(got.get(g) != n for g, n in exp.items()) or len(parts) != cfg["dataset"]["n_expected"]:
        ok = False
        log.error("Group counts %s differ from expected %s", got, exp)
    log.info("CHECK %s", "PASSED" if ok else "FAILED")


if __name__ == "__main__":
    main()
