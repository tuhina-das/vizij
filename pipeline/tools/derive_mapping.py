"""Derive a provisional robot mapping from quori_mapping.json by swapping the face prefix.

  pipeline/.venv/bin/python pipeline/derive_mapping.py hugo hugo_latest_blender_export
  pipeline/.venv/bin/python pipeline/derive_mapping.py hugo hugo_latest_blender_export --known-ids ids.txt

Reports which targets are confirmed to exist on the new face. Confirmed ids come
from KNOWN_IDS below plus an optional --known-ids file (one id per line, e.g.
the pose-key list logged from FaceApp). Unconfirmed targets are kept, not dropped,
because a pose only lists the controls it happens to set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

SOURCE_FACE = "quori_latest"

# Control ids seen in Hugo's "Concerned" pose (path with "/" joined as "_").
KNOWN_IDS = {
    "brow_lbrow_inlr_value", "brow_lbrow_midud_value", "brow_lbrow_outud_value",
    "brow_rbrow_inlr_value", "brow_rbrow_midud_value", "brow_rbrow_outud_value",
    "propsrig_mouth_rtsneer_value", "propsrig_mouth_sideud_value",
    "propsrig_rblid_lidcurve_value", "propsrig_rblid_translation_y",
    "propsrig_rtlid_lidcurve_value", "propsrig_rtlid_translation_y",
}


def to_id(path: str) -> str:
    return path.split("/", 2)[2].replace("/", "_")


def main() -> None:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("robot")
    p.add_argument("face_id")
    p.add_argument("--source", type=Path, default=here / "quori_mapping.json")
    p.add_argument("--known-ids", type=Path)
    p.add_argument("--force", action="store_true")
    p.add_argument(
        "--drop-unconfirmed",
        action="store_true",
        help="Remove targets not in the known ids (use once --known-ids is the full list).",
    )
    args = p.parse_args()

    out = here / f"{args.robot}_mapping.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{out.name} exists. Use --force to overwrite.")

    known = set(KNOWN_IDS)
    if args.known_ids:
        known |= {l.strip() for l in args.known_ids.read_text().splitlines() if l.strip()}

    src = json.loads(args.source.read_text())
    swap = lambda path: path.replace(f"rig/{SOURCE_FACE}/", f"rig/{args.face_id}/", 1)
    mapping = {
        "schema_version": src["schema_version"],
        "status": "provisional-derived-from-quori",
        "description": (
            f"Derived from quori_mapping.json with face prefix swapped to {args.face_id}. "
            "Ranges and scales are Quori's; calibrate against Hugo."
        ),
        "ranges": {swap(k): v for k, v in src["ranges"].items()},
        "targets": {swap(k): v for k, v in src["targets"].items()},
    }
    confirmed = [t for t in mapping["targets"] if to_id(t) in known]
    unconfirmed = [t for t in mapping["targets"] if to_id(t) not in known]
    if args.drop_unconfirmed:
        for t in unconfirmed:
            mapping["targets"].pop(t)
            mapping["ranges"].pop(t, None)
    out.write_text(json.dumps(mapping, indent=2) + "\n")
    print(f"Wrote {out}")
    print(f"Confirmed on {args.robot} ({len(confirmed)}):")
    for t in confirmed:
        print("  +", t)
    print(f"Unconfirmed ({len(unconfirmed)}){' - dropped' if args.drop_unconfirmed else ''}:")
    for t in unconfirmed:
        print("  ?", t)


if __name__ == "__main__":
    main()