"""Pull the face id and control ids out of a Vizij GLB's embedded bundle.

  python pipeline/extract_bundle_ids.py path/to/Toasty_Current.glb
  python pipeline/extract_bundle_ids.py path/to/Toasty_Current.glb --out toasty_ids.txt

Finds the VIZIJ_bundle extension, prints its metadata, then collects every
"rig/<face_id>/<path>" string found in its poses, graphs and animations.
Control ids are written in the form derive_mapping.py expects (path after the
face id, "/" replaced by "_"), one per line.

Caveat: a pose only lists the controls it happens to set, so this is the union
of what the bundle mentions, which may be a subset of the rig's controls.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# Reuse the GLB reader from inspect_glb.py (same folder).
from inspect_glb import load_gltf_json

RIG_PATH = re.compile(r"^rig/([^/]+)/(.+)$")


def find_bundle(g: dict):
    for node in g.get("nodes", []):
        ext = (node.get("extensions") or {}).get("VIZIJ_bundle")
        if ext:
            return ext
    return None


def collect(obj, out: set) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and RIG_PATH.match(k):
                out.add(k)
            collect(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect(v, out)
    elif isinstance(obj, str) and RIG_PATH.match(obj):
        out.add(obj)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("glb", type=Path)
    p.add_argument("--out", type=Path, help="write control ids here (one per line)")
    p.add_argument(
        "--paths-out",
        type=Path,
        help="write the full original rig/<id>/... paths here (one per line)",
    )
    args = p.parse_args()

    bundle = find_bundle(load_gltf_json(args.glb))
    if bundle is None:
        raise SystemExit("No VIZIJ_bundle found in this GLB.")

    print("bundle keys:", sorted(bundle.keys()))
    print("version:", bundle.get("version"), "| exportedAt:", bundle.get("exportedAt"))
    meta = bundle.get("metadata")
    print("metadata:", json.dumps(meta, indent=2)[:1500] if meta is not None else None)
    for k in ("poses", "graphs", "animations"):
        v = bundle.get(k)
        size = len(v) if hasattr(v, "__len__") else "?"
        print(f"{k}: {type(v).__name__}, {size} entries")

    paths: set = set()
    collect(bundle, paths)
    by_face = defaultdict(list)
    for path in sorted(paths):
        m = RIG_PATH.match(path)
        by_face[m.group(1)].append(m.group(2))

    print("\nface ids found in rig/<id>/ paths:")
    for face, rest in by_face.items():
        print(f"  {face}: {len(rest)} paths")

    ids = sorted({rest.replace("/", "_") for rests in by_face.values() for rest in rests})
    print(f"\n{len(ids)} unique control ids (first 40):")
    for i in ids[:40]:
        print("  ", i)
    if len(ids) > 40:
        print("   ...")

    if args.out:
        args.out.write_text("\n".join(ids) + "\n")
        print(f"\nWrote {args.out}")
    if args.paths_out:
        args.paths_out.write_text("\n".join(sorted(paths)) + "\n")
        print(f"Wrote {args.paths_out}")


if __name__ == "__main__":
    main()
