"""Summarise what a .glb contains, to check whether it carries rig data.

  python inspect_glb.py path/to/Hugo_Current.glb path/to/Toasty.glb

Run it on a known-good file (Hugo) and the suspect file, then compare.
Standard library only.
"""

import json
import struct
import sys
from pathlib import Path


def load_gltf_json(path: Path) -> dict:
    data = path.read_bytes()
    magic, version, _length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise SystemExit(f"{path.name}: not a binary glTF (.glb)")
    offset = 12
    while offset < len(data):
        chunk_len, chunk_type = struct.unpack_from("<I4s", data, offset)
        offset += 8
        if chunk_type == b"JSON":
            return json.loads(data[offset : offset + chunk_len])
        offset += chunk_len
    raise SystemExit(f"{path.name}: no JSON chunk found")


def keys_of(d) -> list:
    return sorted(d.keys()) if isinstance(d, dict) else []


def summarise(path: Path) -> None:
    g = load_gltf_json(path)
    print("=" * 70)
    print(path)
    print("=" * 70)
    print("asset:", g.get("asset"))
    print("extensionsUsed:", g.get("extensionsUsed", []))
    for k in ("scenes", "nodes", "meshes", "skins", "animations", "materials", "cameras"):
        print(f"{k}: {len(g.get(k, []))}")

    print("\n-- extension payloads (searched everywhere) --")
    found = []

    def walk(obj, where):
        if isinstance(obj, dict):
            ext = obj.get("extensions")
            if isinstance(ext, dict):
                for name, payload in ext.items():
                    found.append((where, name, payload))
            for k, v in obj.items():
                walk(v, f"{where}.{k}")
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{where}[{i}]")

    walk(g, "gltf")
    if not found:
        print("none inside the JSON (data may live in a binary buffer)")
    for where, name, payload in found:
        if name in ("RobotData", "VIZIJ_bundle"):
            size = len(json.dumps(payload))
            print(f"  {name} at {where}: keys={keys_of(payload)} size={size} chars")
    others = sorted({n for _, n, _ in found if n not in ("RobotData", "VIZIJ_bundle")})
    if others:
        print("  other extensions in use:", others)

    print("\n-- extras --")
    print("asset.extras keys:", keys_of(g.get("asset", {}).get("extras")))
    print("top-level extras keys:", keys_of(g.get("extras")))
    print("top-level extensions keys:", keys_of(g.get("extensions")))
    for i, s in enumerate(g.get("scenes", [])):
        print(f"scene[{i}] extras keys:", keys_of(s.get("extras")))

    nodes_with_extras = [
        (i, n.get("name"), keys_of(n.get("extras")))
        for i, n in enumerate(g.get("nodes", []))
        if n.get("extras")
    ]
    print(f"\nnodes with extras: {len(nodes_with_extras)}")
    for i, name, ks in nodes_with_extras[:25]:
        print(f"  node[{i}] {name!r}: {ks}")
    if len(nodes_with_extras) > 25:
        print("  ...")

    print("\n-- morph targets (blendshapes) --")
    for i, m in enumerate(g.get("meshes", [])):
        names = (m.get("extras") or {}).get("targetNames")
        n_targets = max(
            (len(p.get("targets", [])) for p in m.get("primitives", [])), default=0
        )
        if n_targets or names:
            print(f"  mesh[{i}] {m.get('name')!r}: {n_targets} targets, names={names}")

    print("\n-- node names mentioning rig/control-ish words --")
    hits = [
        n.get("name")
        for n in g.get("nodes", [])
        if n.get("name")
        and any(w in n["name"].lower() for w in ("rig", "ctrl", "control", "brow", "jaw", "mouth", "lid"))
    ]
    print(hits[:40] if hits else "none")
    print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    for p in sys.argv[1:]:
        summarise(Path(p))