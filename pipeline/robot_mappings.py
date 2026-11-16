"""Discover robot mapping files and apply all of them to one feature set.

Drop a `<robot>_mapping.json` into mappings/ (same schema as
quori_mapping.json) and that robot is picked up automatically.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from retarget import map_features

PIPELINE_DIR = Path(__file__).resolve().parent
MAPPINGS_DIR = PIPELINE_DIR / "mappings"
SUFFIX = "_mapping.json"


def load_mappings(robots: list[str] | None = None) -> dict[str, dict[str, Any]]:
    mappings = {
        path.name[: -len(SUFFIX)]: json.loads(path.read_text())
        for path in sorted(MAPPINGS_DIR.glob(f"*{SUFFIX}"))
    }
    if robots:
        missing = [r for r in robots if r not in mappings]
        if missing:
            raise SystemExit(
                f"No mapping file for: {', '.join(missing)}. "
                f"Found: {', '.join(mappings) or 'none'}."
            )
        mappings = {r: mappings[r] for r in robots}
    if not mappings:
        raise SystemExit(f"No *{SUFFIX} files found in {MAPPINGS_DIR}.")
    return mappings


def map_all(
    features: dict[str, float], mappings: dict[str, dict[str, Any]]
) -> dict[str, dict[str, float]]:
    return {robot: map_features(features, m) for robot, m in mappings.items()}


def write_robot_files(
    stem: str,
    source_path: Path,
    controls_by_robot: dict[str, dict[str, float]],
    mappings: dict[str, dict[str, Any]],
    output_dir: Path,
) -> dict[str, Path]:
    paths = {}
    for robot, controls in controls_by_robot.items():
        path = output_dir / f"{stem}.{robot}.json"
        path.write_text(
            json.dumps(
                {
                    "robot": robot,
                    "schema_version": mappings[robot]["schema_version"],
                    "mapping_status": mappings[robot]["status"],
                    "source": str(source_path),
                    "controls": controls,
                },
                indent=2,
            )
            + "\n"
        )
        paths[robot] = path
    return paths
