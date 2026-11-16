"""Batch landmark extraction and robot mapping (Quori, Hugo, ...) for face images."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from extract_features import detect_landmarks, write_overlay
from face_features import calculate_expression_features
from robot_mappings import load_mappings, map_all, write_robot_files

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def process_image(
    image_path: Path,
    output_dir: Path,
    model_path: Path,
    write_overlays: bool,
    mappings: dict,
) -> dict[str, Path]:
    width, height, landmarks, blendshapes = detect_landmarks(image_path, model_path)
    points = [(x, y) for x, y, _ in landmarks]
    features = calculate_expression_features(points, blendshapes).as_dict()
    controls_by_robot = map_all(features, mappings)

    stem = image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    feature_path = output_dir / f"{stem}.features.json"
    feature_path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "image": str(image_path),
                "image_size": {"width": width, "height": height},
                "blendshapes": {k: round(v, 8) for k, v in blendshapes.items()},
                "landmarks": [
                    {"x": round(x, 8), "y": round(y, 8), "z": round(z, 8)}
                    for x, y, z in landmarks
                ],
                "features": features,
                "controls": controls_by_robot,
            },
            indent=2,
        )
        + "\n"
    )
    paths = write_robot_files(stem, feature_path, controls_by_robot, mappings, output_dir)
    if write_overlays:
        write_overlay(image_path, landmarks, output_dir / f"{stem}.landmarks.png")
    return {"features": feature_path, **paths}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).with_name("outputs") / "gen_images_final",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).with_name("models") / "face_landmarker.task",
    )
    parser.add_argument("--robots", nargs="+", help="Subset, e.g. --robots hugo")
    parser.add_argument("--overlay", action="store_true")
    args = parser.parse_args()

    mappings = load_mappings(args.robots)
    image_paths = [
        path
        for source in args.images
        for path in (sorted(source.glob("*")) if source.is_dir() else [source])
        if path.suffix.lower() in IMAGE_SUFFIXES
        and not path.stem.endswith(".landmarks")  # skip our own overlay images
    ]
    if not image_paths:
        raise SystemExit("No supported images found.")
    failed = []
    for image_path in image_paths:
        try:
            paths = process_image(image_path, args.output_dir, args.model, args.overlay, mappings)
        except SystemExit as error:  # e.g. no face detected: skip, keep going
            print(f"{image_path}: SKIPPED ({error})")
            failed.append(image_path)
            continue
        print(f"{image_path}: " + ", ".join(p.name for p in paths.values()))
    if failed:
        print(f"\n{len(failed)} skipped: " + ", ".join(p.name for p in failed))


if __name__ == "__main__":
    main()