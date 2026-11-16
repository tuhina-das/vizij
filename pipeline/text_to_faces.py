"""One command: text expression -> generated face -> landmarks -> Quori + Hugo controls.

  pipeline/.venv/bin/python pipeline/text_to_faces.py "smug" "terrified"
  pipeline/.venv/bin/python pipeline/text_to_faces.py --file expressions.txt --overlay
"""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_faces import load_pipeline, safe_name
from process_faces import process_image
from robot_mappings import load_mappings

NEGATIVE = "cartoon, profile view, side view, hands, cropped face, tilted head"


def build_prompt(expression: str) -> str:
    return (
        f"Realistic close-up portrait of an adult with a {expression} expression, "
        "natural facial anatomy, realistic eyes and lips, natural skin texture, "
        "facing directly toward the camera, head upright, "
        "entire face and eyebrows visible, soft even lighting, plain gray background"
    )


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expressions", nargs="*")
    parser.add_argument("--file", type=Path, help="One expression per line, # for comments")
    parser.add_argument("--robots", nargs="+", help="Default: every *_mapping.json found")
    parser.add_argument("--output-dir", type=Path, default=here / "outputs" / "gen_images_final")
    parser.add_argument("--model", type=Path, default=here / "models" / "face_landmarker.task")
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--overlay", action="store_true")
    parser.add_argument("--retries", type=int, default=2, help="New-seed retries if no face is found")
    args = parser.parse_args()

    expressions = list(args.expressions)
    if args.file:
        expressions += [
            l.strip()
            for l in args.file.read_text().splitlines()
            if l.strip() and not l.lstrip().startswith("#")
        ]
    if not expressions:
        parser.error("Provide expressions or --file.")

    mappings = load_mappings(args.robots)  # fail fast before loading SDXL
    print(f"Robots: {', '.join(mappings)}")
    pipe, torch = load_pipeline()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for i, expression in enumerate(expressions):
        print(f"[{i + 1}/{len(expressions)}] {expression}", flush=True)
        image_path = args.output_dir / f"{safe_name(expression)}.png"
        paths = None
        for attempt in range(args.retries + 1):
            seed = args.seed + i + attempt * 1000
            image = pipe(
                build_prompt(expression),
                negative_prompt=NEGATIVE,
                width=1024,
                height=1024,
                num_inference_steps=args.steps,
                generator=torch.Generator("cpu").manual_seed(seed),
            ).images[0]
            image.save(image_path)
            try:
                paths = process_image(image_path, args.output_dir, args.model, args.overlay, mappings)
                break
            except SystemExit as e:  # no face detected: retry with a new seed
                print(f"  attempt {attempt + 1}/{args.retries + 1}: {e}")
        if paths is None:
            print("  gave up on this expression")
            continue
        for name, path in paths.items():
            print(f"  {name}: {path}")

if __name__ == "__main__":
    main()