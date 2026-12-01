"""Generate multiple Stable Diffusion expression images in one model session."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# --------------------------------------------------------------------------
# Prompt settings. Kept at module level so server.py can import and reuse them:
#   from generate_faces import build_prompt, build_negative_prompt, GUIDANCE_SCALE
# --------------------------------------------------------------------------

# The expression comes FIRST: SDXL's text encoders weight early tokens most, and
# each encoder reads only 77 tokens, so anything past that is silently cut off.
PROMPT_TEMPLATE = (
    "{expression}, {intensity}close-up front-facing portrait photograph of one single person, "
    "realistic eyes and lips, natural skin texture, head upright, "
    "entire face and eyebrows visible, even lighting, plain gray background"
)

NEGATIVE_BASE = (
    "two faces, multiple people, second face, duplicate face, merged faces, collage, split image, "
    "cartoon, illustration, profile view, side view, hands, cropped face, tilted head, "
    "airbrushed skin, smooth plastic skin, heavy makeup, beauty retouching"
)
# SDXL drifts toward smiling stock-photo faces, so push against smiles for
# every expression that isn't meant to be happy, and against flatness for happy.
NEGATIVE_NOT_HAPPY = "smiling, grin, laughing, cheerful, pleasant expression"
NEGATIVE_HAPPY = "frowning, sad, neutral expression, serious, blank stare"
NEGATIVE_NEUTRAL = "extreme expression, grimace, strong emotion"

HAPPY_WORDS = ("happy", "joy", "laugh", "grin", "smil", "delight", "ecstatic", "beaming", "cheerful", "glee")
NEUTRAL_WORDS = ("neutral", "blank", "expressionless", "emotionless")

# diffusers' default is 5.0. Higher makes SDXL follow the expression more
# strictly; much above ~10 starts to look oversaturated and plastic.
GUIDANCE_SCALE = 8.0
CLIP_TOKEN_LIMIT = 77


def _has(text: str, words) -> bool:
    t = text.lower()
    return any(w in t for w in words)


def build_prompt(expression: str) -> str:
    neutral = _has(expression, NEUTRAL_WORDS)
    return PROMPT_TEMPLATE.format(
        expression=expression.strip().rstrip(",."),
        intensity="" if neutral else "extreme facial expression, ",
    )


def build_negative_prompt(expression: str, extra: str = "") -> str:
    parts = [NEGATIVE_BASE]
    if _has(expression, NEUTRAL_WORDS):
        parts.append(NEGATIVE_NEUTRAL)
    elif _has(expression, HAPPY_WORDS):
        parts.append(NEGATIVE_HAPPY)
    else:
        parts.append(NEGATIVE_NOT_HAPPY)
    if extra:
        parts.append(extra)
    return ", ".join(parts)


def load_pipeline():
    try:
        import torch
        from diffusers import AutoencoderKL, StableDiffusionXLPipeline
    except ModuleNotFoundError as error:
        if error.name in {"torch", "diffusers"}:
            raise SystemExit(
                "Stable Diffusion dependencies are installed in pipeline/.venv. "
                "Run this command with:\n\n"
                "  pipeline/.venv/bin/python pipeline/generate_faces.py "
                '"expression one" "expression two"\n'
            ) from error
        raise

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.float16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    else:
        device, dtype = "cpu", torch.float32
    print(f"Using device: {device}")

    kwargs = {}
    if dtype == torch.float16:
        kwargs["vae"] = AutoencoderKL.from_pretrained(
            "madebyollin/sdxl-vae-fp16-fix", dtype=dtype
        )
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        dtype=dtype,
        variant="fp16",
        use_safetensors=True,
        **kwargs,
    )
    if device == "cuda":
        if torch.cuda.mem_get_info()[0] / 1e9 < 10:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
    else:
        pipe.to(device)
        pipe.enable_attention_slicing()
    return pipe, torch


def safe_name(expression: str) -> str:
    name = re.sub(r"[^a-z0-9]+", "_", expression.lower()).strip("_")
    return name or "expression"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "expressions",
        nargs="*",
        help="Expression prompts to generate, processed in order.",
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="Text file with one expression prompt per line.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).with_name("outputs") / "gen_images",
    )
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--height", type=int, default=1024)
    parser.add_argument(
        "--guidance",
        type=float,
        default=GUIDANCE_SCALE,
        help="Classifier-free guidance scale (diffusers default is 5.0).",
    )
    parser.add_argument(
        "--negative",
        default="",
        help="Extra terms to add to every negative prompt.",
    )
    args = parser.parse_args()

    expressions = list(args.expressions)
    if args.file:
        expressions.extend(
            line.strip()
            for line in args.file.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    if not expressions:
        parser.error("Provide expressions or --file expressions.txt.")
    if args.steps < 1 or args.width < 1 or args.height < 1:
        parser.error("--steps, --width, and --height must be positive.")

    pipe, torch = load_pipeline()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index, expression in enumerate(expressions):
        prompt = build_prompt(expression)
        negative_prompt = build_negative_prompt(expression, args.negative)
        n_tokens = len(pipe.tokenizer(prompt).input_ids)
        if n_tokens > CLIP_TOKEN_LIMIT:
            print(
                f"  WARNING: prompt is {n_tokens} tokens; SDXL only reads the first "
                f"{CLIP_TOKEN_LIMIT}, so the end is ignored. Shorten the expression.",
                flush=True,
            )
        print(f"[{index + 1}/{len(expressions)}] Generating: {expression}", flush=True)
        result = pipe(
            prompt,
            negative_prompt=negative_prompt,
            width=args.width,
            height=args.height,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            generator=torch.Generator("cpu").manual_seed(args.seed + index),
        )
        output_path = args.output_dir / f"{safe_name(expression)}.png"
        result.images[0].save(output_path)
        print(f"  Saved: {output_path}", flush=True)


if __name__ == "__main__":
    main()