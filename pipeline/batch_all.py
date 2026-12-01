"""One command: generate faces for 36 expression prompts and render them on the robots.

  python pipeline/batch_all.py

What it does:
  1. Starts the Face Studio server (pipeline/.venv) if it isn't already running.
  2. Generates an SDXL face + landmarks for each of 12 expressions x 3 prompts
     (36 faces) and saves the hugo/quori control files (72 JSONs).
  3. Renders each control file on its robot in a headless browser and saves a
     screenshot (36 prompts x 2 robots = 72 images).

Output, per prompt, in batch_out/NN_expression_k/:
  sdxl.png  landmarks.png  hugo.json  quori.json  hugo.png  quori.png  result.json

It is resumable: anything already finished is skipped (--force redoes it).

Requirements for the render step (not needed with --skip-render):
  pip install playwright && playwright install chromium
  and the front end running. Either start it yourself, or let this do it:
  python pipeline/batch_all.py --app-cmd "npm run dev" --app-cwd apps/vizij-authoring

Common options:
  --only happy angry         just those expressions
  --robots hugo quori toasty add robots
  --seed 3                   different starting seed
  --tries 3                  seeds tried per prompt; the best expression match is kept (1 = off)
  --skip-render              only generate faces and control files
  --skip-generate            only render what is already in batch_out/
  --app-url http://localhost:5173   where the front end is served
  --headed                   show the browser while rendering
"""

from __future__ import annotations

import argparse
import atexit
import json
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROMPTS = [
    ("Happy", [
        "extreme joyful laughter, mouth wide open showing teeth, cheeks pushed high, eyes crinkled into narrow happy crescents, eyebrows raised",
        "huge beaming grin, lip corners pulled far up and back, teeth showing, deep smile lines, cheeks bunched under the eyes",
        "ecstatic delight, wide open-mouth smile, eyebrows lifted high, eyes bright and wide",
    ]),
    ("Sad", [
        "deeply sad, inner ends of the eyebrows pulled sharply upward, mouth corners pulled strongly downward, lower lip pushed up and trembling, eyes glistening",
        "heartbroken crying, eyes squeezed, brows knotted upward in the middle, mouth open and pulled down at the corners, tears on the cheeks",
        "sorrowful pout, chin crumpled, lower lip pushed far out, downturned mouth, drooping eyelids, brows slanted up toward the center",
    ]),
    ("Concerned", [
        "visibly worried, eyebrows raised and drawn together with a deeply wrinkled forehead, eyes wide, lips pressed together with the corners slightly down",
        "anxious concern, brows pinched upward in the middle, tense furrowed forehead, mouth slightly open",
        "fretful worry, one brow higher than the other, creased forehead, lips pursed to one side, intense worried eyes",
    ]),
    ("Sleepy", [
        "extremely sleepy, eyelids drooping almost fully closed, brows relaxed and low, slack mouth slightly open",
        "huge yawn, mouth stretched wide open, eyes squeezed shut, nose scrunched, cheeks pushed up",
        "exhausted and drowsy, heavy half-closed eyelids, tired eyes, mouth slightly parted, face slack and relaxed",
    ]),
    ("Surprise", [
        "shocked, eyebrows raised extremely high with a wrinkled forehead, eyes wide open showing white above the iris, jaw dropped, mouth open in a round O",
        "astonished gasp, mouth wide open, eyebrows arched high, eyes bulging wide, deep forehead lines",
        "startled, jaw dropped open, wide round eyes, eyebrows lifted, lips forming a small O",
    ]),
    ("Neutral", [
        "mouth gently closed, eyes open looking straight ahead, eyebrows level, no expression",
        "calm blank expression, lips softly closed, relaxed forehead, even eyebrows, steady gaze",
        "passive expressionless face, mouth closed, eyelids relaxed, symmetrical features",
    ]),
    ("Angry", [
        "furious, eyebrows pulled sharply down and together with deep vertical lines between them, glaring eyes, nostrils flared, lips pressed into a hard line",
        "enraged snarl, upper lip raised baring clenched teeth, brows slammed down, deep lines beside the nose, intense glare",
        "screaming with rage, mouth wide open, brows lowered and furrowed, eyes narrowed and glaring",
    ]),
    ("Jealous", [
        "bitterly jealous side-eye, eyes narrowed and looking sideways, one eyebrow raised, lips pursed tight, nostrils slightly flared",
        "envious resentment, brows lowered, eyes narrowed in a suspicious stare, mouth pressed thin and pulled to one side",
        "sulking jealousy, one lip corner raised in a sneer, eyebrows tense and lowered, glaring sideways",
    ]),
    ("Embarrassed", [
        "mortified embarrassment, eyes half shut and averted, brows raised and pinched in the middle, lips pressed together and pulled to one side, face flushed red, wincing",
        "cringing in embarrassment, chin tucked, eyes looking away and downward, eyebrows raised, lips tightly pressed with the corners pulled down, bright red blush across the cheeks",
        "awkward and sheepish, nose scrunched, brows raised worriedly, mouth pulled into a tight grimace, flushed cheeks, eyes avoiding the camera",
    ]),
    ("Disgusted", [
        "intense disgust, nose wrinkled and scrunched up, upper lip curled high exposing the top teeth, eyes squinting, brows lowered",
        "revolted grimace, mouth pulled down at the corners, tongue slightly out, nose crinkled, eyes tightly squinted",
        "repulsed, upper lip raised in a sneer, deep lines beside the nose, cheeks pushed up, brows drawn down",
    ]),
    ("Confused", [
        "baffled, one eyebrow raised high and the other lowered, eyes squinting, mouth twisted to one side",
        "puzzled, brows furrowed in the middle, mouth slightly open, eyes narrowed in doubt, lips pursed",
        "perplexed, uneven eyebrows, wrinkled forehead, lips pushed to one side, squinting eyes",
    ]),
    ("Frightened", [
        "terrified, eyes stretched wide open with white showing all around the iris, eyebrows raised and pulled together, mouth open with the lips stretched back",
        "screaming in fear, mouth stretched wide open, wide panicked eyes, brows high and pinched together, tense neck",
        "fearful and cowering, eyes wide, brows raised and drawn together, lips pulled back and trembling, pale face",
    ]),
]

# The server wraps every expression in its own portrait template (see
# generate_faces.py), so only the description plus a subject is sent here.
# Varying the subject gives three different faces per expression.
SUBJECTS = ["young woman", "middle-aged man", "older woman"]


def build_prompt(expression: str, k: int, desc: str) -> str:
    # "one" + "alone" pushes SDXL away from the two-faces-pressed-together
    # compositions that close-up expression prompts tend to produce.
    return f"one {SUBJECTS[(k - 1) % len(SUBJECTS)]} alone, {desc}"


# What each expression should look like in the pipeline's own features.
# (want, avoid): feature -> weight. A face's score is sum(want) - sum(avoid), so
# only the ranking between candidates matters. Edit these to taste.
# Derived features: brow_raise, eye_open, eye_closed.
PROFILES = {
    "Happy": ({"smile": 1.0, "mouth_open": 0.3}, {"frown": 1.0, "disgust": 0.5, "fear": 0.5}),
    "Sad": ({"frown": 1.0, "brow_inner_pull": 0.5}, {"smile": 1.5, "mouth_open": 0.5, "surprise": 0.5}),
    "Concerned": ({"brow_inner_pull": 0.8, "brow_raise": 0.5, "frown": 0.5}, {"smile": 1.5, "mouth_open": 0.5}),
    "Sleepy": ({"eye_closed": 1.5}, {"smile": 1.0, "surprise": 1.0, "brow_raise": 0.5}),
    "Surprise": ({"surprise": 1.0, "mouth_open": 0.7, "brow_raise": 0.7, "eye_open": 0.3}, {"frown": 1.0, "smile": 0.5}),
    "Neutral": ({}, {"smile": 1.0, "frown": 1.0, "surprise": 1.0, "fear": 1.0, "disgust": 1.0, "mouth_open": 1.0, "brow_inner_pull": 1.0}),
    "Angry": ({"brow_inner_pull": 1.0, "frown": 0.7}, {"smile": 1.5, "surprise": 0.5, "brow_raise": 1.0}),
    "Jealous": ({"frown": 0.5, "disgust": 0.5, "brow_inner_pull": 0.4}, {"smile": 1.5, "mouth_open": 0.7, "surprise": 0.5}),
    "Embarrassed": ({"brow_raise": 0.6, "brow_inner_pull": 0.4, "frown": 0.4}, {"smile": 1.5, "mouth_open": 0.5}),
    "Disgusted": ({"disgust": 1.0, "frown": 0.5}, {"smile": 1.5, "surprise": 0.5}),
    "Confused": ({"brow_raise": 0.5, "frown": 0.3, "brow_inner_pull": 0.2}, {"smile": 1.2, "mouth_open": 0.5}),
    "Frightened": ({"fear": 1.0, "surprise": 0.6, "brow_raise": 0.5, "eye_open": 0.3}, {"smile": 1.5}),
}


def score_features(expression: str, f: dict) -> float:
    def g(name: str) -> float:
        return float(f.get(name) or 0.0)

    derived = {
        "brow_raise": (g("left_brow_raise") + g("right_brow_raise")) / 2,
        "eye_open": (g("left_eye_openness") + g("right_eye_openness")) / 2,
    }
    derived["eye_closed"] = 1.0 - derived["eye_open"]

    def val(name: str) -> float:
        return derived[name] if name in derived else g(name)

    want, avoid = PROFILES.get(expression, ({}, {}))
    return sum(w * val(k) for k, w in want.items()) - sum(w * val(k) for k, w in avoid.items())


HERE = Path(__file__).resolve().parent

# Counts faces with MediaPipe's face detector, run inside pipeline/.venv (where
# mediapipe lives) so this script works from any python. Prints one integer.
_FACE_COUNT_SCRIPT = (
    "import sys, mediapipe as mp, numpy as np;"
    "from PIL import Image;"
    "img = np.array(Image.open(sys.argv[1]).convert('RGB'));"
    "d = mp.solutions.face_detection.FaceDetection(model_selection=1, min_detection_confidence=0.4);"
    "r = d.process(img);"
    "print(len(r.detections or []))"
)
_face_check_warned = False


def count_faces(image_path: Path) -> int | None:
    """Number of faces in the image, or None if the check can't run."""
    global _face_check_warned
    py = HERE / ".venv" / "bin" / "python"
    try:
        out = subprocess.run(
            [str(py), "-c", _FACE_COUNT_SCRIPT, str(image_path)],
            capture_output=True, text=True, timeout=120, check=True,
        ).stdout.strip().splitlines()
        return int(out[-1])
    except Exception as e:  # missing venv, old/new mediapipe without solutions, etc.
        if not _face_check_warned:
            print(f"      WARNING: face-count check unavailable ({type(e).__name__}); "
                  "second faces will NOT be filtered out.")
            _face_check_warned = True
        return None


_started: list[subprocess.Popen] = []


def _cleanup() -> None:
    for proc in _started:
        if proc.poll() is None:
            proc.terminate()


atexit.register(_cleanup)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def http_json(url: str, payload: dict | None = None, timeout: float = 30) -> dict:
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def reachable(url: str) -> bool:
    try:
        urllib.request.urlopen(url, timeout=3).close()
        return True
    except urllib.error.HTTPError:
        return True  # got an HTTP response, so something is listening
    except Exception:
        return False


def wait_until(url: str, seconds: float) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if reachable(url):
            return True
        time.sleep(1)
    return False


def asset_url(api: str, path: str) -> str:
    if re.match(r"^https?:", path):
        return path
    return f"{api}{'' if path.startswith('/') else '/'}{path}"


def download(url: str, dest: Path) -> None:
    with urllib.request.urlopen(url, timeout=60) as resp:
        dest.write_bytes(resp.read())


# ---------------------------------------------------------------- generation

def ensure_server(args, here: Path) -> None:
    status_url = f"{args.api}/api/status"
    if reachable(status_url):
        return
    if args.no_start_server:
        sys.exit(f"Server not reachable at {args.api}. Start pipeline/server.py or drop --no-start-server.")
    py = here / ".venv" / "bin" / "python"
    server = here / "server.py"
    if not py.exists() or not server.exists():
        sys.exit(f"Server not running, and can't start it ({py} or {server} is missing).")
    args.out.mkdir(parents=True, exist_ok=True)
    log_path = args.out / "server.log"
    print(f"Starting the server (log: {log_path}) ...")
    log = open(log_path, "w")
    proc = subprocess.Popen([str(py), str(server)], cwd=here.parent, stdout=log, stderr=subprocess.STDOUT)
    _started.append(proc)
    if not wait_until(status_url, 180):
        sys.exit(f"Server did not come up within 3 minutes. See {log_path}.")


def run_job(api: str, expression: str, seed: int, timeout: float) -> dict:
    job_id = http_json(f"{api}/api/jobs", {"expression": expression, "seed": seed})["id"]
    start = time.time()
    last = ""
    while True:
        if time.time() - start > timeout:
            raise TimeoutError(f"job {job_id} took longer than {timeout:.0f}s")
        j = http_json(f"{api}/api/jobs/{job_id}")
        stage = f"{j.get('stage', '')} {round(j.get('progress', 0) * 100)}%"
        if stage != last:
            print(f"      {stage}", flush=True)
            last = stage
        if j["status"] == "done" and j.get("result"):
            return j["result"]
        if j["status"] == "error":
            raise RuntimeError(j.get("error") or "server reported an error")
        time.sleep(0.5)


def best_of(args, expression: str, prompt: str):
    """Generate --tries faces (seeds seed, seed+1, ...) and keep the best match."""
    tried = []
    best = None
    for t in range(args.tries):
        seed = args.seed + t
        if args.tries > 1:
            print(f"      try {t + 1}/{args.tries} (seed {seed})")
        result = run_job(args.api, prompt, seed, args.timeout)
        score = score_features(expression, result.get("features") or {})
        faces = None
        if not args.no_face_check:
            tmp = args.out / "_face_check.png"
            args.out.mkdir(parents=True, exist_ok=True)
            download(asset_url(args.api, result["image"]), tmp)
            faces = count_faces(tmp)
            if faces is not None and faces != 1:
                print(f"      seed {seed}: {faces} faces detected -> rejected")
                score -= 1000  # only chosen if every try has the same problem
        tried.append({"seed": seed, "score": round(score, 3), "faces": faces})
        if best is None or score > best[0]:
            best = (score, result)
    if args.tries > 1:
        print(f"      kept seed {best[1].get('seed')} (score {best[0]:.2f})")
    return best[1], tried


def generate(args, here: Path) -> list[str]:
    ensure_server(args, here)
    status = http_json(f"{args.api}/api/status")
    if status.get("model") == "error":
        sys.exit(f"Server model error: {status.get('error')}")

    only = {slug(x) for x in args.only} if args.only else None
    jobs = []
    for gi, (expression, prompts) in enumerate(PROMPTS, start=1):
        if only and slug(expression) not in only:
            continue
        for k, prompt in enumerate(prompts, start=1):
            jobs.append((expression, k, build_prompt(expression, k, prompt), args.out / f"{gi:02d}_{slug(expression)}_{k}"))

    print(f"\nGenerating {len(jobs)} prompts (robots: {', '.join(args.robots)}, seed {args.seed})")
    failures = []
    for n, (expression, k, prompt, folder) in enumerate(jobs, start=1):
        needed = ["sdxl.png", "landmarks.png", "result.json"] + [f"{r}.json" for r in args.robots]
        print(f"[{n}/{len(jobs)}] {folder.name}: {prompt}")
        if not args.force and all((folder / f).exists() for f in needed):
            print("      already complete, skipping")
            continue
        try:
            result, tried = best_of(args, expression, prompt)
            folder.mkdir(parents=True, exist_ok=True)
            download(asset_url(args.api, result["image"]), folder / "sdxl.png")
            download(asset_url(args.api, result["overlay"]), folder / "landmarks.png")
            for robot in args.robots:
                doc = result.get("robots", {}).get(robot)
                if doc is None:
                    print(f"      WARNING: no {robot} mapping in the server's result")
                    continue
                (folder / f"{robot}.json").write_text(json.dumps(doc, indent=2) + "\n")
            (folder / "result.json").write_text(json.dumps({
                "expression": expression, "variant": k, "prompt": prompt,
                "seed": result.get("seed"), "candidates": tried, "features": result.get("features"),
                "blendshapes": result.get("blendshapes"),
            }, indent=2) + "\n")
        except Exception as e:
            print(f"      FAILED: {e}")
            failures.append(f"{folder.name}: {e}")
    return failures


# ----------------------------------------------------------------- rendering

def ensure_app(args) -> None:
    if reachable(args.app_url):
        return
    if not args.app_cmd:
        sys.exit(
            f"Front end not reachable at {args.app_url}.\n"
            "Start it yourself, or pass --app-cmd \"npm run dev\" --app-cwd <app folder>, "
            "or use --skip-render."
        )
    print(f"Starting the front end: {args.app_cmd}")
    log = open(args.out / "app.log", "w")
    proc = subprocess.Popen(
        shlex.split(args.app_cmd), cwd=args.app_cwd, stdout=log, stderr=subprocess.STDOUT
    )
    _started.append(proc)
    if not wait_until(args.app_url, 120):
        sys.exit(f"Front end did not come up at {args.app_url}. See {args.out / 'app.log'}.")


def switch_rig(page, rig: str) -> None:
    page.locator("aside.sp .tabs").first.get_by_role("button", name=rig, exact=True).click()
    page.wait_for_timeout(1500)  # let the runtime remount before looking for the canvas
    page.wait_for_selector(".canvas-wrapper", timeout=90_000)
    page.wait_for_timeout(1500)  # runtime ready + neutral pose staged


def render(args) -> list[str]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        sys.exit(
            "Rendering needs Playwright:\n  pip install playwright && playwright install chromium\n"
            "Generation is finished and saved; rerun with --skip-generate once it's installed."
        )
    ensure_app(args)
    folders = sorted(d for d in args.out.iterdir() if d.is_dir())
    failed, rendered = [], 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=not args.headed,
            args=["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"],
        )
        page = browser.new_page(viewport={"width": args.width, "height": args.height})
        page.on("pageerror", lambda e: print(f"   page error: {e}"))
        page.goto(args.app_url)
        for rig in args.robots:
            todo = [
                (d, d / f"{rig}.json") for d in folders
                if (d / f"{rig}.json").exists() and (args.force or not (d / f"{rig}.png").exists())
            ]
            if not todo:
                print(f"\n{rig}: nothing to render")
                continue
            print(f"\nRendering {len(todo)} {rig} images")
            switch_rig(page, rig)
            for d, json_file in todo:
                page.locator("input[type=file]").set_input_files(str(json_file))
                page.wait_for_timeout(args.settle_ms)
                status = (page.locator("details:has(input[type=file]) .chip").first.text_content() or "").strip()
                if not status.startswith("Applied"):
                    print(f"   {d.name}/{rig}: FAILED to apply ({status or 'no status'})")
                    failed.append(f"{d.name}/{rig}")
                    continue
                canvas = page.locator(".canvas-wrapper")
                box = canvas.bounding_box()
                if box:  # park the mouse at the centre so gaze tracking is neutral
                    page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
                    page.wait_for_timeout(200)
                canvas.screenshot(path=str(d / f"{rig}.png"))
                rendered += 1
                print(f"   {d.name}/{rig}.png")
        browser.close()
    print(f"\nRendered {rendered} images.")
    return [f"render {x}" for x in failed]


def main() -> None:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--api", default="http://localhost:8000")
    p.add_argument("--app-url", default="http://localhost:5173")
    p.add_argument("--app-cmd", help='command that starts the front end, e.g. "npm run dev"')
    p.add_argument("--app-cwd", type=Path, default=None, help="folder to run --app-cmd in")
    p.add_argument("--out", type=Path, default=Path("batch_out"))
    p.add_argument("--robots", nargs="+", default=["hugo", "quori"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-face-check", action="store_true", help="don't reject images with more than one face")
    p.add_argument("--tries", type=int, default=3, help="seeds tried per prompt; the best match is kept (1 = off)")
    p.add_argument("--only", nargs="+", help="only these expressions")
    p.add_argument("--timeout", type=float, default=1800, help="seconds allowed per face")
    p.add_argument("--force", action="store_true", help="redo finished work")
    p.add_argument("--skip-generate", action="store_true")
    p.add_argument("--skip-render", action="store_true")
    p.add_argument("--no-start-server", action="store_true")
    p.add_argument("--headed", action="store_true", help="show the browser while rendering")
    p.add_argument("--width", type=int, default=1400)
    p.add_argument("--height", type=int, default=900)
    p.add_argument("--settle-ms", type=int, default=900)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    problems: list[str] = []
    if not args.skip_generate:
        problems += generate(args, here)
    if not args.skip_render:
        problems += render(args)

    print(f"\nDone. Results are in {args.out}/")
    if problems:
        print("Problems:")
        for item in problems:
            print(f"  {item}")
        sys.exit(1)


if __name__ == "__main__":
    main()