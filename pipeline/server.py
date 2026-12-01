"""Face Studio API: text -> SDXL -> MediaPipe -> Quori/Hugo controls.

  pipeline/.venv/bin/pip install fastapi uvicorn
  pipeline/.venv/bin/python pipeline/server.py
"""

from __future__ import annotations

import argparse
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from generate_faces import load_pipeline, safe_name
from process_faces import process_image
from robot_mappings import load_mappings
from generate_faces import GUIDANCE_SCALE, build_negative_prompt, build_prompt

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs" / "gen_images_final"
MODEL = HERE / "models" / "face_landmarker.task"
OUT.mkdir(parents=True, exist_ok=True)

state: dict = {"model": "idle", "error": None}  # idle | loading | ready | error
jobs: dict[str, dict] = {}
pool = ThreadPoolExecutor(max_workers=1)  # one SDXL job at a time
_pipe = None
_lock = threading.Lock()


def get_pipe():
    global _pipe
    with _lock:
        if _pipe is None:
            state["model"] = "loading"
            try:
                _pipe = load_pipeline()
            except BaseException as error:  # load_pipeline raises SystemExit on missing deps
                state.update(model="error", error=str(error))
                raise
            state["model"] = "ready"
        return _pipe


def url(path: Path) -> str:
    return f"/files/{path.name}?v={int(path.stat().st_mtime)}"


class Req(BaseModel):
    expression: str = Field(min_length=1, max_length=200)
    seed: int = 0
    steps: int = Field(30, ge=1, le=100)


def run_job(job: dict, req: Req) -> None:
    try:
        job.update(status="running", stage="loading")
        pipe, torch = get_pipe()
        mappings = load_mappings()  # re-read each job so hand-tuned mappings apply immediately
        stem = safe_name(req.expression) + (f"_s{req.seed}" if req.seed else "")
        image_path = OUT / f"{stem}.png"

        paths = None
        for attempt in range(3):  # retry with a new seed if MediaPipe finds no face
            seed = req.seed + attempt * 1000
            job.update(stage="generating", progress=0.0, attempt=attempt + 1)

            def on_step(_pipe, step, _t, kwargs):
                job["progress"] = (step + 1) / req.steps
                return kwargs

            image = pipe(
                build_prompt(req.expression),
                negative_prompt=build_negative_prompt(req.expression),
                guidance_scale=GUIDANCE_SCALE,
                width=1024,
                height=1024,
                num_inference_steps=req.steps,
                generator=torch.Generator("cpu").manual_seed(seed),
                callback_on_step_end=on_step,
            ).images[0]
            image.save(image_path)
            job.update(stage="landmarking")
            try:
                paths = process_image(image_path, OUT, MODEL, True, mappings)
                break
            except SystemExit:
                continue
        if paths is None:
            raise RuntimeError("No face detected after 3 attempts. Try rewording the expression.")

        doc = json.loads(paths["features"].read_text())
        blend = sorted(
            ((k, v) for k, v in doc["blendshapes"].items() if v > 0.05), key=lambda kv: -kv[1]
        )[:12]
        job["result"] = {
            "expression": req.expression,
            "seed": seed,
            "stem": stem,
            "image": url(image_path),
            "overlay": url(OUT / f"{stem}.landmarks.png"),
            "features": doc["features"],
            "blendshapes": dict(blend),
            "robots": {r: json.loads(paths[r].read_text()) for r in mappings},
            "files": {k: url(p) for k, p in paths.items()},
        }
        job["status"] = "done"
    except BaseException as error:
        job.update(status="error", error=str(error) or type(error).__name__)


app = FastAPI(title="Face Studio")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/files", StaticFiles(directory=OUT), name="files")


@app.get("/api/status")
def status():
    return state


@app.post("/api/jobs")
def create_job(req: Req):
    job = {"id": uuid.uuid4().hex, "status": "queued", "stage": "queued", "progress": 0.0}
    jobs[job["id"]] = job
    pool.submit(run_job, job, req)
    return {"id": job["id"]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(404, "Unknown job")
    return jobs[job_id]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-preload", action="store_true", help="Load SDXL on first request")
    args = parser.parse_args()
    if not args.no_preload:
        threading.Thread(target=lambda: get_pipe(), daemon=True).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port)