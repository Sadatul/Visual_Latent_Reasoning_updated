"""Modal entrypoints for monet-heads. See README.md for the exact commands.

Phase 1:
  modal run modal_app.py::phase1_inputs                      # CPU: model/TSV if missing, split, images
  modal run modal_app.py::phase1_generate --limit 2          # GPU, Monet's vLLM runner (smoke test)
  modal run modal_app.py::phase1_score --limit 2             # GPU, HF forced runs + merge into results_first2/
  modal run --detach modal_app.py::phase1_generate           # all 191 (--split train for the 100)
  modal run --detach modal_app.py::phase1_score
  modal volume get monet-vstar monet-heads/phase1/results ./results/phase1
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

from monet_heads import config

app = modal.App("monet-heads")
volume = modal.Volume.from_name(config.VOLUME_NAME, create_if_missing=True)
HERE = Path(__file__).resolve().parent

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "vllm==0.10.0",  # phase 1 free generation only; Monet's runner patch matches this release
        "torch==2.7.1",
        "torchvision==0.22.1",
        "transformers==4.54.0",
        "accelerate",
        "qwen_vl_utils==0.0.14",
        "pandas",
        "numpy",
        "pillow",
        "huggingface_hub",
    )
    .run_commands(
        f"git clone {config.MONET_GIT} {config.MONET_DIR}",
        f"git -C {config.MONET_DIR} checkout {config.MONET_COMMIT}",
        f"mkdir -p {config.MONET_DIR}/patches && touch {config.MONET_DIR}/patches/__init__.py",
    )
    .add_local_file(HERE / "vllm_runner" / "phase1_vllm.py", f"{config.MONET_DIR}/phase1_vllm.py")
    .add_local_file(HERE / "vllm_runner" / "monet_step_log.py", f"{config.MONET_DIR}/patches/monet_step_log.py")
    .add_local_python_source("monet_heads")
)

GPU_KW = dict(image=image, gpu="L40S", cpu=4, memory=32768, volumes={"/vol": volume})


def _check_split(split: str) -> None:
    if split not in ("all", "train", "heldout"):
        raise SystemExit("--split must be all, train or heldout")


@app.function(image=image, volumes={"/vol": volume}, timeout=3600)
def prepare():
    """Download the model and dataset on a CPU container, so no GPU time is spent on it."""
    from huggingface_hub import snapshot_download

    if not (config.MODEL_DIR / "model-00004-of-00004.safetensors").exists():
        snapshot_download(config.MODEL_REPO, local_dir=config.MODEL_DIR)
    if not config.TSV_PATH.exists():
        config.TSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(config.TSV_URL, config.TSV_PATH)
    digest = hashlib.md5(config.TSV_PATH.read_bytes()).hexdigest()
    if digest != config.TSV_MD5:
        print(f"Warning: VStarBench.tsv md5 is {digest}, expected {config.TSV_MD5}")
    volume.commit()


@app.function(image=image, volumes={"/vol": volume}, timeout=1800)
def make_phase1_inputs(force: bool) -> dict:
    from monet_heads.vstar import load_tsv, write_inputs

    volume.reload()
    inputs = config.phase_dirs("phase1")["inputs"]
    if (inputs / "questions.csv").exists() and not force:
        import pandas as pd

        q = pd.read_csv(inputs / "questions.csv")
        print(f"{inputs}/questions.csv exists; use --force to rebuild")
    else:
        q = write_inputs(load_tsv(config.TSV_PATH), inputs, force=force)
        volume.commit()
    return {"questions": len(q), "by_split": q.groupby(["split", "category"]).size().to_dict()}


@app.local_entrypoint()
def phase1_inputs(force: bool = False):
    prepare.remote()
    out = make_phase1_inputs.remote(force)
    print(json.dumps({"questions": out["questions"],
                      "by_split": {f"{s}/{c}": n for (s, c), n in out["by_split"].items()}}, indent=2))


@app.function(**GPU_KW, timeout=6 * 3600)
def generate_phase1(split: str, limit: int, force: bool) -> dict:
    """Run vllm_runner/phase1_vllm.py in /root/Monet; commit the volume every 60 s."""
    volume.reload()
    dirs = config.phase_dirs("phase1", limit)
    if not (dirs["inputs"] / "questions.csv").exists():
        raise FileNotFoundError("phase1 inputs are missing; run phase1_inputs first")
    log = dirs["work"] / "raw" / "step_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.unlink(missing_ok=True)  # finished questions are already in work/gen/
    env = {**os.environ, "LATENT_SIZE": str(config.LATENT_SIZE), "MONET_STEP_LOG": str(log),
           "VLLM_WORKER_MULTIPROC_METHOD": "spawn", "HF_HUB_OFFLINE": "1",
           "PYTHONPATH": os.pathsep.join(filter(None, ["/root", os.environ.get("PYTHONPATH")]))}
    cmd = [sys.executable, "phase1_vllm.py", "--model", str(config.MODEL_DIR),
           "--inputs", str(dirs["inputs"]), "--work", str(dirs["work"]),
           "--split", split, "--limit", str(limit)] + (["--force"] if force else [])
    proc = subprocess.Popen(cmd, cwd=str(config.MONET_DIR), env=env)
    try:
        while proc.poll() is None:
            time.sleep(60)
            volume.commit()
    finally:
        if proc.poll() is None:
            proc.kill()
        volume.commit()
    if proc.returncode != 0:
        raise RuntimeError(f"phase1_vllm.py exited with {proc.returncode}")
    done = len(list((dirs["work"] / "gen").glob("*.json")))
    return {"work": str(dirs["work"]), "generated_questions": done}


@app.local_entrypoint()
def phase1_generate(split: str = "all", limit: int = 0, force: bool = False):
    _check_split(split)
    prepare.remote()
    print(json.dumps(generate_phase1.remote(split, limit, force), indent=2))


@app.function(**GPU_KW, timeout=3 * 3600)
def score_phase1(split: str, limit: int, force: bool) -> dict:
    """HF teacher-forced runs (four per question), then merge work/ into results/."""
    import torch
    import transformers

    from monet_heads.model import load_model
    from monet_heads.phase1 import merge, score_all

    volume.reload()
    dirs = config.phase_dirs("phase1", limit)
    model, processor = load_model(config.MODEL_DIR)
    scored = score_all(model, processor, dirs["inputs"], dirs["work"], split, limit, force,
                       commit=volume.commit)
    extra = {"split": split, "limit": limit, "hf": {
        "torch": torch.__version__, "transformers": transformers.__version__,
        "dtype": "bfloat16", "attn_implementation": "sdpa", "score_chunk": config.SCORE_CHUNK}}
    summary = merge(dirs["inputs"], dirs["work"], dirs["results"], split, limit, extra)
    volume.commit()
    return {"scored_now": scored["scored"], "not_generated": len(scored["not_generated"]),
            "results": str(dirs["results"]), **summary}


@app.local_entrypoint()
def phase1_score(split: str = "all", limit: int = 0, force: bool = False):
    _check_split(split)
    print(json.dumps(score_phase1.remote(split, limit, force), indent=2, default=str))
