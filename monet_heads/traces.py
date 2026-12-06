"""Readable markdown traces of the phase-1 free runs, in the old run_vstar.py layout.

One file per question and image: results/traces/<question_id>_<real|black>.md.
"""
from __future__ import annotations

import json
import re

from . import config
from .generation import label
from .vstar import SYSTEM_PROMPT, LATENT_RE, build_user_text, last_boxed, row_options


def code_block(text: str, language: str) -> str:
    """Fence text with more backticks than it contains, so model output can't break the file."""
    longest = max(map(len, re.findall(r"`+", text)), default=0)
    ticks = "`" * max(4, longest + 1)
    return f"{ticks}{language}\n{text}\n{ticks}"


def json_block(data) -> str:
    return code_block(json.dumps(data, indent=2, ensure_ascii=False), "json")


def status_of(run: dict) -> str:
    if run["correct"]:
        return "correct"
    return "no_answer" if run["answer_pred"] is None else "wrong_answer"


def render(q: dict, gen: dict, img: str) -> str:
    run = gen[img]
    status = status_of(run)
    passed = int(run["correct"])
    ids = run["token_ids"]
    specials = {name: n for name, n in (
        ("<abs_vis_token>", ids.count(config.LATENT_START_ID)),
        ("</abs_vis_token>", ids.count(config.LATENT_END_ID))) if n}
    image_file = q["real_file"] if img == "real" else q["black_file"]
    meta = {
        "id": q["question_id"], "dataset": "vstar", "model": "monet-7b", "index": q["index"],
        "category": q["category"], "split": q["split"], "label": label(gen["black"], gen["real"]),
        "latent_size": config.LATENT_SIZE, "format": "mcq", "status": status,
        "passes": 1, "num_attempts_passed": passed,
    }
    attempt = {
        "attempt": 0, "seed": 0, "decoding": "greedy", "status": status,
        "finish_reason": "stop" if run["finish"] == "eos" else "length",
        "prompt_tokens": len(run["prompt_token_ids"]), "completion_tokens": len(ids),
        "first_start_step": run["first_start_step"], "replay_len": run["replay_len"],
        "latent_token_count": run["latent_positions"], "latent_segments": run["latent_segments"],
        "added_special_tokens": specials,
    }
    boxed = last_boxed(LATENT_RE.sub(" ", run["text"]))
    result = {"expected": q["answer"], "got": run["answer_pred"],
              "error": None if run["answer_pred"] else "no readable \\boxed{} answer"}
    label_up = status.upper()
    return "\n".join([
        f"# {q['question_id']} — {label_up} ({passed}/1 attempts passed)", "",
        f"**Setting:** `{img}`; **image:** `{image_file}` ({q['width']}×{q['height']})", "",
        json_block(meta), "",
        "## System prompt", "", code_block(SYSTEM_PROMPT, "text"), "",
        "## User prompt", "", code_block(build_user_text(q, row_options(q)), "text"), "",
        f"## Attempt 1 — {label_up}", "", json_block(attempt), "",
        "### Model output (full reasoning trace, special tokens included)", "",
        code_block(run["text"], "text"), "",
        "### Extracted final answer", "", code_block(boxed if boxed is not None else "(none)", "text"), "",
        "### Test result", "", json_block(result), "",
    ])
