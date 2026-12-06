"""Phase 1 orchestration that runs outside vLLM: HF scoring loop (1D) and the merge into results/."""
from __future__ import annotations

import csv
import json
import shutil
import statistics
import time
from collections import Counter
from pathlib import Path

from . import config
from .generation import (LABEL_COLUMNS, STEP_COLUMNS, question_label_row, generation_line, label,
                         step_rows)
from .traces import render as render_trace
from .vstar import load_images, load_questions


def _write_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def _write_csv(path: Path, columns, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def score_all(model, processor, inputs_dir: Path, work: Path, split="all", limit=0, force=False,
              commit=lambda: None, commit_every: int = config.COMMIT_EVERY) -> dict:
    """HF forced runs for every generated question without work/score/<id>.json."""
    gen_dir, score_dir = work / "gen", work / "score"
    score_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions(inputs_dir, split, limit)
    missing = [q["question_id"] for q in questions if not (gen_dir / f"{q['question_id']}.json").exists()]
    todo = [q for q in questions if q["question_id"] not in missing
            and (force or not (score_dir / f"{q['question_id']}.json").exists())]
    print(f"{len(questions)} questions: {len(missing)} not generated yet, {len(todo)} to score", flush=True)
    for n, q in enumerate(todo, 1):
        gen = json.loads((gen_dir / f"{q['question_id']}.json").read_text())
        score = _score_one(model, processor, q, load_images(q, inputs_dir), gen)
        _write_json(score_dir / f"{q['question_id']}.json", score)
        a = score["agreement"]
        print(f"[{n}/{len(todo)}] {q['question_id']} {label(gen['black'], gen['real'])}: "
              f"agree real {a['real']['median_dlogp']} / black {a['black']['median_dlogp']} "
              f"({score['seconds']:.1f}s)", flush=True)
        if n % commit_every == 0:
            commit()
    commit()
    return {"scored": len(todo), "not_generated": missing}


def _score_one(model, processor, q, images, gen):
    from .model import score_question  # torch only where scoring happens

    return score_question(model, processor, q, images, gen)


def merge(inputs_dir: Path, work: Path, results: Path, split="all", limit=0, extra=None) -> dict:
    """work/gen + work/score -> results/ (question_labels.csv, generations.jsonl, steps/,
    traces/, run_info.json).
    Questions without both files are left out and listed in run_info.json."""
    questions = load_questions(inputs_dir, split, limit)
    if results.exists():
        shutil.rmtree(results)
    (results / "steps").mkdir(parents=True)
    (results / "traces").mkdir()
    rows, incomplete, problems = [], [], {}
    with open(results / "generations.jsonl", "w", encoding="utf-8") as gl:
        for q in questions:
            qid = q["question_id"]
            gp, sp = work / "gen" / f"{qid}.json", work / "score" / f"{qid}.json"
            if not (gp.exists() and sp.exists()):
                incomplete.append(qid)
                continue
            gen, score = json.loads(gp.read_text()), json.loads(sp.read_text())
            if gen.get("problems"):
                problems[qid] = gen["problems"]
            rows.append(question_label_row(q, gen, score))
            gl.write(json.dumps(generation_line(q, gen)) + "\n")
            _write_csv(results / "steps" / f"{qid}.csv", STEP_COLUMNS, step_rows(qid, gen, score))
            for img in ("real", "black"):
                (results / "traces" / f"{qid}_{img}.md").write_text(render_trace(q, gen, img), encoding="utf-8")
    _write_csv(results / "question_labels.csv", LABEL_COLUMNS, rows)

    def agree(img, key):
        vals = [r[f"agree_{img}_{key}"] for r in rows if r[f"agree_{img}_{key}"] not in ("", None)]
        if not vals:
            return None
        return {"median": statistics.median(vals), "worst": (min if key == "argmax" else max)(vals)}

    vllm_info = work / "vllm_info.json"
    info = {
        "written_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "questions": len(questions), "merged": len(rows), "incomplete": incomplete,
        "step_log_problems": problems,
        "labels": dict(Counter(r["label"] for r in rows)),
        "labels_by_split": {s: dict(Counter(r["label"] for r in rows if r["split"] == s))
                            for s in ("train", "heldout")},
        "agreement": {img: {k: agree(img, k) for k in ("max_dlogp", "median_dlogp", "argmax")}
                      for img in ("real", "black")},
        "vllm": json.loads(vllm_info.read_text()) if vllm_info.exists() else None,
        **(extra or {}),
    }
    (results / "run_info.json").write_text(json.dumps(info, indent=2))
    return {k: info[k] for k in ("questions", "merged", "labels", "agreement")} | {
        "incomplete": len(incomplete), "step_log_problems": len(problems)}
