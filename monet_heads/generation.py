"""Pure-python logic for phase 1: step-log join, replay prefixes, labels, agreement, output rows.

No torch / vLLM imports, so the vLLM runner and the HF scorer share it.
"""
from __future__ import annotations

import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from .config import EOS_IDS, LATENT_END_ID, LATENT_START_ID

IMAGES = ("real", "black")
FREE_RUNS = {"real": "real_free", "black": "black_free"}
# HF forced runs: name -> (image, whose text)
FORCED_RUNS = {
    "real_self_hf": ("real", "real"),
    "black_self_hf": ("black", "black"),
    "real_on_black_text": ("real", "black"),
    "black_on_real_text": ("black", "real"),
}
SELF_RUNS = {"real": "real_self_hf", "black": "black_self_hf"}

STEP_FIELDS = ["step", "token_id", "token_str", "p_start", "logp_start", "start_rank", "p_token",
               "top1_id", "top1_p", "in_latent"]
STEP_COLUMNS = ["question_id", "run"] + STEP_FIELDS

LABEL_COLUMNS = [
    "question_id", "index", "split", "category", "answer", "label",
    "black_latent", "black_start_step", "black_finish", "black_n_tokens", "black_latent_segments",
    "real_latent", "real_start_step", "real_finish", "real_n_tokens", "real_latent_segments",
    "real_answer", "real_correct", "black_answer", "black_correct",
    "p_start_step0_real", "p_start_step0_black",
    "agree_real_max_dlogp", "agree_real_median_dlogp", "agree_real_argmax",
    "agree_black_max_dlogp", "agree_black_median_dlogp", "agree_black_argmax",
    "gen_seconds", "score_seconds",
]


# ---- Token sequences --------------------------------------------------------------------------

def first_start_step(ids) -> int | None:
    """Step (= index in the generated ids) of the first <abs_vis_token>, or None."""
    ids = list(ids)
    return ids.index(LATENT_START_ID) if LATENT_START_ID in ids else None


def replay_len(ids) -> int:
    """Generated ids HF can replay: through the first <abs_vis_token> inclusive, else all.
    Ids inside a latent span can't be replayed (their inputs were hidden states)."""
    s = first_start_step(ids)
    return len(list(ids)) if s is None else s + 1


def latent_stats(ids) -> tuple[int, int]:
    """(latent segments, latent positions) in a generated sequence, as run_vstar.token_stats."""
    segments, tokens, inside = 0, 0, False
    for t in ids:
        if inside and t != LATENT_END_ID:
            tokens += 1
            continue
        if t == LATENT_START_ID:
            inside, segments = True, segments + 1
        elif t == LATENT_END_ID:
            inside = False
    return segments, tokens


def finish_of(finish_reason: str, ids) -> str:
    """vLLM finish_reason -> 'eos' | 'length'."""
    if finish_reason == "length":
        return "length"
    if finish_reason == "stop":
        return "eos"
    raise ValueError(f"unexpected finish_reason {finish_reason!r} (ids end {list(ids)[-3:]})")


def label(black: dict, real: dict) -> str:
    """black / real: {'latent': bool, 'finish': 'eos'|'length'} from the free runs."""
    b, r = black["latent"], real["latent"]
    if b and r:
        return "both_latent"
    if b:
        return "qualifier" if real["finish"] == "eos" else "undetermined"
    if r:
        return "real_only" if black["finish"] == "eos" else "undetermined"
    return "neither" if black["finish"] == real["finish"] == "eos" else "undetermined"


# ---- vLLM step log ----------------------------------------------------------------------------

def read_step_log(path: Path):
    """-> ({req_id: {step: record}}, [event records]). Duplicate steps are an error."""
    steps, events = defaultdict(dict), []
    path = Path(path)
    if not path.exists():
        return steps, events
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            rec = json.loads(line)
            if "event" in rec:
                events.append(rec)
                continue
            if rec["step"] in steps[rec["req_id"]]:
                raise ValueError(f"step log line {n}: duplicate step {rec['step']} for {rec['req_id']}")
            steps[rec["req_id"]][rec["step"]] = rec
    return steps, events


def join_steps(ids, logged: dict, decode) -> tuple[list[dict], list[str]]:
    """Per-step rows for one vLLM run from its step-log records. -> (rows, problems).

    `p_token` is the probability of the emitted token. Monet overwrites the sampled token with
    </abs_vis_token> at the end of a latent span; there p_token is None."""
    ids = list(ids)
    problems = []
    missing = [s for s in range(len(ids)) if s not in logged]
    extra = sorted(s for s in logged if s >= len(ids))
    if missing or extra:
        problems.append(f"{len(missing)} generated tokens without a logged step (first {missing[:5]}), "
                        f"{len(extra)} logged steps beyond the output (first {extra[:5]})")
    rows = []
    for s, tid in enumerate(ids):
        rec = logged.get(s)
        if rec is None:
            continue
        same = int(rec["sampled_token_id"]) == int(tid)
        rows.append({
            "step": s, "token_id": int(tid), "token_str": decode([tid]),
            "p_start": math.exp(rec["start_log_prob"]), "logp_start": rec["start_log_prob"],
            "start_rank": int(rec["start_rank"]),
            "p_token": math.exp(rec["token_log_prob"]) if same else None,
            "top1_id": int(rec["top1_id"]), "top1_p": math.exp(rec["top1_log_prob"]),
            "in_latent": bool(rec["in_latent"]),
        })
    return rows, problems


def free_run_record(prompt_ids, ids, text, finish_reason, steps, options, answer) -> dict:
    """Everything phase1_generate stores for one vLLM run (one image)."""
    from .vstar import extract_choice

    ids = [int(t) for t in ids]
    segments, positions = latent_stats(ids)
    pred = extract_choice(text, options)
    return {
        "prompt_token_ids": [int(t) for t in prompt_ids],
        "token_ids": ids,
        "text": text,
        "finish": finish_of(finish_reason, ids),
        "latent": LATENT_START_ID in ids,
        "first_start_step": first_start_step(ids),
        "replay_len": replay_len(ids),
        "latent_segments": segments,
        "latent_positions": positions,
        "answer_pred": pred,
        "correct": pred == answer,
        "ends_with_eos": bool(ids) and ids[-1] in EOS_IDS,
        "steps": steps,
    }


# ---- Agreement and output rows ------------------------------------------------------------------

def agreement(vllm_rows: list[dict], hf_rows: list[dict]) -> dict:
    """vLLM free run vs HF self-replay of the same text and image, over their shared steps."""
    hf = {r["step"]: r for r in hf_rows}
    pairs = [(v, hf[v["step"]]) for v in vllm_rows if v["step"] in hf]
    if not pairs:
        return {"n_steps": 0, "max_dlogp": None, "median_dlogp": None, "argmax": None}
    d = [abs(v["logp_start"] - h["logp_start"]) for v, h in pairs]
    # Greedy: the emitted token is vLLM's argmax (except Monet's forced </abs_vis_token>).
    agree = [h["top1_id"] == v["token_id"] for v, h in pairs]
    return {"n_steps": len(pairs), "max_dlogp": max(d), "median_dlogp": statistics.median(d),
            "argmax": sum(agree) / len(agree)}


def question_label_row(q: dict, gen: dict, score: dict | None) -> dict:
    b, r = gen["black"], gen["real"]
    row = {
        "question_id": q["question_id"], "index": q["index"], "split": q["split"],
        "category": q["category"], "answer": q["answer"], "label": label(b, r),
        "gen_seconds": round(gen.get("seconds", 0.0), 2),
        "score_seconds": round(score.get("seconds", 0.0), 2) if score else "",
    }
    for img, run in (("black", b), ("real", r)):
        row.update({
            f"{img}_latent": run["latent"],
            f"{img}_start_step": "" if run["first_start_step"] is None else run["first_start_step"],
            f"{img}_finish": run["finish"],
            f"{img}_n_tokens": len(run["token_ids"]),
            f"{img}_latent_segments": run["latent_segments"],
            f"{img}_answer": run["answer_pred"] or "",
            f"{img}_correct": run["correct"],
            f"p_start_step0_{img}": run["steps"][0]["p_start"] if run["steps"] else "",
        })
        agr = (score or {}).get("agreement", {}).get(img, {})
        row.update({
            f"agree_{img}_max_dlogp": agr.get("max_dlogp", ""),
            f"agree_{img}_median_dlogp": agr.get("median_dlogp", ""),
            f"agree_{img}_argmax": agr.get("argmax", ""),
        })
    return {k: row[k] for k in LABEL_COLUMNS}


def step_rows(question_id: str, gen: dict, score: dict | None) -> list[dict]:
    rows = []
    for img, run in FREE_RUNS.items():
        rows += [{"question_id": question_id, "run": run, **s} for s in gen[img]["steps"]]
    for run, steps in ((score or {}).get("runs") or {}).items():
        rows += [{"question_id": question_id, "run": run, **s} for s in steps]
    return rows


def generation_line(q: dict, gen: dict) -> dict:
    out = {"question_id": q["question_id"], "split": q["split"], "prompt_text": gen["prompt_text"],
           "n_prompt_tokens": len(gen["real"]["prompt_token_ids"])}
    for img in IMAGES:
        run = gen[img]
        out[img] = {k: run[k] for k in ("text", "token_ids", "finish", "first_start_step", "replay_len")}
    return out
