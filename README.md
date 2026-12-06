# monet-heads

When does a black image push Monet-7B into latent visual reasoning (`<abs_vis_token>`) while the real image does not, and which attention heads carry that? The end goal is a function vector for "visual evidence is missing". Models run on Modal; analysis runs locally.

Phase 1 generates with **Monet's own vLLM runner** (`vllm==0.10.0` + Monet's repo at a pinned commit, greedy, `LATENT_SIZE=10`), so the labels reflect Monet's real behaviour. Teacher-forced replays, and all later patching, run in Hugging Face `transformers`.

> **Status:** phase 1 is implemented. The Modal commands below have not been run yet; this file will be updated with the exact commands and numbers once they have.

## Setup (local)

```bash
uv sync                             # Python 3.13 venv in .venv with modal, pandas, numpy, matplotlib (pyproject.toml)
source .venv/bin/activate           # or prefix commands with `uv run`
modal setup                         # once, to log in
```

The local environment only runs the Modal CLI and the analysis. The model libraries (vLLM, torch, transformers) live in the Modal image, which uses Python 3.11 because vLLM 0.10.0 and Monet's runner need it.

The Modal volume `monet-vstar` is reused (Monet-7B and V\* are already on it; `prepare` downloads them if not). To use another volume: `export MONET_HEADS_VOLUME=<name>`.

## Phase 1 — environment + filter + per-step p(start)

Spec: `docs/phases/phase-1.md`.

```bash
# 1. Download the model and data if missing; make the 100/91 split, questions.csv and the black images (CPU only)
modal run modal_app.py::phase1_inputs

# 2. Free generation with Monet's vLLM runner, real + black image, p(<abs_vis_token>) logged at every step
#    (GPU, chunks of 15 questions, resumable: rerun the same command after a stop)
modal run modal_app.py::phase1_generate --limit 2          # smoke test -> work_first2/
modal run --detach modal_app.py::phase1_generate           # all 191; add --split train for the 100 only

# 3. HF teacher-forced runs (each text under both images) + vLLM/HF agreement, then merge into results/
#    (GPU, resumable). Use the same --limit/--split as step 2.
modal run modal_app.py::phase1_score --limit 2             # smoke test -> results_first2/
modal run --detach modal_app.py::phase1_score

# 4. Download the CSV/JSON results only (images and work files stay on the volume)
modal volume get monet-vstar monet-heads/phase1/results ./results/phase1
#    smoke test: modal volume get monet-vstar monet-heads/phase1/results_first2 ./results/phase1_first2

# 5. Plots (one per question + averages) and the start-vs-later decision -> results/phase1/plots/
python scripts/plot_phase1.py --results results/phase1
```

On the smoke run, check `results_first2/run_info.json`: `agreement` (vLLM vs HF self-replay) should have median |Δ logp| < 0.05 and argmax agreement ≥ 0.99. `phase1_score` stops with an error if HF's prompt ids differ from vLLM's.

`--force` on any step redoes finished questions.

What you get in `results/phase1/`:
- `question_labels.csv`: one row per question: label (`qualifier` = black goes latent, real finishes without), stop reasons, first latent step, answers, step-0 p(start), vLLM/HF agreement
- `generations.jsonl`: both generated texts and token ids; `token_ids[:replay_len]` is what can be teacher-forced (through the first `<abs_vis_token>`)
- `steps/<question_id>.csv`: per-step p(start), rank, top-1 etc. for six runs: `real_free`, `black_free` (vLLM), `real_self_hf`, `black_self_hf`, `real_on_black_text`, `black_on_real_text` (HF)
- `traces/<question_id>_<real|black>.md`: readable trace of each free run (prompts, full output with latent spans, extracted answer, expected vs got)
- `run_info.json`: settings, versions, label counts, agreement summary

## Layout

See `CLAUDE.md` for conventions and the repo map, and `docs/phases/` for the phase specs (`done/` holds finished ones).
