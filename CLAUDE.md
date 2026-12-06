# CLAUDE.md

Interpretability of **Monet-7B** (Qwen2.5-VL fine-tuned to reason with latent visual tokens). **Goal: a function vector that tells the model "visual evidence is missing", so it enters latent reasoning (`<abs_vis_token>`, id 151666).** We work on questions where a black image sends Monet into latent mode but the real image does not, and find the attention heads that carry that difference. Labels come from **Monet's own vLLM runner** (authentic behaviour); everything that replays or patches runs in Hugging Face. Runs on Modal GPUs; analysis runs locally. Budget is tight (~$30 total GPU), so every GPU step must be resumable and smoke-testable.

## How work is organised

- Work is split into **phases**. Each phase has a spec at `docs/phases/phase-N.md` written *before* any code.
- Implement exactly what the spec says. If the spec is wrong or unclear, update the spec first, then the code.
- When a phase is finished (every box in its "Done when" list ticked): move the spec to `docs/phases/done/phase-N.md`, add an entry under **Phase log** below, and update `README.md` with the exact commands that were run.
- `README.md` must always let someone run everything from scratch: setup, every Modal command, download, analysis.

## Hard rules

- **vLLM only for free generation, through Monet's runner.** Phase 1's free runs use `vllm==0.10.0` + Monet's repo at commit `08939998d3d643a73a316e349faa34f420429153` (`inference.apply_vllm_monet`) + our step-log patch (`vllm_runner/monet_step_log.py`), greedy, `LATENT_SIZE=10`, Monet's engine settings. Never plain vLLM, never vLLM for replay/scoring/patching: those use Hugging Face `transformers` (+ `nnsight` from phase 2) with the stock `Qwen2_5_VLForConditionalGeneration`, which matches Monet up to and including the first `<abs_vis_token>`.
- **Pinned versions:** `torch==2.7.1`, `torchvision==0.22.1`, `transformers==4.54.0`, `qwen_vl_utils==0.0.14`, `vllm==0.10.0` (Monet's runner patch only matches it), `nnsight==0.8.4` (phase 2+). Don't change them without a reason written in the phase spec.
- **V\* is split once and for good:** 100 training questions (`seed=0`, stratified) for discovery; the other 91 are held out. Held-out questions may be *labelled* by the filter (black-latent / real-no-latent), but no patching, statistics or vector-building runs on them until a phase explicitly says so.
- **Qualifying question** = in phase 1's greedy Monet-vLLM run (run to completion), the black image produces `<abs_vis_token>`, and the real image finishes (EOS) without one. Head analysis uses train qualifiers only.
- **Generated text is replayed by token ids** (`results/phase1/generations.jsonl`), never by re-tokenising text, and **only `token_ids[:replay_len]`** (through the first `<abs_vis_token>`): ids inside a latent span were fed as hidden states, not embeddings.
- **Volume layout:** everything goes under `/vol/monet-heads/<phase>/{inputs,work,results}` on the Modal volume `monet-vstar` (env `MONET_HEADS_VOLUME`). Only `results/` is ever downloaded; images and intermediate fragments live in `inputs/` and `work/`. The model and TSV stay at the old runner's paths (`/vol/models/Monet-7B`, `/vol/data/VStarBench.tsv`).
- **Every GPU entrypoint** has `--limit N` (writes to `*_firstN/` folders), resumes from per-question files, commits the volume periodically, and is run with `--limit 2` before the full run.
- **Never run Modal jobs without being asked.**
- **No tests in this project.** Don't write unit tests or a `tests/` folder; correctness is checked by the `--limit 2` smoke runs and the built-in run checks (prompt-id equality, vLLM/HF agreement).
- Downloaded results go to `./results/<phase>/` locally; that folder is git-ignored.

## Technical gotchas (learned the hard way)

- **M-RoPE in manual decoding:** pass `position_ids = full((3, B, 1), pos + model.model.rope_deltas)` and `cache_position=[pos]` on every single-token step. Stock transformers 4.54 crashes computing them itself. Reset `model.model.rope_deltas = None` before each new prefill.
- **`logits_to_keep=1`** on every decoding step, or prefill builds `[seq, 152k]` logits. For teacher-forced scoring keep only the generated positions and take `log_softmax` in chunks.
- **nnsight 0.8:** use `with model.trace() as t: with t.invoke(**kwargs):` (kwargs-only `trace(**kwargs)` creates no invoker). Access modules in execution order. Put saved values into a list/dict created outside the trace.
- **Head output** = the 128-wide slice of `layers[l].self_attn.o_proj.input` (28 layers × 28 heads, head_dim 128, GQA with 4 KV heads).
- **Black images must have the real image's exact size**, or token counts and positions differ.
- **Patching only the last position** leaves the prefix KV cache valid. Compute it once and batch head patches as single-token steps over copies of it (`copy.deepcopy` + `batch_repeat_interleave`). Always include an unpatched control row in each batch.
- **Prompt = the old `run_vstar.py`:** Monet README system prompt; user turn = image first, then VLMEvalKit text (`Question: …\nOptions:\nA. …\nPlease select the correct answer from the options above. \n`). No pixel limits in the message; the processor gets `min_pixels=256·28²`, `max_pixels=8192·28²` (vLLM via Monet's `mm_processor_kwargs`, HF via `AutoProcessor` kwargs). Code: `monet_heads/vstar.py`.
- **HF prompt ids must equal vLLM's `prompt_token_ids`** (`score_question` fails loudly otherwise), and HF self-replays are checked against the vLLM step log (`agree_*` columns in `question_labels.csv`).
- **Monet's vLLM runner:** the entry script must `import inference.apply_vllm_monet` (then `monet_step_log.apply()`) before anything else, because vLLM's spawned engine re-imports `__main__`; run it from `/root/Monet`. `LATENT_SIZE` must be > 0 (the runner defaults to 0). The step-log patch anchors on exact lines of Monet's runner and raises if they move. Preemption breaks the latent loop: chunks of 15 questions (30 seqs), KV check per chunk, preemption fails the run.
- **Monet's vLLM runner vs training format:** the vLLM runner overwrites the `<abs_vis_token>` slot itself with the first latent; training uses `<abs_vis_token>` + K latent pads. Matters for any phase that decodes inside a latent span.

## Repo map

```
modal_app.py              Modal entrypoints: prepare, phase1_inputs, phase1_generate (vLLM), phase1_score (HF + merge)
vllm_runner/              phase1_vllm.py (runs in /root/Monet), monet_step_log.py (runner patch)
monet_heads/              config.py (paths, ids, settings), vstar.py (data, split, prompt, parsing),
                          generation.py (pure: step-log join, labels, rows), model.py (HF scoring/decoding),
                          phase1.py (score loop + merge), traces.py (markdown traces); later patching.py, stats.py
scripts/plot_phase1.py    local: per-step p(start) plots, summary.md with the phase-2 decision
docs/phases/              phase specs; done/ holds finished ones
pyproject.toml, uv.lock   local env (uv, Python 3.13): Modal CLI + analysis only; add deps with `uv add`
results/                  downloaded results (git-ignored)
```

## Phase log

| Phase | Spec | Status | Key result |
|---|---|---|---|
| 1 | `docs/phases/phase-1.md` | implemented; Modal smoke/full runs not done yet | Free runs with Monet's vLLM runner (greedy, to completion) + 4 HF forced runs per question; qualifiers and per-step p(start) curves |
| 2 | `docs/phases/phase-2.md` (draft) | waiting on phase 1 | Head patching on train qualifiers at the position(s) phase 1 picks; head selection |
| 3 | (not written) | planned | Function vector from phase-2 heads; add to real-image runs; validate on held-out qualifiers |
