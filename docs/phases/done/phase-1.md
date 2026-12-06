# Phase 1 — Environment + filter: where does the black image push Monet into latent mode?

**Status:** implemented, not run on Modal yet.

**Goal:**
1. Set up the repo and the Modal environment.
2. Run Monet on V\* with the real image and with a black image of the same size, **with Monet's own vLLM runner**, so the labels reflect Monet's real behaviour (latent loop included).
3. Find the questions where **black goes latent but real does not** ("qualifiers").
4. Log p(`<abs_vis_token>`) at **every generation step**, so we can see whether the black/real difference is already there at the start (prompt end) or only appears later in generation.
5. Save all generated token ids, and replay them in Hugging Face `transformers` under both images (teacher-forced). This checks that HF reproduces vLLM (phase 2 patches in HF) and gives same-text, image-only comparisons.

**No activation patching in this phase.** That is phase 2 (`docs/phases/phase-2.md`, draft). Phase 2's choice of position depends on what this phase shows.

### Why two engines (changed from the first draft)
The first draft used HF-only greedy decoding that stopped at the first `<abs_vis_token>`. Monet's published inference is its patched vLLM runner (`inference/apply_vllm_monet.py` + `inference/vllm/monet_gpu_model_runner.py`), which feeds hidden states back as latent embeddings after `<abs_vis_token>`. To get authentic labels, **free generation runs through that runner** (the same setup as the old `simple-latent-reasoning-check` project: `run_vstar.py`, `run_exp_a.py`, `patches/monet_step_log.py`). vLLM cannot return p(a fixed token) at every prompt position, and phase 2 patches heads in HF/nnsight anyway, so **all teacher-forced scoring runs in HF**. Extra pin for this phase: `vllm==0.10.0` (Monet's runner patch only matches this release; it requires `torch==2.7.1`, our pin).

---

## 1. Environment

### Repo layout
```
modal_app.py                  Modal app: prepare, phase1_inputs, phase1_generate, phase1_score
monet_heads/
    config.py                 volume paths, token ids, resolution, decoding settings
    vstar.py                  TSV loading, split, prompt (copied from the old run_vstar.py), answer parsing, black images
    generation.py             pure python: step-log join, replay prefix, labels, filter rows
    model.py                  HF: load Monet, build inputs, forced scoring, step stats
vllm_runner/
    phase1_vllm.py            runs inside /root/Monet: Monet's vLLM engine, greedy, chunked, resumable
    monet_step_log.py         patch of Monet's runner that logs start-token stats at every step
scripts/plot_phase1.py        local: per-question and average plots, summary.md
pyproject.toml                local (uv, Python 3.13): modal, pandas, numpy, matplotlib
```

### Modal
- App name `monet-heads`. GPU `L40S` (48 GB; Monet-7B bf16 ≈17 GB).
- One image: `debian_slim(python 3.11)` + `git`, with `vllm==0.10.0`, `torch==2.7.1`, `torchvision==0.22.1`, `transformers==4.54.0`, `accelerate`, `qwen_vl_utils==0.0.14`, `pandas`, `numpy`, `pillow`, `huggingface_hub`. Monet is cloned at commit `08939998d3d643a73a316e349faa34f420429153` into `/root/Monet`; `phase1_vllm.py` is added there and `monet_step_log.py` to `/root/Monet/patches/`. `monet_heads` is added with `add_local_python_source`.
- **Volume:** reuse **`monet-vstar`** (Monet-7B and the TSV are already on it). Name from env `MONET_HEADS_VOLUME` (default `monet-vstar`). `prepare` downloads anything missing.

### Model and data settings

| Setting | Value | Note |
|---|---|---|
| Model | `NOVAglow646/Monet-7B` at `/vol/models/Monet-7B`, bf16 | vLLM: Monet's runner. HF: stock `Qwen2_5_VLForConditionalGeneration`, `attn_implementation="sdpa"`. |
| Dataset | `/vol/data/VStarBench.tsv` (VLMEvalKit; md5 `b18854d7075574be06b631cd5f7d2d6a`) | Columns `index, question, A, B, C, D, answer, category, image` (base64). 191 rows: `direct_attributes` 115, `relative_position` 76. |
| Split | **train** = 100, stratified (60 `direct_attributes` + 40 `relative_position`), `seed=0`. **held-out** = the other 91 | Fixed once, in `questions.csv`. Phase 1 runs all 191 by default (`--split train` for the 100 only). |
| Prompt | **Exactly the old `run_vstar.py`:** system = Monet README prompt (`You are an expert multimodal large language model designed to reason with latent visual embeddings. You are required to answer the question based on the image provided. Put your final answer in \boxed{}.`); user = image first, then VLMEvalKit text `Question: …\nOptions:\nA. …\nB. …\nPlease select the correct answer from the options above. \n`; `add_generation_prompt=True` | The first draft's prompt differed; the spec said to copy the old runner's if so. |
| Resolution | `min_pixels = 256*28*28`, `max_pixels = 8192*28*28` | vLLM: Monet's `mm_processor_kwargs`. HF: passed to `process_vision_info` per image. |
| Black image | Pure RGB `(0,0,0)`, **same width × height as the real image** | Assert identical prompt length and `image_grid_thw`. |
| vLLM engine | Monet's `vllm_mllm_init`: bf16, `enforce_eager`, chunked prefill, seed 0; `tp=1`, `max_model_len=16384`, `gpu_memory_utilization=0.85`, `max_num_seqs=30`; `LATENT_SIZE=10` | As the old runs. `LATENT_SIZE` must be > 0 (the runner defaults to 0). |
| Decoding | **Greedy**: `temperature=0`, `top_p=1`, `top_k=-1`, `repetition_penalty=1.0`, `max_tokens=4096`, `skip_special_tokens=False`, `n=1` | Monet's sampling defaults (T 0.1, top-k 50, top-p 0.8, rep. 1.01) are replaced by greedy so the labels are deterministic. **No stop at `<abs_vis_token>`**: Monet runs its latent loop and finishes its answer. |
| Logged quantity | p(`<abs_vis_token>`) from `log_softmax(logits.float())` of the raw logits, before the sampler | Raw distribution. |

### Volume layout
```
/vol/models/Monet-7B/                      existing (old runner's path)
/vol/data/VStarBench.tsv                   existing (old runner's path)
/vol/monet-heads/phase1/
    inputs/                                NEVER downloaded
        questions.csv                      all 191: question_id, index, split, category, answer, question, A–D, width, height, real_file, black_file
        real/<question_id>.<jpg|png>       original bytes from the TSV, not re-encoded
        black/<question_id>.png            same size, all black
    work[_firstN]/                         NEVER downloaded
        raw/step_log.jsonl                 vLLM step log of the current container run (deleted at its start)
        gen/<question_id>.json             both vLLM free runs for one question; resume marker for phase1_generate
        score/<question_id>.json           the four HF forced runs; resume marker for phase1_score
    results[_firstN]/                      THE ONLY THING YOU DOWNLOAD (CSV/JSON, no images)
        question_labels.csv                         one row per question
        generations.jsonl                  one line per question: both texts + token ids
        steps/<question_id>.csv            per-step stats, all six runs of that question
        traces/<question_id>_<real|black>.md   readable free-run trace (prompt, full output, answer)
        run_info.json                      settings, versions, counts, agreement summary
```
`question_id` = `vstar_<index:03d>`. Download: `modal volume get monet-vstar monet-heads/phase1/results ./results/phase1`. Smoke runs (`--limit N`) use `work_firstN/` and `results_firstN/`.

---

## 2. Pipeline

### 1A — `prepare` (CPU)
Download the model and TSV if missing (check the md5).

### 1B — `phase1_inputs` (CPU)
Make the split, write `questions.csv`, save the real images (original bytes) and black images for all 191. Skip if they exist, unless `--force`.

### 1C — `phase1_generate` (GPU, vLLM, resumable, timeout 6 h)
The Modal function starts `python phase1_vllm.py` in `/root/Monet` as a subprocess (env `LATENT_SIZE=10`, `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `HF_HUB_OFFLINE=1`, `MONET_STEP_LOG=<work>/raw/step_log.jsonl`) and commits the volume every 60 s while it runs, and once at the end.

`phase1_vllm.py`:
- First lines: `import inference.apply_vllm_monet`, then `monet_step_log.apply()` (the spawned engine re-imports the main script; that is how both patches reach it). Then check that Monet's runner and the step-log patch are active and `LATENT_SIZE > 0`.
- Questions without `gen/<id>.json` (all, with `--force`) are processed in **chunks of 15 questions = 30 sequences** (real + black). Per chunk: build requests, check the KV cache fits `30 × (max prompt + 4096)` tokens, `llm.generate`, join with the step log by `request_id`, write one `gen/<id>.json` per question. A preemption event fails the run (Monet's latent loop can break under preemption).
- Per run it stores: `prompt_token_ids`, `token_ids` (all generated ids), `text`, `finish_reason` (`stop` → `eos`, `length`), `first_start_step`, latent segments/tokens, the parsed answer, and the per-step log rows.

**Step-log patch** (`monet_step_log.py`, from the old project, extended): inserted into Monet's `execute_model`, it logs one line per request and sampled step, computed from a float32 copy of the raw logits taken before the sampler:
`req_id, step, start_log_prob, start_logit, best_other_logit, start_rank, top1_id, top1_log_prob, token_log_prob, sampled_token_id, in_latent`.
`step` = number of tokens the request has already output, so step *t* predicts generated token *t*; **step 0 = the last prompt token**. `token_log_prob` is for the token the sampler drew (Monet may then overwrite it with `</abs_vis_token>` at the end of a latent span; the output id is what is stored). Hidden-state capture is removed. Every insertion anchors on an exact source line and raises if it is missing.

### 1D — `phase1_score` (GPU, HF, resumable, timeout 3 h)
For each question with `gen/<id>.json` and without `score/<id>.json` (all, with `--force`). **Replayable prefix** of a run: generated ids through the first `<abs_vis_token>` inclusive, or all ids if it never went latent (latent-span ids can't be replayed: their inputs were hidden states). Four forced runs, one forward pass each:

| Run | Image | Text |
|---|---|---|
| `real_self_hf` | real | real's prefix (check against `real_free`) |
| `black_self_hf` | black | black's prefix (check against `black_free`) |
| `real_on_black_text` | real | black's prefix |
| `black_on_real_text` | black | real's prefix |

- HF prompt ids (processor + same messages) must equal vLLM's `prompt_token_ids` for both images; otherwise the question fails loudly.
- Forced input = `prompt_ids + prefix` (n tokens), `logits_to_keep = n + 1`; the first n kept positions are steps 0…n−1 (the last one, after the final prefix token, is dropped). `log_softmax` in chunks of 256 positions. So the last prefix token (e.g. `<abs_vis_token>`) is scored, nothing after it.
- **Agreement (self runs vs vLLM):** over the shared steps, `max` and `median` |Δ logp_start| and the share of steps where HF's argmax equals the vLLM token.
- Commit every 5 questions. At the end merge `work/` into `results/` (only questions with both files).

**Logged per step (all six runs):** `step, token_id, token_str, p_start, logp_start, start_rank (1 = top), p_token, top1_id, top1_p, in_latent` (`in_latent` false for HF runs).

### Labels (from the vLLM free runs)
- `black_latent`, `real_latent`: the output contains `<abs_vis_token>`. `black_start_step`, `real_start_step`: the step of the first one.
- `black_finish`, `real_finish` ∈ `eos | length`.
- `label`:
  - `qualifier` = black latent, real not latent and `eos`
  - `both_latent` = both latent
  - `neither` = neither latent, both `eos`
  - `real_only` = real latent, black not latent and `eos`
  - `undetermined` = a run hit `length` without going latent
- `real_answer`, `real_correct`, `black_answer`, `black_correct`: the letter parsed from the last `\boxed{}` (latent spans removed), as in the old `run_vstar.py`.

### Outputs
**`question_labels.csv`**: `question_id, index, split, category, answer, label, black_latent, black_start_step, black_finish, black_n_tokens, black_latent_segments, real_latent, real_start_step, real_finish, real_n_tokens, real_latent_segments, real_answer, real_correct, black_answer, black_correct, p_start_step0_real, p_start_step0_black, agree_real_max_dlogp, agree_real_median_dlogp, agree_real_argmax, agree_black_max_dlogp, agree_black_median_dlogp, agree_black_argmax, gen_seconds, score_seconds`

**`generations.jsonl`**: `{question_id, split, prompt_text, n_prompt_tokens, real: {text, token_ids, finish, first_start_step, replay_len}, black: {…}}`. `token_ids` = all generated ids; `replay_len` = length of the replayable prefix (`token_ids[:replay_len]`). `text` = `tokenizer.decode(token_ids, skip_special_tokens=False)`.

**`traces/<question_id>_<real|black>.md`**: one per free run, in the old `run_vstar.py` trace layout: header with status, a meta JSON (id, category, split, label, latent size, status), system prompt, user prompt, an attempt JSON (greedy, finish reason, prompt/completion tokens, first start step, replay length, latent tokens/segments, special-token counts), the full model output with special tokens, the extracted `\boxed{}` answer, and expected vs got.

**`steps/<question_id>.csv`**: the six runs stacked, `question_id, run, step, token_id, token_str, p_start, logp_start, start_rank, p_token, top1_id, top1_p, in_latent`.

---

## 3. Analysis (local: `scripts/plot_phase1.py`)

Reads `results/phase1/`, writes `results/phase1/plots/`. y axis = log₁₀ p(start). Averages = mean of log p (geometric mean of p) with an interquartile band. Every average plot states n and has a small panel underneath (same x axis) with how many questions are still generating at each step.

**Same-text comparisons use the HF pair** (`*_self_hf` vs the cross run), so only the image differs, with identical numerics. The vLLM free run is drawn as a thin reference line.

### Per question — `plots/questions/<question_id>.png`
- **Left — black's text:** `black_self_hf` vs `real_on_black_text` (+ `black_free` thin), marker at `black_start_step`.
- **Right — real's text:** `real_self_hf` vs `black_on_real_text` (+ `real_free` thin).
Title: question id, label, real answer ✓/✗. Black-image runs one colour, real-image runs another, everywhere.

### Averages — `plots/average_*.png` (qualifiers; every label again in `by_label/`)
1. **`average_from_start.png`** — x = step from 0, black's text. *Is the gap already there at the start?*
2. **`average_to_onset.png`** — x = step − `black_start_step` (−100 … 0). *Does the gap build up right before the latent?*
3. **`average_gap.png`** — Gₜ = logp(`black_self_hf`) − logp(`real_on_black_text`), both alignments.
4. **`average_real_text.png`** — real's text: `real_self_hf` vs `black_on_real_text`.

### `plots/summary.md` — the decision for phase 2
For the qualifiers, with G₀ = gap at step 0 and G_onset = gap at `black_start_step`:
- Counts: label table by split; real and black accuracy per label; `black_start_step` median, IQR, share at step 0; vLLM-vs-HF agreement (median and worst over questions).
- **The start is a viable patching position** if median G₀ ≥ ln 2 **and** G₀ > 0 for ≥ 60 % of qualifiers.
- **Look at generation steps instead** if not, **or** median G_onset ≥ median G₀ + ln 4. Then phase 2 patches at the step before the black onset (teacher-forced on black's text). Report the first onset-aligned step where median Gₜ ≥ ln 2.
- If both hold, phase 2 does both.
- Train-qualifier count n_q: ≥ 30 full power; 15–29 relaxed thresholds; < 15 → phase 2 must change the filter first.

---

## 4. Done when

- [ ] `modal run modal_app.py::phase1_generate --limit 2` and `::phase1_score --limit 2` finish. HF prompt ids equal vLLM's; self-replay agreement: median |Δ logp_start| < 0.05 and HF argmax = vLLM token on ≥ 99 % of steps.
- [ ] Full runs; `results/` holds no images; agreement holds on the full run (report outliers).
- [ ] Plots and `summary.md` produced; the phase-2 position decision recorded in `docs/phases/phase-2.md`.
- [ ] README has the exact commands used; this file moved to `docs/phases/done/phase-1.md`; a phase-1 entry with the key numbers in `CLAUDE.md`.

## 5. Cost estimate
vLLM batches 30 sequences; greedy V\* answers are a few hundred tokens, so generation for all 191 questions × 2 images is roughly 15–30 min on an L40S (plus ~3 min engine start). HF scoring: 4 forward passes per question, ~3–5 s each → ~30–60 min. About 1–1.5 L40S-hours in total, a couple of dollars. Always run `--limit 2` first.
