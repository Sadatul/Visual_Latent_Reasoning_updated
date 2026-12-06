"""Phase 1C: free generation with Monet's own vLLM runner, real and black image, step-logged.

Runs inside the Modal container from the Monet repo root (/root/Monet), started by
modal_app.phase1_generate. Greedy decoding with Monet's engine setup (LATENT_SIZE=10);
Monet runs its latent loop and finishes its answer. One work/gen/<question_id>.json per
question is the resume marker.

The two imports below must stay first and in this order. vLLM's spawned engine process
re-imports this file, and that is how both patches reach the process doing the work.
"""
import inference.apply_vllm_monet  # noqa: F401  (Monet runner patch; must precede any vllm import)
from patches import monet_step_log

monet_step_log.apply()  # step logging; must run before vLLM imports the runner

import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from qwen_vl_utils import process_vision_info, smart_resize  # noqa: E402
from transformers import AutoProcessor  # noqa: E402

import inference.load_and_gen_vllm as monet_gen  # noqa: E402
from monet_heads import config  # noqa: E402
from monet_heads.generation import IMAGES, free_run_record, join_steps, read_step_log  # noqa: E402
from monet_heads.vstar import build_messages, load_images, load_questions, row_options  # noqa: E402


def fail(msg):
    print(f"ERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def check_patches():
    """Monet's patch only prints on failure, so a silent fallback to plain Qwen is possible."""
    module = sys.modules.get("vllm.v1.worker.gpu_model_runner")
    if "monet_gpu_model_runner" not in (getattr(module, "__file__", "") or ""):
        fail("Monet vLLM patch is not active. Check the '[Monet]' lines in the log.")
    if not getattr(module, "_MONET_STEP_LOG_PATCHED", False):
        fail("step-log patch is not active; is MONET_STEP_LOG set?")
    if int(os.environ.get("LATENT_SIZE", "0")) <= 0:
        fail("LATENT_SIZE must be positive. The runner defaults to 0, which cuts latents short.")
    if int(os.environ["LATENT_START_ID"]) != config.LATENT_START_ID:
        fail(f"LATENT_START_ID is {os.environ['LATENT_START_ID']}, expected {config.LATENT_START_ID}")


def prompt_token_bound(q) -> int:
    """Upper bound on prompt tokens: image tokens after both resizes, plus the text."""
    h, w = smart_resize(int(q["height"]), int(q["width"]), factor=28,
                        min_pixels=config.MIN_PIXELS, max_pixels=config.MAX_PIXELS)
    return h * w // (28 * 28) + 512


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--inputs", required=True, help="phase1 inputs/ (questions.csv, real/, black/)")
    ap.add_argument("--work", required=True, help="phase1 work[_firstN]/")
    ap.add_argument("--split", default="all", choices=["all", "train", "heldout"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    check_patches()
    inputs_dir, work = Path(args.inputs), Path(args.work)
    gen_dir = work / "gen"
    gen_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(os.environ["MONET_STEP_LOG"])
    if log_path.resolve() != (work / "raw" / "step_log.jsonl").resolve():
        fail(f"MONET_STEP_LOG must be {work / 'raw' / 'step_log.jsonl'}, got {log_path}")

    questions = load_questions(inputs_dir, args.split, args.limit)
    todo = [q for q in questions if args.force or not (gen_dir / f"{q['question_id']}.json").exists()]
    print(f"{len(questions)} questions, {len(todo)} to generate", flush=True)
    if not todo:
        return

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    tok = processor.tokenizer

    def decode(ids):
        return tok.decode(ids, skip_special_tokens=False)

    # Monet's own engine settings (inference/load_and_gen_vllm.py), max_num_seqs lowered to 30.
    monet_gen.max_num_seqs = config.MAX_NUM_SEQS
    llm, monet_params = monet_gen.vllm_mllm_init(
        args.model, tp=1, gpu_memory_utilization=config.GPU_MEMORY_UTILIZATION,
        max_model_len=config.MAX_MODEL_LEN)
    from vllm import SamplingParams

    # Greedy instead of Monet's T=0.1 / top-k 50 / top-p 0.8 / rep. 1.01, so labels are deterministic.
    params = SamplingParams(n=1, temperature=0.0, top_p=1.0, top_k=-1, repetition_penalty=1.0,
                            max_tokens=config.MAX_NEW_TOKENS, seed=0, skip_special_tokens=False)
    cache = llm.llm_engine.vllm_config.cache_config
    kv_tokens = (cache.num_gpu_blocks or 0) * cache.block_size

    info_path = work / "vllm_info.json"
    info = json.loads(info_path.read_text()) if info_path.exists() else {"container_runs": []}
    import torch
    import transformers
    import vllm

    run = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "todo": len(todo),
           "kv_cache_tokens": kv_tokens, "chunks": []}
    info.update({
        "versions": {"vllm": vllm.__version__, "torch": torch.__version__,
                     "transformers": transformers.__version__},
        "monet_commit": config.MONET_COMMIT, "latent_size": int(os.environ["LATENT_SIZE"]),
        "engine": {"max_model_len": config.MAX_MODEL_LEN, "max_num_seqs": config.MAX_NUM_SEQS,
                   "gpu_memory_utilization": config.GPU_MEMORY_UTILIZATION,
                   "min_pixels": config.MIN_PIXELS, "max_pixels": config.MAX_PIXELS},
        "sampling": repr(params), "monet_default_sampling": repr(monet_params),
    })
    info["container_runs"].append(run)

    step_offset = 0
    for c in range(0, len(todo), config.CHUNK_QUESTIONS):
        chunk = todo[c:c + config.CHUNK_QUESTIONS]
        need = 2 * len(chunk) * (max(prompt_token_bound(q) for q in chunk) + config.MAX_NEW_TOKENS)
        if kv_tokens < need:
            write_json(info_path, info)
            fail(f"GPU KV cache {kv_tokens} tokens < {need} needed for this chunk; "
                 "preemption would break Monet's latent loop.")
        requests, prompts = [], {}
        for q in chunk:
            images = load_images(q, inputs_dir)
            for img in IMAGES:
                messages = build_messages(q, images[img])
                prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                vision, _ = process_vision_info(messages)
                requests.append({"prompt": prompt, "multi_modal_data": {"image": vision}})
                prompts.setdefault(q["question_id"], set()).add(prompt)
        t0 = time.time()
        outputs = llm.generate(requests, sampling_params=params, use_tqdm=True)
        seconds = (time.time() - t0) / len(chunk)

        steps, events = read_step_log(log_path)
        if events:
            write_json(info_path, info)
            fail(f"preemption events in the step log: {events}")
        n_problems = 0
        for k, q in enumerate(chunk):
            if len(prompts[q["question_id"]]) != 1:
                fail(f"{q['question_id']}: real and black prompt texts differ")
            gen = {"question_id": q["question_id"], "prompt_text": prompts[q["question_id"]].pop(),
                   "seconds": seconds, "problems": {}}
            for j, img in enumerate(IMAGES):
                out = outputs[2 * k + j]  # LLM.generate returns outputs in input order
                comp = out.outputs[0]
                rows, problems = join_steps(comp.token_ids, steps.get(out.request_id, {}), decode)
                if problems:
                    gen["problems"][img] = problems
                    n_problems += 1
                    print(f"WARNING {q['question_id']} {img}: {problems}", flush=True)
                gen[img] = free_run_record(out.prompt_token_ids, comp.token_ids, comp.text,
                                           comp.finish_reason, rows, row_options(q), q["answer"])
            if len(gen["real"]["prompt_token_ids"]) > prompt_token_bound(q):
                print(f"WARNING {q['question_id']}: {len(gen['real']['prompt_token_ids'])} prompt "
                      f"tokens exceed the KV-check bound {prompt_token_bound(q)}", flush=True)
            write_json(gen_dir / f"{q['question_id']}.json", gen)
            print(f"{q['question_id']}: black {gen['black']['finish']} latent={gen['black']['latent']} "
                  f"({len(gen['black']['token_ids'])} tok), real {gen['real']['finish']} "
                  f"latent={gen['real']['latent']} ({len(gen['real']['token_ids'])} tok)", flush=True)
        step_offset += len(chunk)
        run["chunks"].append({"questions": len(chunk), "seconds_per_question": seconds,
                              "runs_with_step_problems": n_problems})
        write_json(info_path, info)
        print(f"chunk done: {step_offset}/{len(todo)} questions", flush=True)

    run["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    write_json(info_path, info)


if __name__ == "__main__":
    main()
