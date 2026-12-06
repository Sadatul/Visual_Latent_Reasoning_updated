"""Hugging Face side: load Monet-7B, build inputs, teacher-forced scoring.

Monet-7B loads with the stock Qwen2_5_VLForConditionalGeneration; its latent mode only matters
after <abs_vis_token>, and nothing after that token is ever replayed here.
"""
from __future__ import annotations

import time

import torch
from qwen_vl_utils import process_vision_info

from . import config
from .generation import FORCED_RUNS, IMAGES, SELF_RUNS, agreement
from .vstar import build_messages


def load_model(path=config.MODEL_DIR, dtype=torch.bfloat16, device="cuda", attn="sdpa"):
    from transformers import Qwen2_5_VLForConditionalGeneration

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        str(path), torch_dtype=dtype, attn_implementation=attn).to(device).eval()
    processor = load_processor(path)
    return model, processor


def load_processor(path):
    from transformers import AutoProcessor

    # Same pixel limits vLLM gets through Monet's mm_processor_kwargs.
    return AutoProcessor.from_pretrained(str(path), min_pixels=config.MIN_PIXELS,
                                         max_pixels=config.MAX_PIXELS)


def build_inputs(processor, messages, device="cpu"):
    """Chat template + process_vision_info + processor, exactly the text/image vLLM receives."""
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, _ = process_vision_info(messages)
    inputs = processor(text=[text], images=images, return_tensors="pt")
    return inputs.to(device), text


# ---- Per-step statistics ----------------------------------------------------------------------

def stats_from_logits(logits: torch.Tensor, tokens: torch.Tensor, first_step: int = 0) -> list[dict]:
    """logits [n, V] (any dtype), tokens [n] = the token each position predicts. -> rows."""
    logp = torch.log_softmax(logits.float(), dim=-1)
    lp_start = logp[:, config.LATENT_START_ID]
    rank = 1 + (logp > lp_start[:, None]).sum(-1)
    lp_tok = logp.gather(1, tokens[:, None].long()).squeeze(1)
    top_lp, top_id = logp.max(-1)
    rows = []
    for i in range(logits.shape[0]):
        rows.append({
            "step": first_step + i, "token_id": int(tokens[i]),
            "p_start": float(lp_start[i].exp()), "logp_start": float(lp_start[i]),
            "start_rank": int(rank[i]), "p_token": float(lp_tok[i].exp()),
            "top1_id": int(top_id[i]), "top1_p": float(top_lp[i].exp()), "in_latent": False,
        })
    return rows


@torch.no_grad()
def forced_scores(model, inputs, gen_ids, chunk: int = config.SCORE_CHUNK) -> list[dict]:
    """One forward pass over prompt + gen_ids. Row t = distribution that predicts gen_ids[t]
    (step 0 = last prompt token). log_softmax runs in chunks of `chunk` positions."""
    gen_ids = [int(t) for t in gen_ids]
    n = len(gen_ids)
    if n == 0:
        return []
    device = inputs["input_ids"].device
    gen = torch.tensor([gen_ids], device=device, dtype=inputs["input_ids"].dtype)
    kwargs = dict(inputs)
    kwargs["input_ids"] = torch.cat([inputs["input_ids"], gen], dim=1)
    kwargs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones_like(gen)], dim=1)
    model.model.rope_deltas = None
    logits = model(**kwargs, logits_to_keep=n + 1, use_cache=False).logits[0, :n]
    targets = gen[0]
    rows = []
    for s in range(0, n, chunk):
        rows += stats_from_logits(logits[s:s + chunk], targets[s:s + chunk], first_step=s)
    return rows


# ---- Phase 1 scoring of one question ------------------------------------------------------------

def score_question(model, processor, q: dict, images: dict, gen: dict,
                   chunk: int = config.SCORE_CHUNK) -> dict:
    """The four HF forced runs for one question, the prompt-id check and the vLLM agreement."""
    t0 = time.time()
    device = next(model.parameters()).device
    decode = processor.tokenizer.decode
    inputs, problems = {}, []
    for img in IMAGES:
        inputs[img], _ = build_inputs(processor, build_messages(q, images[img]), device)
        hf_ids = inputs[img]["input_ids"][0].tolist()
        if hf_ids != gen[img]["prompt_token_ids"]:
            problems.append(f"{img}: HF prompt ids ({len(hf_ids)}) differ from vLLM's "
                            f"({len(gen[img]['prompt_token_ids'])})")
    if inputs["real"]["input_ids"].shape != inputs["black"]["input_ids"].shape or not torch.equal(
            inputs["real"]["image_grid_thw"], inputs["black"]["image_grid_thw"]):
        problems.append("real and black prompts differ in length or image_grid_thw")
    if problems:
        raise RuntimeError(f"{q['question_id']}: " + "; ".join(problems))

    runs = {}
    for run, (img, text_of) in FORCED_RUNS.items():
        ids = gen[text_of]["token_ids"][:gen[text_of]["replay_len"]]
        rows = forced_scores(model, inputs[img], ids, chunk)
        for r in rows:
            r["token_str"] = decode([r["token_id"]], skip_special_tokens=False)
        runs[run] = rows
    agr = {img: agreement(gen[img]["steps"], runs[SELF_RUNS[img]]) for img in IMAGES}
    return {"question_id": q["question_id"], "runs": runs, "agreement": agr,
            "seconds": time.time() - t0}
