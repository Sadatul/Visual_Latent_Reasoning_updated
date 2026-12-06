"""Per-step latent-start logging for Monet's patched vLLM runner (phase 1).

Adapted from the old project's `src/modal/patches/monet_step_log.py` (Experiment A):
the same anchors and preemption check, extra per-step statistics, no hidden-state capture.

Monet's `inference.apply_vllm_monet` swaps vLLM's GPU model runner for
`inference/vllm/monet_gpu_model_runner.py`. When `MONET_STEP_LOG` is set, `apply()`
re-executes that runner's source with three small insertions in `execute_model` and
installs the result under the same module names:

1. After `self._update_states(...)`: if any scheduled request was resumed from
   preemption, write a `preemption` event and raise. Preemption can break Monet's
   latent loop, so the run must fail.
2. Before the sampler runs: float32 log-softmax of the raw logits (before temperature,
   top-k, top-p and repetition penalty; a new tensor, so the sampler can't modify it).
   From it: start-token log-prob, logit, best other logit, rank, and the top-1 token.
3. After `valid_sampled_token_ids` is ready and before the ABS-VIS state update: the
   log-prob of the sampled token, then one JSON line per request that is not a partial
   prefill: `req_id, step, start_log_prob, start_logit, best_other_logit, start_rank,
   top1_id, top1_log_prob, token_log_prob, sampled_token_id, in_latent`.
   `step` = tokens the request has already output, so step t predicts output token t.

Every insertion anchors on an exact source line. If an anchor is missing or is not
unique, `apply()` raises instead of silently running unpatched.

`apply()` must run after `import inference.apply_vllm_monet` and before any other vLLM
import. The calling script does this at the top level, so it also runs in vLLM's spawned
engine process, which re-imports the main script.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

ENV_VAR = "MONET_STEP_LOG"
RUNNER_MODULE = "inference.vllm.monet_gpu_model_runner"
# The same aliases apply_vllm_monet installs.
ALIASES = (
    "vllm.v1.worker.gpu_model_runner",
    "vllm.worker.gpu_model_runner",
    "vllm.worker.model_runner",
)

# (anchor line, code to insert, "before" | "after")
EDITS = [
    (
        "        self._update_states(scheduler_output)\n",
        """\
        # MONET-STEP-LOG: fail on preemption, which can break the latent loop.
        _msl_cached = scheduler_output.scheduled_cached_reqs
        _msl_preempted = [
            _r for _r, _p in zip(_msl_cached.req_ids, _msl_cached.resumed_from_preemption) if _p
        ]
        if _msl_preempted:
            _monet_step_log_write({"event": "preemption", "req_ids": _msl_preempted})
            raise RuntimeError(
                f"[monet-step-log] requests resumed from preemption: {_msl_preempted}. "
                "Preemption can break latent reasoning; failing the run.")
""",
        "after",
    ),
    (
        "        # Sample the next token and get logprobs if needed.\n",
        """\
        # MONET-STEP-LOG: statistics from the raw logits, before the sampler applies
        # temperature / top-k / top-p / repetition penalty.
        _msl_stats = None
        _msl_lp = None
        if logits is not None and spec_decode_metadata is None:
            with torch.no_grad():
                _msl_raw = logits[:self.input_batch.num_reqs]
                _msl_sid = self.latent_start_id
                _msl_lp = _msl_raw.float().log_softmax(-1)
                _msl_start_lp = _msl_lp[:, _msl_sid]
                _msl_start_logit = _msl_raw[:, _msl_sid].float()
                _msl_other = _msl_raw.float().clone()
                _msl_other[:, _msl_sid] = float("-inf")
                _msl_best_other = _msl_other.max(-1).values
                _msl_rank = 1 + (_msl_lp > _msl_start_lp[:, None]).sum(-1)
                _msl_top_lp, _msl_top_id = _msl_lp.max(-1)
                _msl_stats = torch.stack(
                    [_msl_start_logit, _msl_start_lp, _msl_best_other, _msl_rank.float(),
                     _msl_top_id.float(), _msl_top_lp], dim=1
                ).cpu().tolist()
                del _msl_other
""",
        "before",
    ),
    (
        "        # ABS-VIS: update per-request state and capture pending embeddings\n",
        """\
        # MONET-STEP-LOG: one line per request that sampled a token this step.
        if _msl_stats is not None:
            _msl_skip = set(discard_sampled_tokens_req_indices)
            _msl_rows = [(_i, _rid) for _i, _rid in enumerate(self.input_batch.req_ids)
                         if _i not in _msl_skip and valid_sampled_token_ids[_i]]
            if _msl_rows:
                _msl_tok = [int(valid_sampled_token_ids[_i][0]) for _i, _ in _msl_rows]
                with torch.no_grad():
                    _msl_tlp = _msl_lp[
                        torch.tensor([_i for _i, _ in _msl_rows], device=_msl_lp.device),
                        torch.tensor(_msl_tok, device=_msl_lp.device),
                    ].cpu().tolist()
                for (_msl_i, _msl_req_id), _msl_t, _msl_t_lp in zip(_msl_rows, _msl_tok, _msl_tlp):
                    _msl_logit, _msl_slp, _msl_best, _msl_rk, _msl_tid, _msl_tlp1 = _msl_stats[_msl_i]
                    _msl_st = self.latent_state.get(_msl_req_id)
                    _monet_step_log_write({
                        "req_id": _msl_req_id,
                        "step": len(self.requests[_msl_req_id].output_token_ids),
                        "start_log_prob": _msl_slp,
                        "start_logit": _msl_logit,
                        "best_other_logit": _msl_best,
                        "start_rank": int(_msl_rk),
                        "top1_id": int(_msl_tid),
                        "top1_log_prob": _msl_tlp1,
                        "token_log_prob": _msl_t_lp,
                        # Token the sampler drew, before Monet may force the end token.
                        "sampled_token_id": _msl_t,
                        "in_latent": bool(_msl_st and _msl_st.get("active")),
                    })
""",
        "before",
    ),
]

FOOTER = '''

# ---- MONET-STEP-LOG helpers (added by monet_step_log.py) ----
import json as _msl_json

_MONET_STEP_LOG_PATCHED = True
_msl_file = None


def _monet_step_log_write(record):
    global _msl_file
    if _msl_file is None:
        path = os.environ["MONET_STEP_LOG"]
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        _msl_file = open(path, "a", buffering=1, encoding="utf-8")
    _msl_file.write(_msl_json.dumps(record) + "\\n")
    _msl_file.flush()
'''


def patch_source(src: str) -> str:
    """Return the runner source with the logging code inserted. Raises if any anchor is
    missing or appears more than once."""
    if "_monet_step_log_write" in src:
        raise RuntimeError("[monet-step-log] runner source is already patched")
    for anchor, code, where in EDITS:
        count = src.count(anchor)
        if count != 1:
            raise RuntimeError(
                f"[monet-step-log] expected exactly 1 occurrence of {anchor.strip()!r} "
                f"in Monet's runner, found {count}. The runner source changed; "
                "update vllm_runner/monet_step_log.py.")
        src = src.replace(anchor, anchor + code if where == "after" else code + anchor)
    return src + FOOTER


def apply() -> bool:
    """Install the patched runner if MONET_STEP_LOG is set. Returns True if patched."""
    if not os.environ.get(ENV_VAR):
        return False
    original = sys.modules.get(RUNNER_MODULE)
    if original is None or not all(sys.modules.get(a) is original for a in ALIASES):
        raise RuntimeError(
            "[monet-step-log] Monet's runner patch is not active. "
            "Import inference.apply_vllm_monet before applying the step-log patch.")
    if "vllm.v1.worker.gpu_worker" in sys.modules:
        raise RuntimeError(
            "[monet-step-log] vllm.v1.worker.gpu_worker is already imported, so it holds "
            "the unpatched runner. Apply the step-log patch before importing vLLM.")
    path = Path(original.__file__)
    module = types.ModuleType(RUNNER_MODULE)
    module.__file__ = str(path)
    module.__package__ = RUNNER_MODULE.rpartition(".")[0]
    sys.modules[RUNNER_MODULE] = module
    exec(compile(patch_source(path.read_text(encoding="utf-8")), str(path), "exec"), module.__dict__)
    for alias in ALIASES:
        sys.modules[alias] = module
    print(f"[monet-step-log] runner patched; logging to {os.environ[ENV_VAR]}", flush=True)
    return True
