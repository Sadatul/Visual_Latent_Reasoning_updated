"""Paths, token ids and settings shared by every phase. Plain constants only (no heavy imports)."""
import os
from pathlib import Path

# ---- Modal volume -------------------------------------------------------------------------
VOLUME_NAME = os.environ.get("MONET_HEADS_VOLUME", "monet-vstar")
VOL = Path("/vol")
MODEL_DIR = VOL / "models" / "Monet-7B"  # the old runner's paths
TSV_PATH = VOL / "data" / "VStarBench.tsv"
HEADS_ROOT = VOL / "monet-heads"

MODEL_REPO = "NOVAglow646/Monet-7B"
TSV_URL = "https://huggingface.co/datasets/xjtupanda/VStar_Bench/resolve/main/VStarBench.tsv"
TSV_MD5 = "b18854d7075574be06b631cd5f7d2d6a"  # the checksum VLMEvalKit uses
MONET_GIT = "https://github.com/NOVAglow646/Monet.git"
MONET_COMMIT = "08939998d3d643a73a316e349faa34f420429153"
MONET_DIR = Path("/root/Monet")


def phase_dirs(phase: str, limit: int = 0) -> dict:
    """inputs/ is shared; work/ and results/ get a _firstN suffix for smoke runs."""
    root = HEADS_ROOT / phase
    suffix = f"_first{limit}" if limit else ""
    return {"inputs": root / "inputs", "work": root / f"work{suffix}", "results": root / f"results{suffix}"}


# ---- Tokens -------------------------------------------------------------------------------
LATENT_START_ID = 151666  # <abs_vis_token>
LATENT_END_ID = 151667  # </abs_vis_token>
IM_END_ID = 151645  # <|im_end|>
ENDOFTEXT_ID = 151643  # <|endoftext|>
EOS_IDS = (IM_END_ID, ENDOFTEXT_ID)

# ---- Data ---------------------------------------------------------------------------------
SPLIT_SEED = 0
TRAIN_PER_CATEGORY = {"direct_attributes": 60, "relative_position": 40}  # 100 train, 91 held out

# Monet's inference defaults (inference/load_and_gen_vllm.py), used by vLLM and HF alike.
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 8192 * 28 * 28

# ---- Phase 1 decoding (vLLM, Monet's runner) ----------------------------------------------
LATENT_SIZE = 10
MAX_NEW_TOKENS = 4096
MAX_MODEL_LEN = 16384
GPU_MEMORY_UTILIZATION = 0.85
MAX_NUM_SEQS = 30
CHUNK_QUESTIONS = MAX_NUM_SEQS // 2  # real + black per question

# ---- HF scoring -----------------------------------------------------------------------------
SCORE_CHUNK = 256  # positions per log_softmax chunk
COMMIT_EVERY = 5  # questions
