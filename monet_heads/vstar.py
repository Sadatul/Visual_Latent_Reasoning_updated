"""V* data: TSV loading, the fixed train/held-out split, Monet's prompt, answer parsing, black images.

The prompt and parsing helpers are copied from the old runner (`simple-latent-reasoning-check/
src/modal/run_vstar.py`) so the labels are comparable with those runs. Only pandas / numpy /
PIL here: this module is imported by the vLLM runner.
"""
from __future__ import annotations

import base64
import io
import re
import string
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from . import config

# From the "Note that" section of the Monet README (identical to run_vstar.py).
SYSTEM_PROMPT = (
    "You are an expert multimodal large language model designed to reason with latent visual embeddings. You are required to answer the question "
    "based on the image provided. Put your final answer in \\boxed{}."
)
LATENT_RE = re.compile(r"<abs_vis_token>.*?(?:</abs_vis_token>|$)", re.DOTALL)

QUESTION_COLUMNS = [
    "question_id", "index", "split", "category", "answer", "question", "A", "B", "C", "D",
    "width", "height", "real_file", "black_file",
]


def question_id(index: int) -> str:
    return f"vstar_{int(index):03d}"


# ---- Prompt (run_vstar.py) ------------------------------------------------------------------

def row_options(row) -> dict:
    """Option letter -> text, skipping empty columns (relative_position has only A/B)."""
    out = {}
    for letter in string.ascii_uppercase:
        if letter not in row:
            continue
        value = row[letter]
        if value is None or (isinstance(value, float) and np.isnan(value)) or str(value) == "":
            continue
        out[letter] = value
    return out


def build_user_text(row, options) -> str:
    """Same wording as VLMEvalKit's ImageMCQDataset.build_prompt."""
    lines = [f"Question: {row['question']}", "Options:"]
    lines += [f"{letter}. {option}" for letter, option in options.items()]
    lines.append("Please select the correct answer from the options above. ")
    return "\n".join(lines) + "\n"


def build_messages(row, image) -> list:
    """System prompt, then one user turn: the image first, then the question text.

    As in run_vstar.py, no pixel limits go in the message: `process_vision_info` uses its own
    defaults, and the processor (vLLM `mm_processor_kwargs`, or HF processor kwargs) applies
    MIN_PIXELS / MAX_PIXELS."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": build_user_text(row, row_options(row))},
        ]},
    ]


# ---- Answer parsing (run_vstar.py) ----------------------------------------------------------

def last_boxed(text: str):
    """Contents of the last \\boxed{...}, allowing nested braces."""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    begin, depth = i, 1
    while i < len(text):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[begin:i]
        i += 1
    return None


def extract_choice(text: str, options: dict):
    """Map a response to an option letter, or None if it can't be read unambiguously."""
    boxed = last_boxed(LATENT_RE.sub(" ", text))
    if boxed is None:
        return None
    value = re.sub(r"\\(?:text|mathrm|textbf)\{([^{}]*)\}", r"\1", boxed).strip(" $\n\t.")
    for letter, option in options.items():
        if value.lower() == str(option).strip().rstrip(".").lower():
            return letter
    match = re.fullmatch(r"\(?([A-Za-z])\)?", value) or re.match(r"\(?([A-Z])[).:]", value)
    if match and match.group(1).upper() in options:
        return match.group(1).upper()
    return None


# ---- Data and split -------------------------------------------------------------------------

def load_tsv(path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    for col in ("A", "B", "C", "D"):
        if col not in df:
            df[col] = np.nan
    return df


def make_split(df: pd.DataFrame, seed: int = config.SPLIT_SEED,
               per_category: dict = config.TRAIN_PER_CATEGORY) -> dict:
    """index -> 'train' | 'heldout'. Stratified by category, deterministic for a seed."""
    rng = np.random.default_rng(seed)
    split = {int(i): "heldout" for i in df["index"]}
    for category in sorted(per_category):
        idx = sorted(int(i) for i in df.loc[df["category"] == category, "index"])
        n = per_category[category]
        if n > len(idx):
            raise ValueError(f"{category}: wants {n} train questions, has {len(idx)}")
        for i in rng.choice(idx, size=n, replace=False):
            split[int(i)] = "train"
    return split


def decode_image_bytes(b64: str) -> tuple[bytes, str]:
    raw = base64.b64decode(b64)
    fmt = Image.open(io.BytesIO(raw)).format
    ext = {"JPEG": "jpg", "PNG": "png"}.get(fmt, (fmt or "bin").lower())
    return raw, ext


def black_like(size: tuple[int, int]) -> Image.Image:
    """Pure black RGB image with the given (width, height)."""
    return Image.new("RGB", size, (0, 0, 0))


def write_inputs(df: pd.DataFrame, inputs_dir: Path, force: bool = False) -> pd.DataFrame:
    """questions.csv + real/ (original bytes) + black/ (same size) for every question."""
    inputs_dir = Path(inputs_dir)
    (inputs_dir / "real").mkdir(parents=True, exist_ok=True)
    (inputs_dir / "black").mkdir(parents=True, exist_ok=True)
    split = make_split(df)
    rows = []
    for _, r in df.iterrows():
        qid = question_id(r["index"])
        raw, ext = decode_image_bytes(r["image"])
        real_file, black_file = f"real/{qid}.{ext}", f"black/{qid}.png"
        real_path, black_path = inputs_dir / real_file, inputs_dir / black_file
        if force or not real_path.exists():
            real_path.write_bytes(raw)
        size = Image.open(io.BytesIO(raw)).size
        if force or not black_path.exists():
            black_like(size).save(black_path)
        elif Image.open(black_path).size != size:
            raise ValueError(f"{black_path} has size {Image.open(black_path).size}, real is {size}")
        rows.append({
            "question_id": qid, "index": int(r["index"]), "split": split[int(r["index"])],
            "category": r["category"], "answer": str(r["answer"]).strip(), "question": r["question"],
            **{c: ("" if pd.isna(r[c]) else r[c]) for c in ("A", "B", "C", "D")},
            "width": size[0], "height": size[1], "real_file": real_file, "black_file": black_file,
        })
    out = pd.DataFrame(rows, columns=QUESTION_COLUMNS)
    out.to_csv(inputs_dir / "questions.csv", index=False)
    return out


def load_questions(inputs_dir: Path, split: str = "all", limit: int = 0) -> list[dict]:
    """Rows of questions.csv (empty option cells become NaN-free ''), optionally one split / first N."""
    df = pd.read_csv(Path(inputs_dir) / "questions.csv", keep_default_na=False)
    if split != "all":
        df = df[df["split"] == split]
    if limit:
        df = df.head(limit)
    return df.to_dict("records")


def load_images(q: dict, inputs_dir: Path) -> dict:
    """{'real': PIL RGB, 'black': PIL RGB}, checked to have the same size."""
    real = Image.open(Path(inputs_dir) / q["real_file"]).convert("RGB")
    black = Image.open(Path(inputs_dir) / q["black_file"]).convert("RGB")
    if real.size != black.size:
        raise ValueError(f"{q['question_id']}: real {real.size} vs black {black.size}")
    return {"real": real, "black": black}
