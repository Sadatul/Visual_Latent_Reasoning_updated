"""Phase 1 analysis (local): per-question and average p(<abs_vis_token>) plots, and summary.md.

    python scripts/plot_phase1.py --results results/phase1

Same-text comparisons use the HF pair (`*_self_hf` vs the cross run), so only the image
differs; the vLLM free run is drawn as a thin reference line.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLACK_C, REAL_C = "#3b3b98", "#e1812c"  # black-image runs / real-image runs, everywhere
LN10 = math.log(10)
ONSET_WINDOW = 100
LABELS = ["qualifier", "both_latent", "neither", "real_only", "undetermined"]

# text -> (black-image HF run, real-image HF run, vLLM free run on that text)
TEXTS = {
    "black": ("black_self_hf", "real_on_black_text", "black_free"),
    "real": ("black_on_real_text", "real_self_hf", "real_free"),
}


def load(results: Path):
    labels_df = pd.read_csv(results / "question_labels.csv", keep_default_na=False)
    steps = {}
    for qid in labels_df["question_id"]:
        df = pd.read_csv(results / "steps" / f"{qid}.csv", keep_default_na=False)
        steps[qid] = {run: g.set_index("step")["logp_start"].astype(float) for run, g in df.groupby("run")}
    return labels_df, steps


def onset(row):
    v = row["black_start_step"]
    return None if v in ("", None) else int(v)


# ---- Per question ------------------------------------------------------------------------------

def plot_question(row, runs, out: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (text, (b_run, r_run, free)) in zip(axes, TEXTS.items()):
        for run, color, lw, ls, name in ((b_run, BLACK_C, 1.6, "-", f"{b_run} (black img)"),
                                         (r_run, REAL_C, 1.6, "-", f"{r_run} (real img)"),
                                         (free, BLACK_C if text == "black" else REAL_C, 0.7, ":",
                                          f"{free} (vLLM)")):
            if run in runs:
                s = runs[run]
                ax.plot(s.index, s.values / LN10, color=color, lw=lw, ls=ls, label=name)
        if text == "black" and onset(row) is not None:
            ax.axvline(onset(row), color="grey", lw=0.8, ls="--", label="black onset")
        ax.set_title(f"{text}'s text")
        ax.set_xlabel("step")
        ax.legend(fontsize=7, loc="lower right")
    axes[0].set_ylabel("log10 p(<abs_vis_token>)")
    ok = "✓" if str(row["real_correct"]) == "True" else "✗"
    fig.suptitle(f"{row['question_id']} — {row['label']} — real answer {ok}")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


# ---- Averages ----------------------------------------------------------------------------------

def aligned(series_by_q: dict, offsets: dict, lo: int, hi: int):
    """Matrix [questions, hi-lo+1] of values at step = offset + x, NaN where absent."""
    xs = np.arange(lo, hi + 1)
    m = np.full((len(series_by_q), len(xs)), np.nan)
    for i, (qid, s) in enumerate(series_by_q.items()):
        m[i] = s.reindex(offsets[qid] + xs).to_numpy(dtype=float)
    return xs, m


def band_plot(ax_main, ax_n, xs, curves, title, ylabel):
    """curves: [(name, matrix, color)]; mean with IQR band; n still generating underneath."""
    n_counts = None
    for name, m, color in curves:
        ok = ~np.isnan(m)
        keep = ok.sum(0) > 0
        with np.errstate(all="ignore"):
            mean = np.nanmean(m[:, keep], 0)
            q1, q3 = np.nanpercentile(m[:, keep], 25, 0), np.nanpercentile(m[:, keep], 75, 0)
        ax_main.plot(xs[keep], mean, color=color, lw=1.6, label=name)
        ax_main.fill_between(xs[keep], q1, q3, color=color, alpha=0.18, lw=0)
        n_counts = ok.sum(0) if n_counts is None else np.maximum(n_counts, ok.sum(0))
    ax_n.fill_between(xs, n_counts, step="mid", color="grey", alpha=0.5)
    ax_n.set_ylabel("n")
    ax_main.set_title(title)
    ax_main.set_ylabel(ylabel)
    ax_main.legend(fontsize=8)


def new_fig():
    fig, (a, b) = plt.subplots(2, 1, figsize=(8, 5), sharex=True, gridspec_kw={"height_ratios": [4, 1]})
    return fig, a, b


def averages(rows: pd.DataFrame, steps: dict, out: Path, tag: str):
    out.mkdir(parents=True, exist_ok=True)
    qids = list(rows["question_id"])
    n = len(qids)
    if n == 0:
        return
    zero = {q: 0 for q in qids}
    b_run, r_run, _ = TEXTS["black"]
    have = [q for q in qids if b_run in steps[q] and r_run in steps[q]]
    sb = {q: steps[q][b_run] / LN10 for q in have}
    sr = {q: steps[q][r_run] / LN10 for q in have}
    gap = {q: (steps[q][b_run] - steps[q][r_run]).dropna() for q in have}
    maxlen = max((len(s) for s in sb.values()), default=1)

    # 1. from start
    fig, a, b = new_fig()
    xs, mb = aligned(sb, zero, 0, maxlen - 1)
    _, mr = aligned(sr, zero, 0, maxlen - 1)
    band_plot(a, b, xs, [(f"{b_run} (black img)", mb, BLACK_C), (f"{r_run} (real img)", mr, REAL_C)],
              f"{tag}: black's text, from start (n={len(have)})", "mean log10 p(start)")
    b.set_xlabel("step")
    fig.savefig(out / "average_from_start.png", dpi=110)
    plt.close(fig)

    # 2. to onset
    with_onset = [q for q in have if onset(rows.set_index("question_id").loc[q]) is not None]
    if with_onset:
        offs = {q: onset(rows.set_index("question_id").loc[q]) for q in with_onset}
        fig, a, b = new_fig()
        xs, mb = aligned({q: sb[q] for q in with_onset}, offs, -ONSET_WINDOW, 0)
        _, mr = aligned({q: sr[q] for q in with_onset}, offs, -ONSET_WINDOW, 0)
        band_plot(a, b, xs, [(f"{b_run} (black img)", mb, BLACK_C), (f"{r_run} (real img)", mr, REAL_C)],
                  f"{tag}: black's text, aligned to black onset (n={len(with_onset)})", "mean log10 p(start)")
        b.set_xlabel("step − black_start_step")
        fig.savefig(out / "average_to_onset.png", dpi=110)
        plt.close(fig)

    # 3. gap, both alignments (natural log units)
    fig, axes = plt.subplots(2, 2, figsize=(12, 5), sharex="col", gridspec_kw={"height_ratios": [4, 1]})
    xs, mg = aligned(gap, zero, 0, maxlen - 1)
    band_plot(axes[0, 0], axes[1, 0], xs, [("G_t", mg, "black")], f"{tag}: gap from start (n={len(have)})",
              "G_t = logp_black − logp_real")
    axes[1, 0].set_xlabel("step")
    if with_onset:
        xs, mg = aligned({q: gap[q] for q in with_onset}, offs, -ONSET_WINDOW, 0)
        band_plot(axes[0, 1], axes[1, 1], xs, [("G_t", mg, "black")],
                  f"{tag}: gap to onset (n={len(with_onset)})", "")
        axes[1, 1].set_xlabel("step − black_start_step")
    for ax in axes[0]:
        ax.axhline(math.log(2), color="grey", lw=0.6, ls="--")
    fig.tight_layout()
    fig.savefig(out / "average_gap.png", dpi=110)
    plt.close(fig)

    # 4. real's text
    rb, rr, _ = TEXTS["real"]
    have_r = [q for q in qids if rb in steps[q] and rr in steps[q]]
    if have_r:
        tb = {q: steps[q][rb] / LN10 for q in have_r}
        tr = {q: steps[q][rr] / LN10 for q in have_r}
        ml = max(len(s) for s in tb.values())
        fig, a, b = new_fig()
        xs, mb = aligned(tb, {q: 0 for q in have_r}, 0, ml - 1)
        _, mr = aligned(tr, {q: 0 for q in have_r}, 0, ml - 1)
        band_plot(a, b, xs, [(f"{rb} (black img)", mb, BLACK_C), (f"{rr} (real img)", mr, REAL_C)],
                  f"{tag}: real's text, from start (n={len(have_r)})", "mean log10 p(start)")
        b.set_xlabel("step")
        fig.savefig(out / "average_real_text.png", dpi=110)
        plt.close(fig)


# ---- Summary -----------------------------------------------------------------------------------

def gaps_at(rows, steps):
    """Per qualifier: G0, G_onset, and the onset-aligned gap series."""
    b_run, r_run, _ = TEXTS["black"]
    g0, gon, series = [], [], {}
    for _, row in rows.iterrows():
        runs = steps[row["question_id"]]
        if b_run not in runs or r_run not in runs:
            continue
        g = (runs[b_run] - runs[r_run]).dropna()
        if 0 in g.index:
            g0.append(g[0])
        o = onset(row)
        if o is not None and o in g.index:
            gon.append(g[o])
            series[row["question_id"]] = (g, o)
    return np.array(g0), np.array(gon), series


def summary(labels_df: pd.DataFrame, steps: dict, out: Path):
    lines = ["# Phase 1 summary", ""]
    lines += ["## Labels", "", "| label | train | heldout | all | real acc | black acc |", "|---|---|---|---|---|---|"]
    for lab in LABELS:
        sub = labels_df[labels_df["label"] == lab]
        if sub.empty:
            continue
        acc = lambda col: f"{(sub[col].astype(str) == 'True').mean():.2f}"  # noqa: E731
        lines.append(f"| {lab} | {(sub['split'] == 'train').sum()} | {(sub['split'] == 'heldout').sum()} | "
                     f"{len(sub)} | {acc('real_correct')} | {acc('black_correct')} |")
    q = labels_df[labels_df["label"] == "qualifier"]
    qt = q[q["split"] == "train"]
    n_q = len(qt)
    onsets = np.array([int(v) for v in q["black_start_step"] if v not in ("", None)])
    lines += ["", "## Qualifiers", ""]
    if len(onsets):
        lines.append(f"- black_start_step: median {np.median(onsets):.0f}, IQR "
                     f"{np.percentile(onsets, 25):.0f}–{np.percentile(onsets, 75):.0f}, "
                     f"share at step 0: {(onsets == 0).mean():.2f}")

    def agree_line(img):
        col = labels_df[f"agree_{img}_median_dlogp"].replace("", np.nan).astype(float)
        am = labels_df[f"agree_{img}_argmax"].replace("", np.nan).astype(float)
        return (f"- vLLM vs HF ({img}): median |Δlogp| median {col.median():.4f}, worst {col.max():.4f}; "
                f"argmax agreement median {am.median():.4f}, worst {am.min():.4f}")
    lines += [agree_line("real"), agree_line("black")]

    g0, gon, series = gaps_at(q, steps)
    lines += ["", "## Decision for phase 2", ""]
    if len(g0) == 0:
        lines.append("No qualifiers with scored steps; no decision.")
    else:
        med0, share0 = float(np.median(g0)), float((g0 > 0).mean())
        medon = float(np.median(gon)) if len(gon) else float("nan")
        start_ok = med0 >= math.log(2) and share0 >= 0.6
        later = (not start_ok) or (len(gon) and medon >= med0 + math.log(4))
        first_open = None
        if series:
            for x in range(-ONSET_WINDOW, 1):
                vals = [g[o + x] for g, o in series.values() if (o + x) in g.index]
                if vals and np.median(vals) >= math.log(2):
                    first_open = x
                    break
        lines += [
            f"- n qualifiers = {len(q)} (train n_q = {n_q})",
            f"- G0: median {med0:.3f} (ln2 = {math.log(2):.3f}), share > 0: {share0:.2f}",
            f"- G_onset: median {medon:.3f} (threshold G0 + ln4 = {med0 + math.log(4):.3f})",
            f"- first onset-aligned step with median G_t ≥ ln2: {first_open}",
            f"- **start viable:** {bool(start_ok)}",
            f"- **look at generation steps:** {bool(later)}",
            f"- **phase 2 position(s):** "
            + ("start and step before onset" if start_ok and later else
               "start" if start_ok else "step before black onset"),
            f"- **power:** " + ("full (n_q ≥ 30)" if n_q >= 30 else
                                "relaxed thresholds (15 ≤ n_q < 30)" if n_q >= 15 else
                                "n_q < 15: change the filter before phase 2"),
        ]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/phase1")
    ap.add_argument("--no-questions", action="store_true", help="skip per-question plots")
    args = ap.parse_args()
    results = Path(args.results)
    out = results / "plots"
    labels_df, steps = load(results)
    if not args.no_questions:
        (out / "questions").mkdir(parents=True, exist_ok=True)
        for _, row in labels_df.iterrows():
            plot_question(row, steps[row["question_id"]], out / "questions" / f"{row['question_id']}.png")
    averages(labels_df[labels_df["label"] == "qualifier"], steps, out, "qualifiers")
    for lab in LABELS:
        averages(labels_df[labels_df["label"] == lab], steps, out / "by_label" / lab, lab)
    summary(labels_df, steps, out)


if __name__ == "__main__":
    main()
