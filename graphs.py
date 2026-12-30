"""Generate comparison plots for Logistic Regression text representations.

Reads the saved evaluation outputs from Notebooks/LogReg.ipynb and exports
publication-ready figures into output/AIhuman/Graphs/.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_NOTEBOOK = ROOT / "Notebooks" / "LogReg.ipynb"
DEFAULT_OUTPUT = ROOT / "output" / "AIhuman" / "Graphs"

# Palette aligned with ai_human.py / text_representations.py
PALETTE = {
    "TF-IDF": "#8391A2",
    "LSA": "#60758E",
    "GloVe": "#137D79",
    "Word2Vec": "#2D5191",
    "BERT": "#B35328",
}
COLOR_CV = "#2D5191"
COLOR_TEST = "#137D79"
COLOR_AI = "#B35328"
COLOR_HUMAN = "#2D5191"
FAMILY_ORDER = ["TF-IDF", "LSA", "GloVe", "Word2Vec", "BERT"]

RE_FOLD_LINE = re.compile(
    r"Fold\s+(\d+(?:\.\d+)?)\s*->\s*"
    r"Acc:\s*([0-9.]+)\s*\|\s*Prec\(ai\):\s*([0-9.]+)\s*\|\s*Rec\(ai\):\s*([0-9.]+)\s*\|\s*"
    r"F1\(ai\):\s*([0-9.]+)\s*\|\s*F1\(human\):\s*([0-9.]+)\s*\|\s*Macro-F1:\s*([0-9.]+)"
)
RE_SUMMARY_HEADER = re.compile(r"===\s*RIEPILOGO 5-FOLD\s*\((.+?)\)\s*===")
RE_TEST_HEADER = re.compile(r"===\s*VALUTAZIONE FINALE SU HELD-OUT TEST SET\s*\((.+?)\)\s*===")
RE_TUNING_HEADER = re.compile(r"===\s*TUNING C\s*\((.+?)\)\s*===")
RE_TUNING_LINE = re.compile(
    r"C\s*=\s*([0-9.]+)\s*->\s*Macro-F1:\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|\s*fold:\s*\[([^\]]+)\]"
)
RE_MEAN_STD = re.compile(r"([0-9.]+)\s*±\s*([0-9.]+)")
RE_CM_2X2 = re.compile(r"\[\[\s*(\d+)\s+(\d+)\s*\]\s*\n\s*\[\s*(\d+)\s+(\d+)\s*\]\]")


@dataclass
class CVRun:
    cell_index: int
    cell_id: str
    family: str
    raw_title: str
    label: str
    acc_mean: float
    acc_std: float
    f1_ai_mean: float
    f1_ai_std: float
    f1_human_mean: float
    f1_human_std: float
    macro_f1_mean: float
    macro_f1_std: float
    fold_macro_f1: list[float] = field(default_factory=list)
    cm_total: np.ndarray | None = None
    source_code: str = ""
    c_value: float | None = None
    uses_punct_block: bool = False


@dataclass
class TestRun:
    cell_index: int
    cell_id: str
    family: str
    raw_title: str
    label: str
    accuracy: float
    prec_ai: float
    rec_ai: float
    f1_ai: float
    f1_human: float
    macro_f1: float
    cm: np.ndarray
    uses_punct_block: bool = False


@dataclass
class TuningCurve:
    cell_index: int
    family: str
    raw_title: str
    label: str
    c_values: list[float]
    macro_means: list[float]
    macro_stds: list[float]
    fold_scores: dict[float, list[float]]
    uses_punct_block: bool = False


def infer_family(title: str, source: str) -> str:
    combined = f"{title} {source}".lower()
    if "bert" in combined:
        return "BERT"
    if "word2vec" in combined or "w2v" in combined:
        return "Word2Vec"
    if "glove" in combined:
        return "GloVe"
    if "lsa" in combined or "truncatedsvd" in combined:
        return "LSA"
    if "tf-idf" in combined or "tfidf" in combined:
        return "TF-IDF"
    return "Other"


def infer_c_value(source: str, title: str) -> float:
    m_title = re.search(r"C\s*=\s*([0-9.]+)", title)
    if m_title:
        return float(m_title.group(1))
    m_clf = re.search(r"LogisticRegression\([^)]*\bC\s*=\s*([0-9.]+)", source)
    if m_clf:
        return float(m_clf.group(1))
    return 1.0


def infer_glove_dim(source: str, cell_index: int, glove_dim_by_cell: dict[int, int]) -> int:
    m_dim = re.search(r"np\.zeros\(\([^,]+,\s*(\d+)\)", source)
    if m_dim:
        return int(m_dim.group(1))
    # Fallback to most recent GloVe loader cell above this cell
    prev = [dim for idx, dim in sorted(glove_dim_by_cell.items()) if idx < cell_index]
    return prev[-1] if prev else 50


def build_clean_cv_label(family: str, raw_title: str, source: str, cell_index: int, glove_dims: dict[int, int]) -> str:
    t_low = raw_title.lower()
    c_val = infer_c_value(source, raw_title)
    c_tag = f", C={c_val:g}" if c_val != 1.0 else ""

    if family == "TF-IDF":
        if "char" in t_low or 'analyzer="char' in source:
            return f"TF-IDF Char 3–5{c_tag}"
        return f"TF-IDF Word 1–2g{c_tag}"
    if family == "LSA":
        m_k = re.search(r"n_components\s*=\s*(\d+)", f"{raw_title} {source}")
        k_str = f" ({m_k.group(1)}d)" if m_k else " (100d)"
        return f"LSA SVD{k_str}{c_tag}"
    if family == "GloVe":
        dim = infer_glove_dim(source, cell_index, glove_dims)
        if "fallback" in t_low or "oov" in t_low:
            return f"GloVe {dim}d + TF-IDF OOV{c_tag}"
        if "media semplice" in t_low:
            return f"GloVe {dim}d Media Semplice{c_tag}"
        return f"GloVe {dim}d Baseline{c_tag}"
    if family == "Word2Vec":
        parts = ["Word2Vec 300d"]
        if "cased" in t_low:
            parts.append("cased")
        if "punteggiatura" in t_low or "punct" in t_low:
            parts.append("+ Punct")
        if "fallback" in t_low or "oov" in t_low:
            parts.append("+ OOV")
        elif "media semplice" in t_low:
            parts.append("Mean")
        elif len(parts) == 1:
            parts.append("Baseline")
        return " ".join(parts) + c_tag
    if family == "BERT":
        if "cased" in t_low and "uncased" not in t_low:
            base = "BERT cased"
        else:
            base = "BERT uncased"
        if "last 4" in t_low or "4 layer" in t_low:
            pool = "Last-4 Mean"
        elif "mean" in t_low:
            pool = "Mean"
        else:
            pool = "[CLS]"
        return f"{base} {pool}{c_tag}"
    return raw_title


def parse_metric_mean_std(text: str, prefix: str) -> tuple[float, float]:
    m = re.search(rf"{re.escape(prefix)}\s*:\s*([0-9.]+)\s*±\s*([0-9.]+)", text)
    if not m:
        return np.nan, np.nan
    return float(m.group(1)), float(m.group(2))


def parse_metric_scalar(text: str, prefix: str) -> float:
    m = re.search(rf"{re.escape(prefix)}\s*:\s*([0-9.]+)", text)
    return float(m.group(1)) if m else np.nan


def parse_notebook(notebook_path: Path) -> tuple[list[CVRun], list[TestRun], list[TuningCurve]]:
    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    cv_runs: list[CVRun] = []
    test_runs: list[TestRun] = []
    tuning_curves: list[TuningCurve] = []
    glove_dims: dict[int, int] = {}

    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        m_glove_load = re.search(r"glove-wiki-gigaword-(\d+)", source)
        if m_glove_load:
            glove_dims[idx] = int(m_glove_load.group(1))

        stdout = "".join(
            "".join(out.get("text", []))
            for out in cell.get("outputs", [])
            if out.get("output_type") == "stream"
        )
        if not stdout.strip():
            continue

        # 1. Tuning curves
        m_tune = RE_TUNING_HEADER.search(stdout)
        if m_tune:
            raw_title = m_tune.group(1).strip()
            family = infer_family(raw_title, source)
            c_vals, means, stds = [], [], []
            fold_map: dict[float, list[float]] = {}
            for c_str, mean_str, std_str, folds_str in RE_TUNING_LINE.findall(stdout):
                c_f = float(c_str)
                c_vals.append(c_f)
                means.append(float(mean_str))
                stds.append(float(std_str))
                fold_map[c_f] = [float(x.strip()) for x in folds_str.split(",") if x.strip()]
            if c_vals:
                uses_punct = "punteggiatura" in raw_title.lower() or "punct" in source.lower()
                tuning_curves.append(
                    TuningCurve(
                        cell_index=idx,
                        family=family,
                        raw_title=raw_title,
                        label=raw_title,
                        c_values=c_vals,
                        macro_means=means,
                        macro_stds=stds,
                        fold_scores=fold_map,
                        uses_punct_block=uses_punct,
                    )
                )

        # 2. 5-fold CV evaluations
        m_cv = RE_SUMMARY_HEADER.search(stdout)
        if m_cv:
            raw_title = m_cv.group(1).strip()
            family = infer_family(raw_title, source)
            summary_block = stdout[m_cv.start():]
            acc_m, acc_s = parse_metric_mean_std(summary_block, "Accuracy")
            f1_ai_m, f1_ai_s = parse_metric_mean_std(summary_block, "F1   (ai)")
            f1_hu_m, f1_hu_s = parse_metric_mean_std(summary_block, "F1 (human)")
            mac_m, mac_s = parse_metric_mean_std(summary_block, "Macro-F1")
            fold_matches = RE_FOLD_LINE.findall(stdout[:m_cv.start()])
            fold_macros = [float(row[6]) for row in fold_matches]
            cm_match = RE_CM_2X2.search(summary_block)
            cm = (
                np.array(
                    [[int(cm_match.group(1)), int(cm_match.group(2))],
                     [int(cm_match.group(3)), int(cm_match.group(4))]],
                    dtype=int,
                )
                if cm_match
                else None
            )
            label = build_clean_cv_label(family, raw_title, source, idx, glove_dims)
            uses_punct = "punteggiatura" in raw_title.lower() or "punct_features" in source
            cv_runs.append(
                CVRun(
                    cell_index=idx,
                    cell_id=str(cell.get("id", "")),
                    family=family,
                    raw_title=raw_title,
                    label=label,
                    acc_mean=acc_m,
                    acc_std=acc_s,
                    f1_ai_mean=f1_ai_m,
                    f1_ai_std=f1_ai_s,
                    f1_human_mean=f1_hu_m,
                    f1_human_std=f1_hu_s,
                    macro_f1_mean=mac_m,
                    macro_f1_std=mac_s,
                    fold_macro_f1=fold_macros,
                    cm_total=cm,
                    source_code=source,
                    c_value=infer_c_value(source, raw_title),
                    uses_punct_block=uses_punct,
                )
            )

        # 3. Held-out test evaluations
        m_test = RE_TEST_HEADER.search(stdout)
        if m_test:
            raw_title = m_test.group(1).strip()
            family = infer_family(raw_title, source)
            test_block = stdout[m_test.start():]
            cm_match = RE_CM_2X2.search(test_block)
            if cm_match:
                cm = np.array(
                    [[int(cm_match.group(1)), int(cm_match.group(2))],
                     [int(cm_match.group(3)), int(cm_match.group(4))]],
                    dtype=int,
                )
                uses_punct = "punteggiatura" in raw_title.lower() or "punct_features" in source
                test_runs.append(
                    TestRun(
                        cell_index=idx,
                        cell_id=str(cell.get("id", "")),
                        family=family,
                        raw_title=raw_title,
                        label=raw_title,
                        accuracy=parse_metric_scalar(test_block, "Accuracy"),
                        prec_ai=parse_metric_scalar(test_block, "Prec (ai)"),
                        rec_ai=parse_metric_scalar(test_block, "Rec  (ai)"),
                        f1_ai=parse_metric_scalar(test_block, "F1   (ai)"),
                        f1_human=parse_metric_scalar(test_block, "F1 (human)"),
                        macro_f1=parse_metric_scalar(test_block, "Macro-F1"),
                        cm=cm,
                        uses_punct_block=uses_punct,
                    )
                )

    return cv_runs, test_runs, tuning_curves


def select_best_per_representation(
    cv_runs: list[CVRun],
    test_runs: list[TestRun],
    tuning_curves: list[TuningCurve],
) -> list[dict]:
    """Pick the best clean configuration per representation family."""
    selected: list[dict] = []

    for family in FAMILY_ORDER:
        fam_cv = [r for r in cv_runs if r.family == family]
        if not fam_cv:
            continue

        # Prefer non-degenerate/non-punct-collapsed variants when both exist (e.g. Word2Vec)
        clean_cv = [r for r in fam_cv if not r.uses_punct_block]
        pool_cv = clean_cv if clean_cv else fam_cv
        best_cv = max(pool_cv, key=lambda r: r.macro_f1_mean)

        # Match best test run for this family (preferring non-punct-collapsed final test run)
        fam_test = [r for r in test_runs if r.family == family]
        clean_test = [r for r in fam_test if not r.uses_punct_block]
        pool_test = clean_test if clean_test else fam_test
        best_test = pool_test[-1] if pool_test else None

        # If a matching tuning curve chose a better C (e.g. Word2Vec cased + OOV C=0.1 -> 0.573 ± 0.178),
        # reflect the exact tuned CV Macro-F1 and per-fold scores consistently with the test model.
        fam_tune = [t for t in tuning_curves if t.family == family and not t.uses_punct_block]
        cv_macro_mean = best_cv.macro_f1_mean
        cv_macro_std = best_cv.macro_f1_std
        fold_scores = list(best_cv.fold_macro_f1)
        display_name = best_cv.label

        if fam_tune:
            t_curve = fam_tune[-1]
            # Pick best C breaking ties by lower std, then smaller C (stronger regularization)
            best_idx = max(
                range(len(t_curve.c_values)),
                key=lambda i: (round(t_curve.macro_means[i], 3), -round(t_curve.macro_stds[i], 3), -t_curve.c_values[i]),
            )
            tuned_c = t_curve.c_values[best_idx]
            tuned_mean = t_curve.macro_means[best_idx]
            tuned_std = t_curve.macro_stds[best_idx]
            if tuned_mean >= cv_macro_mean - 1e-9:
                cv_macro_mean = tuned_mean
                cv_macro_std = tuned_std
                fold_scores = list(t_curve.fold_scores[tuned_c])
                if f"C={tuned_c:g}" not in display_name:
                    display_name = re.sub(r",\s*C=[0-9.]+", "", display_name) + f", C={tuned_c:g}"

        # Short, clean plot display names
        short_names = {
            "TF-IDF": "TF-IDF\n(Word 1–2g)",
            "LSA": "LSA\n(SVD 100d)",
            "GloVe": "GloVe 100d\n(TF-IDF OOV, C=0.1)",
            "Word2Vec": "Word2Vec 300d cased\n(TF-IDF OOV, C=0.1)",
            "BERT": display_name.replace("BERT ", "BERT\n(") + ")",
        }
        if family == "BERT":
            short_label = display_name
            if "Baseline" not in short_label and best_test is None:
                short_label = f"{display_name}\n(Baseline)"
            elif "(" not in short_label:
                parts = display_name.split(" ", 1)
                short_label = f"{parts[0]}\n({parts[1]})" if len(parts) == 2 else display_name
        else:
            short_label = short_names.get(family, display_name)

        selected.append(
            {
                "family": family,
                "name": display_name,
                "short_label": short_label,
                "cv_acc_mean": best_cv.acc_mean,
                "cv_acc_std": best_cv.acc_std,
                "cv_f1_ai": best_cv.f1_ai_mean,
                "cv_f1_human": best_cv.f1_human_mean,
                "cv_macro_f1": cv_macro_mean,
                "cv_macro_std": cv_macro_std,
                "fold_macro_f1": fold_scores,
                "test_acc": best_test.accuracy if best_test else np.nan,
                "test_f1_ai": best_test.f1_ai if best_test else np.nan,
                "test_f1_human": best_test.f1_human if best_test else np.nan,
                "test_macro_f1": best_test.macro_f1 if best_test else np.nan,
                "test_cm": best_test.cm if best_test else None,
                "test_title": best_test.raw_title if best_test else None,
            }
        )

    return selected


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E5E8EC",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, output_dir: Path, filename: str) -> Path:
    path = output_dir / f"{filename}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_cv_vs_test_macro_f1(selected: list[dict], output_dir: Path) -> Path:
    ordered = sorted(selected, key=lambda d: d["cv_macro_f1"])
    n = len(ordered)
    y = np.arange(n)
    height = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 1.15 * n + 1.6))

    cv_means = [d["cv_macro_f1"] for d in ordered]
    cv_stds = [d["cv_macro_std"] for d in ordered]
    test_vals = [d["test_macro_f1"] for d in ordered]
    labels = [d["short_label"] for d in ordered]

    bars_cv = ax.barh(
        y + height / 2,
        cv_means,
        height=height,
        xerr=cv_stds,
        color=COLOR_CV,
        alpha=0.90,
        capsize=4,
        error_kw={"ecolor": "#1B325E", "elinewidth": 1.2},
        label="5-Fold CV Macro-F1 (± SD, dev_df)",
    )

    test_plot_vals = [v if not np.isnan(v) else 0.0 for v in test_vals]
    bars_test = ax.barh(
        y - height / 2,
        test_plot_vals,
        height=height,
        color=COLOR_TEST,
        alpha=0.92,
        label="Held-Out Test Macro-F1 (test_df, n=152)",
    )

    ax.axvline(0.50, color="#9AA5B1", linestyle=":", linewidth=1.3, label="Random baseline (0.50)")

    for bar, mean, std in zip(bars_cv, cv_means, cv_stds):
        ax.text(
            mean + std + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{mean:.3f} ± {std:.3f}",
            va="center",
            ha="left",
            fontsize=9.2,
            color="#1B325E",
            fontweight="bold",
        )

    for bar, val in zip(bars_test, test_vals):
        y_mid = bar.get_y() + bar.get_height() / 2
        if np.isnan(val):
            ax.text(
                0.02,
                y_mid,
                "Test set non ancora eseguito",
                va="center",
                ha="left",
                fontsize=8.8,
                color="#7A869A",
                style="italic",
            )
        else:
            ax.text(
                val + 0.015,
                y_mid,
                f"{val:.3f}",
                va="center",
                ha="left",
                fontsize=9.2,
                color="#0C5653",
                fontweight="bold",
            )

    max_right = max(m + s for m, s in zip(cv_means, cv_stds))
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.8)
    ax.set_xlim(0, max(1.12, max_right + 0.22))
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Macro-F1 Score", fontsize=10.5)
    ax.set_title(
        "Best Logistic Regression Performance by Text Representation (5-Fold CV vs Held-Out Test)",
        fontsize=12.2,
        fontweight="bold",
        pad=14,
    )
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E0E4E8", fontsize=9.2)
    return save_figure(fig, output_dir, "01_cv_vs_test_macro_f1_by_representation")


def plot_fold_heatmap(selected: list[dict], output_dir: Path) -> Path:
    ordered = sorted(selected, key=lambda d: d["cv_macro_f1"], reverse=True)
    rows = []
    row_labels = []
    for d in ordered:
        if len(d["fold_macro_f1"]) == 5:
            rows.append(d["fold_macro_f1"] + [d["cv_macro_f1"]])
            row_labels.append(d["short_label"].replace("\n", " "))

    matrix = np.array(rows, dtype=float)
    col_labels = ["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5", "CV Mean"]

    fig, ax = plt.subplots(figsize=(9.5, 0.85 * len(rows) + 2.0))
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=0.05, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=10, fontweight="bold")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9.5)
    ax.grid(False)

    # Subtle separator before CV Mean column
    ax.axvline(4.5, color="white", linewidth=3.0)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            text_color = "white" if val >= 0.58 else "#1F2933"
            weight = "bold" if j == 5 else "normal"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=text_color, fontsize=9.6, fontweight=weight)

    cbar = fig.colorbar(im, ax=ax, fraction=0.032, pad=0.03)
    cbar.set_label("Macro-F1", fontsize=9.5)

    ax.set_title(
        "Per-Fold Macro-F1 Across Development Folds (Grouped by Template Family)",
        fontsize=11.8,
        fontweight="bold",
        pad=12,
    )
    return save_figure(fig, output_dir, "02_macro_f1_by_fold_heatmap")


def plot_test_confusion_matrices(selected: list[dict], output_dir: Path) -> Path | None:
    tested = [d for d in selected if d["test_cm"] is not None]
    if not tested:
        return None

    n = len(tested)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n + 0.6, 3.8), layout="constrained")
    if n == 1:
        axes = [axes]

    classes = ["AI", "Human"]
    im = None
    for ax, d in zip(axes, tested):
        cm = d["test_cm"]
        row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
        cm_pct = cm / row_sums

        im = ax.imshow(cm_pct, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.grid(False)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(classes, fontsize=9.5)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(classes, fontsize=9.5)
        ax.set_xlabel("Predicted", fontsize=9.5)
        if ax is axes[0]:
            ax.set_ylabel("Actual", fontsize=9.5)

        title_name = d["short_label"].replace("\n", " ")
        ax.set_title(
            f"{d['family']}\nAcc={d['test_acc']:.3f} | Macro-F1={d['test_macro_f1']:.3f}",
            fontsize=10.2,
            fontweight="bold",
            pad=8,
        )
        for r in range(2):
            for c in range(2):
                pct = cm_pct[r, c]
                cnt = cm[r, c]
                color = "white" if pct >= 0.55 else "#1F2933"
                ax.text(
                    c,
                    r,
                    f"{cnt}\n({pct * 100:.1f}%)",
                    ha="center",
                    va="center",
                    color=color,
                    fontsize=9.8,
                    fontweight="bold",
                )

    if im is not None:
        cbar = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
        cbar.set_label("Row-normalized recall", fontsize=9.2)

    fig.suptitle(
        "Held-Out Test Set Confusion Matrices by Best Representation (n = 152)",
        fontsize=12.4,
        fontweight="bold",
        y=1.06,
    )
    return save_figure(fig, output_dir, "03_confusion_matrices_test_set")


def plot_f1_ai_vs_human(selected: list[dict], output_dir: Path) -> Path:
    ordered = sorted(selected, key=lambda d: d["cv_macro_f1"], reverse=True)
    tested = [d for d in ordered if not np.isnan(d["test_macro_f1"])]

    fig, (ax_cv, ax_test) = plt.subplots(1, 2, figsize=(13.2, 4.9), sharey=False, layout="constrained")
    width = 0.35

    # Left panel: 5-fold CV
    x_cv = np.arange(len(ordered))
    ai_cv = [d["cv_f1_ai"] for d in ordered]
    hu_cv = [d["cv_f1_human"] for d in ordered]
    b1 = ax_cv.bar(x_cv - width / 2, ai_cv, width=width, color=COLOR_AI, alpha=0.9, label="F1 (AI)")
    b2 = ax_cv.bar(x_cv + width / 2, hu_cv, width=width, color=COLOR_HUMAN, alpha=0.9, label="F1 (Human)")
    for bars in (b1, b2):
        ax_cv.bar_label(bars, fmt="%.2f", padding=3, fontsize=8.5)
    ax_cv.set_xticks(x_cv)
    ax_cv.set_xticklabels([d["family"] for d in ordered], fontsize=9.8, fontweight="bold")
    ax_cv.set_ylim(0, 1.02)
    ax_cv.set_ylabel("F1 Score", fontsize=10)
    ax_cv.set_title("5-Fold CV (dev_df, n = 714)", fontsize=11, fontweight="bold")
    ax_cv.axhline(0.50, color="#9AA5B1", linestyle=":", linewidth=1.1)
    ax_cv.grid(axis="x", visible=False)
    ax_cv.legend(frameon=True, facecolor="white", edgecolor="#E0E4E8", fontsize=9)

    # Right panel: Held-out Test Set
    x_te = np.arange(len(tested))
    ai_te = [d["test_f1_ai"] for d in tested]
    hu_te = [d["test_f1_human"] for d in tested]
    b3 = ax_test.bar(x_te - width / 2, ai_te, width=width, color=COLOR_AI, alpha=0.9, label="F1 (AI)")
    b4 = ax_test.bar(x_te + width / 2, hu_te, width=width, color=COLOR_HUMAN, alpha=0.9, label="F1 (Human)")
    for bars in (b3, b4):
        ax_test.bar_label(bars, fmt="%.2f", padding=3, fontsize=8.5)
    ax_test.set_xticks(x_te)
    ax_test.set_xticklabels([d["family"] for d in tested], fontsize=9.8, fontweight="bold")
    ax_test.set_ylim(0, 1.02)
    ax_test.set_ylabel("F1 Score", fontsize=10)
    ax_test.set_title("Held-Out Test Set (test_df, n = 152)", fontsize=11, fontweight="bold")
    ax_test.axhline(0.50, color="#9AA5B1", linestyle=":", linewidth=1.1)
    ax_test.grid(axis="x", visible=False)
    ax_test.legend(frameon=True, facecolor="white", edgecolor="#E0E4E8", fontsize=9)

    fig.suptitle(
        "Class Balance Comparison: F1 (AI) vs F1 (Human) Across Representations",
        fontsize=12.4,
        fontweight="bold",
    )
    return save_figure(fig, output_dir, "04_f1_ai_vs_human_by_representation")


def plot_c_tuning_curves(tuning_curves: list[TuningCurve], output_dir: Path) -> Path | None:
    if not tuning_curves:
        return None

    fig, ax = plt.subplots(figsize=(9.8, 5.4))

    for idx, curve in enumerate(tuning_curves):
        if curve.family == "GloVe":
            color, marker, ls = "#137D79", "o", "-"
        elif curve.family == "Word2Vec" and curve.uses_punct_block:
            color, marker, ls = "#B35328", "^", "--"
        elif curve.family == "Word2Vec":
            color, marker, ls = "#2D5191", "s", "-"
        elif curve.family == "BERT":
            color, marker, ls = "#8062A0", "D", "-"
        else:
            color, marker, ls = "#7B641B", "v", "-."

        label = curve.raw_title
        ax.plot(
            curve.c_values,
            curve.macro_means,
            marker=marker,
            linestyle=ls,
            linewidth=2.2,
            markersize=6.5,
            color=color,
            label=label,
        )
        # Highlight optimal C (break ties by smaller std, then smaller C)
        best_i = max(
            range(len(curve.c_values)),
            key=lambda i: (round(curve.macro_means[i], 3), -round(curve.macro_stds[i], 3), -curve.c_values[i]),
        )
        best_c = curve.c_values[best_i]
        best_m = curve.macro_means[best_i]
        ax.scatter(
            [best_c],
            [best_m],
            s=120,
            facecolors="none",
            edgecolors=color,
            linewidths=2.2,
            zorder=5,
        )
        if curve.family == "Word2Vec" and not curve.uses_punct_block:
            xytext = (best_c * 0.88, best_m - 0.022)
            ha = "right"
        else:
            xytext = (best_c, best_m + 0.015)
            ha = "center"
        ax.annotate(
            f"C={best_c:g} ({best_m:.3f})",
            xy=(best_c, best_m),
            xytext=xytext,
            fontsize=8.8,
            fontweight="bold",
            color=color,
            ha=ha,
        )

    ax.set_xscale("log")
    ax.set_xlabel("Logistic Regression Regularization Parameter C (log scale)", fontsize=10.2)
    ax.set_ylabel("5-Fold CV Mean Macro-F1", fontsize=10.2)
    y_min = min(min(c.macro_means) for c in tuning_curves) - 0.035
    y_max = max(max(c.macro_means) for c in tuning_curves) + 0.045
    ax.set_ylim(max(0.0, y_min), min(1.0, y_max))
    ax.set_title(
        "Regularization Tuning (C) in 5-Fold CV on Development Data",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    ax.legend(
        loc="center right",
        bbox_to_anchor=(0.99, 0.52),
        frameon=True,
        facecolor="white",
        edgecolor="#E0E4E8",
        fontsize=8.8,
    )
    return save_figure(fig, output_dir, "05_regularization_c_tuning_curves")


def plot_ablation_progression(
    cv_runs: list[CVRun],
    tuning_curves: list[TuningCurve],
    output_dir: Path,
) -> Path:
    entries: list[tuple[str, str, float, float]] = []
    for r in cv_runs:
        entries.append((r.family, r.label, r.macro_f1_mean, r.macro_f1_std))

    # Add best tuned C points (Word2Vec, BERT) if not already printed as standalone CV cells
    for fam, label_fn in [
        ("Word2Vec", lambda t, c: f"Word2Vec 300d cased + OOV, C={c:g}"),
        ("BERT", lambda t, c: f"{build_clean_cv_label('BERT', t.raw_title, '', t.cell_index, {})}, C={c:g}"),
    ]:
        fam_tunes = [t for t in tuning_curves if t.family == fam and not t.uses_punct_block]
        if fam_tunes:
            t = fam_tunes[-1]
            best_i = max(
                range(len(t.c_values)),
                key=lambda i: (round(t.macro_means[i], 3), -round(t.macro_stds[i], 3), -t.c_values[i]),
            )
            tuned_label = label_fn(t, t.c_values[best_i])
            if not any(e[1] == tuned_label for e in entries):
                last_idx = max((i for i, e in enumerate(entries) if e[0] == fam), default=len(entries) - 1)
                entries.insert(last_idx + 1, (fam, tuned_label, t.macro_means[best_i], t.macro_stds[best_i]))

    # Keep chronological experiment progression (top-to-bottom in plot)
    entries = list(reversed(entries))
    y = np.arange(len(entries))
    colors = [PALETTE.get(fam, "#60758E") for fam, _, _, _ in entries]
    means = [m for _, _, m, _ in entries]
    stds = [s for _, _, _, s in entries]
    labels = [lbl for _, lbl, _, _ in entries]

    fig, ax = plt.subplots(figsize=(11.5, 0.58 * len(entries) + 1.8))
    bars = ax.barh(
        y,
        means,
        xerr=stds,
        height=0.66,
        color=colors,
        alpha=0.88,
        capsize=3.5,
        error_kw={"ecolor": "#334E68", "elinewidth": 1.0},
    )
    ax.axvline(0.50, color="#9AA5B1", linestyle=":", linewidth=1.2)

    for bar, m, s in zip(bars, means, stds):
        ax.text(
            m + s + 0.014,
            bar.get_y() + bar.get_height() / 2,
            f"{m:.3f} ± {s:.3f}",
            va="center",
            ha="left",
            fontsize=8.6,
            color="#1F2933",
        )

    max_right = max(m + s for m, s in zip(means, stds))
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2)
    ax.set_xlim(0, max(1.12, max_right + 0.20))
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("5-Fold CV Macro-F1 (± SD)", fontsize=10.2)
    ax.set_title(
        "Full Experimental Progression in LogReg.ipynb (5-Fold CV on dev_df)",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", visible=False)

    legend_handles = [Patch(facecolor=PALETTE[fam], label=fam, alpha=0.88) for fam in FAMILY_ORDER if any(e[0] == fam for e in entries)]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True, facecolor="white", edgecolor="#E0E4E8", fontsize=9.2)
    return save_figure(fig, output_dir, "06_representation_ablation_progression")


def save_summary_csv(selected: list[dict], output_dir: Path) -> Path:
    rows = []
    for d in selected:
        row = {
            "representation_family": d["family"],
            "best_configuration": d["name"],
            "cv_accuracy_mean": d["cv_acc_mean"],
            "cv_accuracy_std": d["cv_acc_std"],
            "cv_f1_ai": d["cv_f1_ai"],
            "cv_f1_human": d["cv_f1_human"],
            "cv_macro_f1_mean": d["cv_macro_f1"],
            "cv_macro_f1_std": d["cv_macro_std"],
            "test_accuracy": d["test_acc"],
            "test_f1_ai": d["test_f1_ai"],
            "test_f1_human": d["test_f1_human"],
            "test_macro_f1": d["test_macro_f1"],
        }
        for i, score in enumerate(d["fold_macro_f1"], start=1):
            row[f"fold_{i}_macro_f1"] = score
        rows.append(row)
    out_csv = output_dir / "representation_results_summary.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False, float_format="%.4f")
    return out_csv


def generate_all_graphs(notebook_path: Path = DEFAULT_NOTEBOOK, output_dir: Path = DEFAULT_OUTPUT) -> list[Path]:
    configure_style()
    output_dir.mkdir(parents=True, exist_ok=True)

    cv_runs, test_runs, tuning_curves = parse_notebook(notebook_path)
    selected = select_best_per_representation(cv_runs, test_runs, tuning_curves)

    saved: list[Path] = []
    saved.append(plot_cv_vs_test_macro_f1(selected, output_dir))
    saved.append(plot_fold_heatmap(selected, output_dir))
    cm_path = plot_test_confusion_matrices(selected, output_dir)
    if cm_path is not None:
        saved.append(cm_path)
    saved.append(plot_f1_ai_vs_human(selected, output_dir))
    tune_path = plot_c_tuning_curves(tuning_curves, output_dir)
    if tune_path is not None:
        saved.append(tune_path)
    saved.append(plot_ablation_progression(cv_runs, tuning_curves, output_dir))
    saved.append(save_summary_csv(selected, output_dir))
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate comparison graphs from Notebooks/LogReg.ipynb.")
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK, help="Path to LogReg.ipynb.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Directory to save generated graphs.")
    args = parser.parse_args()

    saved = generate_all_graphs(args.notebook, args.output)
    print(f"Saved {len(saved)} artifacts to {args.output}:")
    for p in saved:
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
