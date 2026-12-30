"""Generate comparison plots for Logistic Regression, Random Forest, and head-to-head comparisons.

Reads saved evaluation outputs from:
  - Notebooks/LogReg.ipynb
  - Notebooks/RandomForest.ipynb

Exports publication-ready figures and CSV summaries into:
  - output/AIhuman/Graphs/LogReg/
  - output/AIhuman/Graphs/RandomForest/
  - output/AIhuman/Graphs/Comparison/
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
DEFAULT_LOGREG_NOTEBOOK = ROOT / "Notebooks" / "LogReg.ipynb"
DEFAULT_RF_NOTEBOOK = ROOT / "Notebooks" / "RandomForest.ipynb"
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
COLOR_LOGREG = "#2D5191"
COLOR_RF = "#137D79"
COLOR_RF_BASE = "#8391A2"
COLOR_RF_TUNED = "#137D79"
FAMILY_ORDER = ["TF-IDF", "LSA", "GloVe", "Word2Vec", "BERT"]

RE_FOLD_LINE = re.compile(
    r"Fold\s+(\d+(?:\.\d+)?)\s*->\s*"
    r"Acc:\s*([0-9.]+)\s*\|\s*Prec\(ai\):\s*([0-9.]+)\s*\|\s*Rec\(ai\):\s*([0-9.]+)\s*\|\s*"
    r"F1\(ai\):\s*([0-9.]+)\s*\|\s*F1\(human\):\s*([0-9.]+)\s*\|\s*Macro-F1:\s*([0-9.]+)"
)
RE_SUMMARY_HEADER = re.compile(r"===\s*RIEPILOGO 5-FOLD\s*\((.+)\)\s*===")
RE_TEST_HEADER = re.compile(r"===\s*VALUTAZIONE FINALE SU HELD-OUT TEST SET\s*\((.+)\)\s*===")
RE_TUNING_HEADER = re.compile(r"===\s*TUNING C\s*\((.+?)\)\s*===")
RE_TUNING_LINE = re.compile(
    r"C\s*=\s*([0-9.]+)\s*->\s*Macro-F1:\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|\s*fold:\s*\[([^\]]+)\]"
)
RE_CM_2X2 = re.compile(r"\[\[\s*(\d+)\s+(\d+)\s*\]\s*\n\s*\[\s*(\d+)\s+(\d+)\s*\]\]")
RE_RF_PARAMS = re.compile(
    r"max_depth=([^,\)]+),\s*min_samples_leaf=(\d+),\s*max_features=([^,\)]+)"
)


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
    # Prefer title first so helper code referencing multiple names does not misclassify
    t_low = title.lower()
    for text in (t_low, source.lower()):
        if "bert" in text:
            return "BERT"
        if "word2vec" in text or "w2v" in text:
            return "Word2Vec"
        if "glove" in text:
            return "GloVe"
        if "lsa" in text or "truncatedsvd" in text:
            return "LSA"
        if "tf-idf" in text or "tfidf" in text:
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
    prev = [dim for idx, dim in sorted(glove_dim_by_cell.items()) if idx < cell_index]
    return prev[-1] if prev else 50


def build_clean_cv_label(
    family: str,
    raw_title: str,
    source: str,
    cell_index: int,
    glove_dims: dict[int, int],
) -> str:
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
        base = "BERT cased" if ("cased" in t_low and "uncased" not in t_low) else "BERT uncased"
        if "last 4" in t_low or "4 layer" in t_low:
            pool = "Last-4 Mean"
        elif "mean" in t_low:
            pool = "Mean"
        else:
            pool = "[CLS]"
        return f"{base} {pool}{c_tag}"
    return raw_title


def extract_rf_param_tag(text: str) -> str:
    m = RE_RF_PARAMS.search(text)
    if not m:
        return "default"
    depth, leaf, feat = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
    return f"depth={depth}, leaf={leaf}, {feat}"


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

        # 1. Tuning curves (LogReg C-grid)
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


def select_best_logreg_per_representation(
    cv_runs: list[CVRun],
    test_runs: list[TestRun],
    tuning_curves: list[TuningCurve],
) -> list[dict]:
    """Pick the best clean Logistic Regression configuration per representation family."""
    selected: list[dict] = []

    for family in FAMILY_ORDER:
        fam_cv = [r for r in cv_runs if r.family == family]
        if not fam_cv:
            continue

        clean_cv = [r for r in fam_cv if not r.uses_punct_block]
        pool_cv = clean_cv if clean_cv else fam_cv
        best_cv = max(pool_cv, key=lambda r: r.macro_f1_mean)

        fam_test = [r for r in test_runs if r.family == family]
        clean_test = [r for r in fam_test if not r.uses_punct_block]
        pool_test = clean_test if clean_test else fam_test
        best_test = pool_test[-1] if pool_test else None

        fam_tune = [t for t in tuning_curves if t.family == family and not t.uses_punct_block]
        cv_macro_mean = best_cv.macro_f1_mean
        cv_macro_std = best_cv.macro_f1_std
        fold_scores = list(best_cv.fold_macro_f1)
        display_name = best_cv.label

        if fam_tune:
            t_curve = fam_tune[-1]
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

        short_names = {
            "TF-IDF": "TF-IDF\n(Word 1–2g)",
            "LSA": "LSA\n(SVD 100d)",
            "GloVe": "GloVe 100d\n(TF-IDF OOV, C=0.1)",
            "Word2Vec": "Word2Vec 300d cased\n(TF-IDF OOV, C=0.1)",
        }
        if family == "BERT":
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


def select_best_rf_per_representation(
    cv_runs: list[CVRun],
    test_runs: list[TestRun],
) -> list[dict]:
    """Extract Baseline CV, Tuned CV, and Held-out Test per representation from RandomForest.ipynb."""
    selected: list[dict] = []

    for family in FAMILY_ORDER:
        fam_cv = [r for r in cv_runs if r.family == family]
        if not fam_cv:
            continue

        base_candidates = [r for r in fam_cv if "baseline" in r.raw_title.lower()]
        tuned_candidates = [r for r in fam_cv if "tuned" in r.raw_title.lower()]
        base_cv = base_candidates[0] if base_candidates else fam_cv[0]
        best_cv = tuned_candidates[-1] if tuned_candidates else max(fam_cv, key=lambda r: r.macro_f1_mean)

        fam_test = [r for r in test_runs if r.family == family]
        best_test = fam_test[-1] if fam_test else None

        param_tag = extract_rf_param_tag(best_cv.raw_title)
        short_prefix = {
            "TF-IDF": "TF-IDF",
            "LSA": "LSA (100d)",
            "GloVe": "GloVe 100d",
            "Word2Vec": "Word2Vec 300d",
            "BERT": "BERT cased",
        }.get(family, family)

        selected.append(
            {
                "family": family,
                "name": f"RF {family} ({param_tag})",
                "param_tag": param_tag,
                "short_label": f"{short_prefix}\n({param_tag})",
                "base_cv_macro_f1": base_cv.macro_f1_mean,
                "base_cv_macro_std": base_cv.macro_f1_std,
                "cv_acc_mean": best_cv.acc_mean,
                "cv_acc_std": best_cv.acc_std,
                "cv_f1_ai": best_cv.f1_ai_mean,
                "cv_f1_human": best_cv.f1_human_mean,
                "cv_macro_f1": best_cv.macro_f1_mean,
                "cv_macro_std": best_cv.macro_f1_std,
                "fold_macro_f1": list(best_cv.fold_macro_f1),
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


# =============================================================================
# SHARED SINGLE-MODEL PLOTS (used for both LogReg/ and RandomForest/)
# =============================================================================

def plot_cv_vs_test_macro_f1(
    selected: list[dict],
    output_dir: Path,
    model_title: str,
) -> Path:
    ordered = sorted(selected, key=lambda d: d["cv_macro_f1"])
    n = len(ordered)
    y = np.arange(n)
    height = 0.36

    fig, ax = plt.subplots(figsize=(10.8, 1.18 * n + 1.6))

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
            ax.text(0.02, y_mid, "Test set non eseguito", va="center", ha="left", fontsize=8.8, color="#7A869A", style="italic")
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

    max_right = max(
        max(m + s for m, s in zip(cv_means, cv_stds)),
        max((v for v in test_vals if not np.isnan(v)), default=0.0),
    )
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.6)
    ax.set_xlim(0, max(1.12, max_right + 0.22))
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Macro-F1 Score", fontsize=10.5)
    ax.set_title(
        f"Best {model_title} Performance by Text Representation (5-Fold CV vs Held-Out Test)",
        fontsize=12.0,
        fontweight="bold",
        pad=14,
    )
    ax.grid(axis="y", visible=False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#E0E4E8",
        fontsize=9.0,
    )
    return save_figure(fig, output_dir, "01_cv_vs_test_macro_f1_by_representation")


def plot_fold_heatmap(
    selected: list[dict],
    output_dir: Path,
    model_title: str,
) -> Path:
    ordered = sorted(selected, key=lambda d: d["cv_macro_f1"], reverse=True)
    rows = []
    row_labels = []
    for d in ordered:
        if len(d["fold_macro_f1"]) == 5:
            rows.append(d["fold_macro_f1"] + [d["cv_macro_f1"]])
            row_labels.append(d["short_label"].replace("\n", " "))

    matrix = np.array(rows, dtype=float)
    col_labels = ["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5", "CV Mean"]

    fig, ax = plt.subplots(figsize=(9.8, 0.85 * len(rows) + 2.0))
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=0.05, vmax=1.0, aspect="auto")

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_xticklabels(col_labels, fontsize=10, fontweight="bold")
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9.3)
    ax.grid(False)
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
        f"{model_title} — Per-Fold Macro-F1 Across Development Folds (Grouped by Template Family)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    return save_figure(fig, output_dir, "02_macro_f1_by_fold_heatmap")


def plot_test_confusion_matrices(
    selected: list[dict],
    output_dir: Path,
    model_title: str,
) -> Path | None:
    tested = [d for d in selected if d["test_cm"] is not None]
    if not tested:
        return None

    n = len(tested)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n + 0.6, 3.85), layout="constrained")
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
        f"{model_title} — Held-Out Test Set Confusion Matrices by Best Representation (n = 152)",
        fontsize=12.2,
        fontweight="bold",
        y=1.06,
    )
    return save_figure(fig, output_dir, "03_confusion_matrices_test_set")


def plot_f1_ai_vs_human(
    selected: list[dict],
    output_dir: Path,
    model_title: str,
) -> Path:
    ordered = sorted(selected, key=lambda d: d["cv_macro_f1"], reverse=True)
    tested = [d for d in ordered if not np.isnan(d["test_macro_f1"])]

    fig, (ax_cv, ax_test) = plt.subplots(1, 2, figsize=(13.2, 4.9), sharey=False, layout="constrained")
    width = 0.35

    x_cv = np.arange(len(ordered))
    ai_cv = [d["cv_f1_ai"] for d in ordered]
    hu_cv = [d["cv_f1_human"] for d in ordered]
    b1 = ax_cv.bar(x_cv - width / 2, ai_cv, width=width, color=COLOR_AI, alpha=0.9, label="F1 (AI)")
    b2 = ax_cv.bar(x_cv + width / 2, hu_cv, width=width, color=COLOR_HUMAN, alpha=0.9, label="F1 (Human)")
    for bars in (b1, b2):
        ax_cv.bar_label(bars, fmt="%.2f", padding=3, fontsize=8.5)
    ax_cv.set_xticks(x_cv)
    ax_cv.set_xticklabels([d["family"] for d in ordered], fontsize=9.8, fontweight="bold")
    ax_cv.set_ylim(0, 1.04)
    ax_cv.set_ylabel("F1 Score", fontsize=10)
    ax_cv.set_title("5-Fold CV (dev_df, n = 714)", fontsize=11, fontweight="bold")
    ax_cv.axhline(0.50, color="#9AA5B1", linestyle=":", linewidth=1.1)
    ax_cv.grid(axis="x", visible=False)
    ax_cv.legend(frameon=True, facecolor="white", edgecolor="#E0E4E8", fontsize=9)

    x_te = np.arange(len(tested))
    ai_te = [d["test_f1_ai"] for d in tested]
    hu_te = [d["test_f1_human"] for d in tested]
    b3 = ax_test.bar(x_te - width / 2, ai_te, width=width, color=COLOR_AI, alpha=0.9, label="F1 (AI)")
    b4 = ax_test.bar(x_te + width / 2, hu_te, width=width, color=COLOR_HUMAN, alpha=0.9, label="F1 (Human)")
    for bars in (b3, b4):
        ax_test.bar_label(bars, fmt="%.2f", padding=3, fontsize=8.5)
    ax_test.set_xticks(x_te)
    ax_test.set_xticklabels([d["family"] for d in tested], fontsize=9.8, fontweight="bold")
    ax_test.set_ylim(0, 1.04)
    ax_test.set_ylabel("F1 Score", fontsize=10)
    ax_test.set_title("Held-Out Test Set (test_df, n = 152)", fontsize=11, fontweight="bold")
    ax_test.axhline(0.50, color="#9AA5B1", linestyle=":", linewidth=1.1)
    ax_test.grid(axis="x", visible=False)
    ax_test.legend(frameon=True, facecolor="white", edgecolor="#E0E4E8", fontsize=9)

    fig.suptitle(
        f"{model_title} — Class Balance: F1 (AI) vs F1 (Human) Across Representations",
        fontsize=12.2,
        fontweight="bold",
    )
    return save_figure(fig, output_dir, "04_f1_ai_vs_human_by_representation")


# =============================================================================
# LOGREG-SPECIFIC PLOTS
# =============================================================================

def plot_c_tuning_curves(tuning_curves: list[TuningCurve], output_dir: Path) -> Path | None:
    if not tuning_curves:
        return None

    fig, ax = plt.subplots(figsize=(9.8, 5.4))

    for curve in tuning_curves:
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

        ax.plot(
            curve.c_values,
            curve.macro_means,
            marker=marker,
            linestyle=ls,
            linewidth=2.2,
            markersize=6.5,
            color=color,
            label=curve.raw_title,
        )
        best_i = max(
            range(len(curve.c_values)),
            key=lambda i: (round(curve.macro_means[i], 3), -round(curve.macro_stds[i], 3), -curve.c_values[i]),
        )
        best_c = curve.c_values[best_i]
        best_m = curve.macro_means[best_i]
        ax.scatter([best_c], [best_m], s=120, facecolors="none", edgecolors=color, linewidths=2.2, zorder=5)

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
        "Logistic Regression — Regularization Tuning (C) in 5-Fold CV on Development Data",
        fontsize=11.8,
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


def plot_logreg_ablation_progression(
    cv_runs: list[CVRun],
    tuning_curves: list[TuningCurve],
    output_dir: Path,
) -> Path:
    entries: list[tuple[str, str, float, float]] = [
        (r.family, r.label, r.macro_f1_mean, r.macro_f1_std) for r in cv_runs
    ]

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

    legend_handles = [
        Patch(facecolor=PALETTE[fam], label=fam, alpha=0.88)
        for fam in FAMILY_ORDER
        if any(e[0] == fam for e in entries)
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=True, facecolor="white", edgecolor="#E0E4E8", fontsize=9.2)
    return save_figure(fig, output_dir, "06_representation_ablation_progression")


# =============================================================================
# RANDOM FOREST-SPECIFIC PLOT
# =============================================================================

def plot_rf_baseline_vs_tuned(rf_selected: list[dict], output_dir: Path) -> Path:
    ordered = sorted(rf_selected, key=lambda d: d["cv_macro_f1"])
    n = len(ordered)
    y = np.arange(n)
    height = 0.36

    fig, ax = plt.subplots(figsize=(11.0, 1.15 * n + 1.8))

    base_means = [d["base_cv_macro_f1"] for d in ordered]
    base_stds = [d["base_cv_macro_std"] for d in ordered]
    tuned_means = [d["cv_macro_f1"] for d in ordered]
    tuned_stds = [d["cv_macro_std"] for d in ordered]
    labels = [f"{d['family']}\n({d['param_tag']})" for d in ordered]

    bars_base = ax.barh(
        y - height / 2,
        base_means,
        height=height,
        xerr=base_stds,
        color=COLOR_RF_BASE,
        alpha=0.85,
        capsize=3.5,
        error_kw={"ecolor": "#486581", "elinewidth": 1.1},
        label="RF Baseline (default depth/leaf, sqrt)",
    )
    bars_tuned = ax.barh(
        y + height / 2,
        tuned_means,
        height=height,
        xerr=tuned_stds,
        color=COLOR_RF_TUNED,
        alpha=0.92,
        capsize=3.5,
        error_kw={"ecolor": "#0C5653", "elinewidth": 1.2},
        label="RF Tuned (best 5-fold CV params)",
    )

    ax.axvline(0.50, color="#9AA5B1", linestyle=":", linewidth=1.2)

    for bar, m, s in zip(bars_base, base_means, base_stds):
        ax.text(
            m + s + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{m:.3f} ± {s:.3f}",
            va="center",
            ha="left",
            fontsize=8.9,
            color="#486581",
        )

    for bar, m, s, bm in zip(bars_tuned, tuned_means, tuned_stds, base_means):
        delta = m - bm
        ax.text(
            m + s + 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{m:.3f} ± {s:.3f} ({delta:+.3f})",
            va="center",
            ha="left",
            fontsize=9.1,
            color="#0C5653",
            fontweight="bold",
        )

    max_right = max(
        max(m + s for m, s in zip(base_means, base_stds)),
        max(m + s for m, s in zip(tuned_means, tuned_stds)),
    )
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.4)
    ax.set_xlim(0, max(1.18, max_right + 0.30))
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("5-Fold CV Macro-F1 (± SD, dev_df)", fontsize=10.2)
    ax.set_title(
        "Random Forest — Effect of Hyperparameter Tuning in 5-Fold CV",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", visible=False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor="#E0E4E8",
        fontsize=9.2,
    )
    return save_figure(fig, output_dir, "05_rf_baseline_vs_tuned_cv")


# =============================================================================
# HEAD-TO-HEAD COMPARISON PLOTS (Logistic Regression vs Random Forest)
# =============================================================================

def build_comparison_rows(lr_selected: list[dict], rf_selected: list[dict]) -> list[dict]:
    lr_map = {d["family"]: d for d in lr_selected}
    rf_map = {d["family"]: d for d in rf_selected}
    rows = []
    for fam in FAMILY_ORDER:
        if fam not in lr_map or fam not in rf_map:
            continue
        lr = lr_map[fam]
        rf = rf_map[fam]
        rows.append(
            {
                "family": fam,
                "lr_name": lr["name"],
                "rf_name": rf["name"],
                "lr_cv_mean": lr["cv_macro_f1"],
                "lr_cv_std": lr["cv_macro_std"],
                "rf_cv_mean": rf["cv_macro_f1"],
                "rf_cv_std": rf["cv_macro_std"],
                "delta_cv_rf_minus_lr": rf["cv_macro_f1"] - lr["cv_macro_f1"],
                "lr_test_macro_f1": lr["test_macro_f1"],
                "rf_test_macro_f1": rf["test_macro_f1"],
                "delta_test_rf_minus_lr": rf["test_macro_f1"] - lr["test_macro_f1"],
                "lr_test_acc": lr["test_acc"],
                "rf_test_acc": rf["test_acc"],
                "lr_folds": lr["fold_macro_f1"],
                "rf_folds": rf["fold_macro_f1"],
            }
        )
    return rows


def plot_comparison_cv(comp_rows: list[dict], output_dir: Path) -> Path:
    ordered = sorted(comp_rows, key=lambda r: max(r["lr_cv_mean"], r["rf_cv_mean"]))
    n = len(ordered)
    y = np.arange(n)
    height = 0.36

    fig, ax = plt.subplots(figsize=(10.8, 1.15 * n + 1.8))

    lr_m = [r["lr_cv_mean"] for r in ordered]
    lr_s = [r["lr_cv_std"] for r in ordered]
    rf_m = [r["rf_cv_mean"] for r in ordered]
    rf_s = [r["rf_cv_std"] for r in ordered]
    labels = [r["family"] for r in ordered]

    bars_lr = ax.barh(
        y + height / 2,
        lr_m,
        height=height,
        xerr=lr_s,
        color=COLOR_LOGREG,
        alpha=0.90,
        capsize=4,
        error_kw={"ecolor": "#1B325E", "elinewidth": 1.2},
        label="Logistic Regression (best CV)",
    )
    bars_rf = ax.barh(
        y - height / 2,
        rf_m,
        height=height,
        xerr=rf_s,
        color=COLOR_RF,
        alpha=0.90,
        capsize=4,
        error_kw={"ecolor": "#0C5653", "elinewidth": 1.2},
        label="Random Forest (best CV)",
    )

    ax.axvline(0.50, color="#9AA5B1", linestyle=":", linewidth=1.3, label="Random baseline (0.50)")

    for bar, m, s in zip(bars_lr, lr_m, lr_s):
        ax.text(m + s + 0.015, bar.get_y() + bar.get_height() / 2, f"{m:.3f} ± {s:.3f}", va="center", ha="left", fontsize=9.1, color="#1B325E", fontweight="bold")
    for bar, m, s in zip(bars_rf, rf_m, rf_s):
        ax.text(m + s + 0.015, bar.get_y() + bar.get_height() / 2, f"{m:.3f} ± {s:.3f}", va="center", ha="left", fontsize=9.1, color="#0C5653", fontweight="bold")

    max_right = max(max(m + s for m, s in zip(lr_m, lr_s)), max(m + s for m, s in zip(rf_m, rf_s)))
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.2, fontweight="bold")
    ax.set_xlim(0, max(1.12, max_right + 0.22))
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("5-Fold CV Macro-F1 (± SD, dev_df)", fontsize=10.4)
    ax.set_title(
        "Logistic Regression vs Random Forest — 5-Fold Cross-Validation Macro-F1",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", visible=False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#E0E4E8",
        fontsize=9.1,
    )
    return save_figure(fig, output_dir, "01_logreg_vs_rf_cv_macro_f1")


def plot_comparison_test(comp_rows: list[dict], output_dir: Path) -> Path:
    ordered = sorted(comp_rows, key=lambda r: max(r["lr_cv_mean"], r["rf_cv_mean"]), reverse=True)
    x = np.arange(len(ordered))
    width = 0.36

    fig, ax = plt.subplots(figsize=(10.5, 5.4))

    lr_t = [r["lr_test_macro_f1"] for r in ordered]
    rf_t = [r["rf_test_macro_f1"] for r in ordered]
    labels = [r["family"] + ("*" if r["family"] == "TF-IDF" else "") for r in ordered]

    b1 = ax.bar(x - width / 2, lr_t, width=width, color=COLOR_LOGREG, alpha=0.90, label="Logistic Regression")
    b2 = ax.bar(x + width / 2, rf_t, width=width, color=COLOR_RF, alpha=0.90, label="Random Forest")

    ax.bar_label(b1, fmt="%.3f", padding=4, fontsize=9.2, fontweight="bold", color="#1B325E")
    ax.bar_label(b2, fmt="%.3f", padding=4, fontsize=9.2, fontweight="bold", color="#0C5653")

    ax.axhline(0.50, color="#9AA5B1", linestyle=":", linewidth=1.3, label="Random baseline (0.50)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.2, fontweight="bold")
    ax.set_ylim(0, 0.90)
    ax.set_ylabel("Held-Out Test Macro-F1 (test_df, n = 152)", fontsize=10.4)
    ax.set_title(
        "Logistic Regression vs Random Forest — Held-Out Test Set Macro-F1",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="x", visible=False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#E0E4E8",
        fontsize=9.2,
    )
    fig.text(
        0.5,
        -0.13,
        "*Note: TF-IDF + Random Forest (0.760) has low CV (0.312) and high seed variance across random states (0.359–0.850).",
        ha="center",
        fontsize=8.5,
        color="#52606D",
        style="italic",
    )
    return save_figure(fig, output_dir, "02_logreg_vs_rf_test_macro_f1")


def plot_comparison_scatter_cv_vs_test(comp_rows: list[dict], output_dir: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8.8, 6.8))

    ax.plot([0.12, 0.90], [0.12, 0.90], linestyle="--", color="#9AA5B1", linewidth=1.2, label="Ideal consistency (Test = CV)")
    ax.axhline(0.50, color="#CBD2D9", linestyle=":", linewidth=1.0)
    ax.axvline(0.50, color="#CBD2D9", linestyle=":", linewidth=1.0)

    # Custom label offsets (with subtle leader lines for tightly clustered points)
    offsets = {
        ("TF-IDF", "LR"): (-6, 12),
        ("LSA", "LR"): (10, -14),
        ("GloVe", "LR"): (-72, -26),
        ("Word2Vec", "LR"): (-92, 10),
        ("BERT", "LR"): (-52, 12),
        ("TF-IDF", "RF"): (10, -4),
        ("LSA", "RF"): (10, -4),
        ("GloVe", "RF"): (10, 4),
        ("Word2Vec", "RF"): (16, -12),
        ("BERT", "RF"): (-20, -22),
    }

    for r in comp_rows:
        fam = r["family"]
        col = PALETTE.get(fam, "#334E68")
        ax.plot(
            [r["lr_cv_mean"], r["rf_cv_mean"]],
            [r["lr_test_macro_f1"], r["rf_test_macro_f1"]],
            color=col,
            alpha=0.35,
            linewidth=1.5,
            zorder=2,
        )
        ax.scatter(r["lr_cv_mean"], r["lr_test_macro_f1"], s=115, marker="o", color=col, edgecolor="white", linewidth=1.3, zorder=4)
        ax.scatter(r["rf_cv_mean"], r["rf_test_macro_f1"], s=125, marker="^", color=col, edgecolor="white", linewidth=1.3, zorder=4)

        dx, dy = offsets.get((fam, "LR"), (8, 6))
        arrow_lr = dict(arrowstyle="-", color=col, lw=0.8, alpha=0.55) if fam in ("GloVe", "Word2Vec") else None
        ax.annotate(
            f"{fam} (LR)",
            (r["lr_cv_mean"], r["lr_test_macro_f1"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold",
            color=col,
            arrowprops=arrow_lr,
        )
        dx, dy = offsets.get((fam, "RF"), (8, 6))
        arrow_rf = dict(arrowstyle="-", color=col, lw=0.8, alpha=0.55) if fam == "Word2Vec" else None
        ax.annotate(
            f"{fam} (RF)",
            (r["rf_cv_mean"], r["rf_test_macro_f1"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.6,
            fontweight="bold",
            color=col,
            arrowprops=arrow_rf,
        )

    # Marker legend (Classifier) + Color legend (Representation)
    clf_handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#334E68", markersize=9, label="Logistic Regression (LR)"),
        plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#334E68", markersize=9, label="Random Forest (RF)"),
        plt.Line2D([0], [0], linestyle="--", color="#9AA5B1", linewidth=1.3, label="Test = CV diagonal"),
    ]
    ax.legend(handles=clf_handles, loc="lower right", frameon=True, facecolor="white", edgecolor="#E0E4E8", fontsize=9.0)

    ax.set_xlim(0.12, 0.90)
    ax.set_ylim(0.15, 0.88)
    ax.set_xlabel("5-Fold CV Macro-F1 (dev_df, n = 714)", fontsize=10.4)
    ax.set_ylabel("Held-Out Test Macro-F1 (test_df, n = 152)", fontsize=10.4)
    ax.set_title(
        "Generalization Map: 5-Fold CV vs Held-Out Test (LR vs RF)",
        fontsize=12.0,
        fontweight="bold",
        pad=12,
    )
    return save_figure(fig, output_dir, "03_logreg_vs_rf_cv_vs_test_scatter")


def plot_comparison_delta(comp_rows: list[dict], output_dir: Path) -> Path:
    ordered = sorted(comp_rows, key=lambda r: max(r["lr_cv_mean"], r["rf_cv_mean"]))
    y = np.arange(len(ordered))
    labels = [r["family"] for r in ordered]
    d_cv = [r["delta_cv_rf_minus_lr"] for r in ordered]
    d_test = [r["delta_test_rf_minus_lr"] for r in ordered]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8), sharey=True, layout="constrained")

    for ax, vals, subtitle in [
        (ax1, d_cv, "Δ 5-Fold CV Macro-F1 (RF − LogReg)"),
        (ax2, d_test, "Δ Held-Out Test Macro-F1 (RF − LogReg)"),
    ]:
        colors = [COLOR_RF if v >= 0 else COLOR_LOGREG for v in vals]
        bars = ax.barh(y, vals, height=0.55, color=colors, alpha=0.90)
        ax.axvline(0.0, color="#334E68", linewidth=1.2)
        for bar, v in zip(bars, vals):
            offset = 0.012 if v >= 0 else -0.012
            ha = "left" if v >= 0 else "right"
            ax.text(
                v + offset,
                bar.get_y() + bar.get_height() / 2,
                f"{v:+.3f}",
                va="center",
                ha=ha,
                fontsize=9.3,
                fontweight="bold",
                color="#0C5653" if v >= 0 else "#1B325E",
            )
        lim = max(abs(min(vals)), abs(max(vals)), 0.15) + 0.09
        ax.set_xlim(-lim, lim)
        ax.set_title(subtitle, fontsize=11.0, fontweight="bold")
        ax.set_xlabel("Positive = Random Forest better  |  Negative = LogReg better", fontsize=9.1)
        ax.grid(axis="y", visible=False)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=10.2, fontweight="bold")

    legend_handles = [
        Patch(facecolor=COLOR_RF, alpha=0.90, label="Random Forest ahead (Δ > 0)"),
        Patch(facecolor=COLOR_LOGREG, alpha=0.90, label="Logistic Regression ahead (Δ < 0)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=True, facecolor="white", edgecolor="#E0E4E8", fontsize=9.3)
    fig.suptitle(
        "Performance Difference Between Classifiers Across Representations (RF − LogReg)",
        fontsize=12.4,
        fontweight="bold",
    )
    return save_figure(fig, output_dir, "04_logreg_vs_rf_delta_rf_minus_logreg")


def plot_comparison_per_fold(comp_rows: list[dict], output_dir: Path) -> Path:
    ordered = sorted(comp_rows, key=lambda r: max(r["lr_cv_mean"], r["rf_cv_mean"]), reverse=True)
    folds = np.arange(1, 6)

    fig, axes = plt.subplots(1, len(ordered), figsize=(3.4 * len(ordered) + 0.6, 3.9), sharey=True, layout="constrained")
    if len(ordered) == 1:
        axes = [axes]

    for ax, r in zip(axes, ordered):
        ax.plot(folds, r["lr_folds"], marker="o", linewidth=2.1, markersize=6, color=COLOR_LOGREG, label="Logistic Regression")
        ax.plot(folds, r["rf_folds"], marker="^", linewidth=2.1, markersize=6, color=COLOR_RF, linestyle="--", label="Random Forest")
        ax.axhline(0.50, color="#9AA5B1", linestyle=":", linewidth=1.0)
        ax.set_xticks(folds)
        ax.set_xticklabels([f"F{k}" for k in folds], fontsize=9.2)
        ax.set_ylim(0.0, 1.07)
        ax.set_title(
            f"{r['family']}\nLR={r['lr_cv_mean']:.3f} | RF={r['rf_cv_mean']:.3f}",
            fontsize=10.0,
            fontweight="bold",
            pad=6,
        )
        ax.set_xlabel("Fold", fontsize=9.2)

    axes[0].set_ylabel("Macro-F1 Score", fontsize=10.0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.07), ncol=2, frameon=True, facecolor="white", edgecolor="#E0E4E8", fontsize=9.5)
    fig.suptitle(
        "Per-Fold Stability Comparison: Logistic Regression vs Random Forest (5-Fold CV)",
        fontsize=12.2,
        fontweight="bold",
    )
    return save_figure(fig, output_dir, "05_logreg_vs_rf_per_fold_comparison")


# =============================================================================
# CSV EXPORTS & ORCHESTRATION
# =============================================================================

def save_single_summary_csv(selected: list[dict], output_dir: Path, filename: str) -> Path:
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
        if "base_cv_macro_f1" in d:
            row["baseline_cv_macro_f1_mean"] = d["base_cv_macro_f1"]
            row["baseline_cv_macro_f1_std"] = d["base_cv_macro_std"]
        for i, score in enumerate(d["fold_macro_f1"], start=1):
            row[f"fold_{i}_macro_f1"] = score
        rows.append(row)
    out_csv = output_dir / filename
    pd.DataFrame(rows).to_csv(out_csv, index=False, float_format="%.4f")
    return out_csv


def save_comparison_csv(comp_rows: list[dict], output_dir: Path) -> Path:
    flat = []
    for r in comp_rows:
        flat.append(
            {
                "representation_family": r["family"],
                "logreg_config": r["lr_name"],
                "rf_config": r["rf_name"],
                "logreg_cv_macro_f1": r["lr_cv_mean"],
                "logreg_cv_std": r["lr_cv_std"],
                "rf_cv_macro_f1": r["rf_cv_mean"],
                "rf_cv_std": r["rf_cv_std"],
                "delta_cv_rf_minus_logreg": r["delta_cv_rf_minus_lr"],
                "logreg_test_macro_f1": r["lr_test_macro_f1"],
                "rf_test_macro_f1": r["rf_test_macro_f1"],
                "delta_test_rf_minus_logreg": r["delta_test_rf_minus_lr"],
                "logreg_test_accuracy": r["lr_test_acc"],
                "rf_test_accuracy": r["rf_test_acc"],
            }
        )
    out_csv = output_dir / "logreg_vs_rf_comparison.csv"
    pd.DataFrame(flat).to_csv(out_csv, index=False, float_format="%.4f")
    return out_csv


def generate_all_graphs(
    logreg_notebook: Path = DEFAULT_LOGREG_NOTEBOOK,
    rf_notebook: Path = DEFAULT_RF_NOTEBOOK,
    output_dir: Path = DEFAULT_OUTPUT,
) -> dict[str, list[Path]]:
    configure_style()
    results: dict[str, list[Path]] = {}

    # 1. Logistic Regression graphs
    lr_selected: list[dict] = []
    if logreg_notebook.is_file():
        lr_dir = output_dir / "LogReg"
        lr_dir.mkdir(parents=True, exist_ok=True)
        lr_cv, lr_test, lr_tune = parse_notebook(logreg_notebook)
        lr_selected = select_best_logreg_per_representation(lr_cv, lr_test, lr_tune)

        saved_lr: list[Path] = [
            plot_cv_vs_test_macro_f1(lr_selected, lr_dir, "Logistic Regression"),
            plot_fold_heatmap(lr_selected, lr_dir, "Logistic Regression"),
        ]
        cm_lr = plot_test_confusion_matrices(lr_selected, lr_dir, "Logistic Regression")
        if cm_lr is not None:
            saved_lr.append(cm_lr)
        saved_lr.append(plot_f1_ai_vs_human(lr_selected, lr_dir, "Logistic Regression"))
        tune_lr = plot_c_tuning_curves(lr_tune, lr_dir)
        if tune_lr is not None:
            saved_lr.append(tune_lr)
        saved_lr.append(plot_logreg_ablation_progression(lr_cv, lr_tune, lr_dir))
        saved_lr.append(save_single_summary_csv(lr_selected, lr_dir, "logreg_results_summary.csv"))
        results["LogReg"] = saved_lr

    # 2. Random Forest graphs
    rf_selected: list[dict] = []
    if rf_notebook.is_file():
        rf_dir = output_dir / "RandomForest"
        rf_dir.mkdir(parents=True, exist_ok=True)
        rf_cv, rf_test, _ = parse_notebook(rf_notebook)
        rf_selected = select_best_rf_per_representation(rf_cv, rf_test)

        if rf_selected:
            saved_rf: list[Path] = [
                plot_cv_vs_test_macro_f1(rf_selected, rf_dir, "Random Forest"),
                plot_fold_heatmap(rf_selected, rf_dir, "Random Forest"),
            ]
            cm_rf = plot_test_confusion_matrices(rf_selected, rf_dir, "Random Forest")
            if cm_rf is not None:
                saved_rf.append(cm_rf)
            saved_rf.append(plot_f1_ai_vs_human(rf_selected, rf_dir, "Random Forest"))
            saved_rf.append(plot_rf_baseline_vs_tuned(rf_selected, rf_dir))
            saved_rf.append(save_single_summary_csv(rf_selected, rf_dir, "random_forest_results_summary.csv"))
            results["RandomForest"] = saved_rf

    # 3. Head-to-head comparison graphs (LogReg vs Random Forest)
    if lr_selected and rf_selected:
        comp_dir = output_dir / "Comparison"
        comp_dir.mkdir(parents=True, exist_ok=True)
        comp_rows = build_comparison_rows(lr_selected, rf_selected)
        saved_comp: list[Path] = [
            plot_comparison_cv(comp_rows, comp_dir),
            plot_comparison_test(comp_rows, comp_dir),
            plot_comparison_scatter_cv_vs_test(comp_rows, comp_dir),
            plot_comparison_delta(comp_rows, comp_dir),
            plot_comparison_per_fold(comp_rows, comp_dir),
            save_comparison_csv(comp_rows, comp_dir),
        ]
        results["Comparison"] = saved_comp

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate LogReg, RandomForest, and Comparison graphs.")
    parser.add_argument("--logreg-notebook", type=Path, default=DEFAULT_LOGREG_NOTEBOOK)
    parser.add_argument("--rf-notebook", type=Path, default=DEFAULT_RF_NOTEBOOK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    results = generate_all_graphs(args.logreg_notebook, args.rf_notebook, args.output)
    for group, paths in results.items():
        print(f"\n[{group}] Saved {len(paths)} files to {args.output / group}:")
        for p in paths:
            print(f"  - {p.name}")


if __name__ == "__main__":
    main()
