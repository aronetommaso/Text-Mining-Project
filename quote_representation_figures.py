"""Render Step 2 diagnostics from saved representation tables."""

from pathlib import Path

from author import save_figure
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd


BLUE, TEAL, ORANGE, PURPLE = "#2D5191", "#137D79", "#BA5B36", "#76569A"
PALETTE = (BLUE, TEAL, ORANGE, PURPLE, "#7C687A")
FAMILY_COLORS = {"Sparse": BLUE, "LSA": TEAL, "GloVe": ORANGE, "SentenceBERT": PURPLE}


def empirical_cdf(ax, values, label: str, color: str) -> None:
    ordered = np.sort(np.asarray(values))
    if len(ordered):
        ax.step(ordered, np.arange(1, len(ordered) + 1) / len(ordered), where="post", label=label, color=color)


def sparse_figures(source: Path, summary: pd.DataFrame, output: Path) -> None:
    frame = summary.loc[summary["family"].eq("Sparse")]
    ids = frame["representation_id"].tolist()
    features = {rid: pd.read_csv(source / f"{rid}_features.csv") for rid in ids}
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.3), layout="constrained")
    unigram = [int(features[rid]["ngram_size"].eq(1).sum()) for rid in ids]
    axes[0, 0].bar(ids, unigram, color=BLUE, label="Unigrams")
    axes[0, 0].bar(ids, frame["dimensions"] - unigram, bottom=unigram, color=TEAL, label="Bigrams")
    axes[0, 0].set(title="Vocabulary composition", ylabel="Features")
    axes[0, 0].legend(frameon=False)
    axes[0, 1].bar(ids, frame["density"], color=BLUE)
    axes[0, 1].set(title="Sparse matrix density", ylabel="Nonzero share of all cells")
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 0].bar(ids, frame["sparsity"], color=TEAL)
    axes[1, 0].set(title="Sparse matrix sparsity", ylabel="Zero share of all cells",
                   ylim=(min(.99, frame["sparsity"].min() - .001), 1))
    axes[1, 0].yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
    positions = np.arange(len(ids))
    for offset, statistic, label, color in [(-.17, "mean_nonzero_per_quote", "Mean", BLUE),
                                             (.17, "median_nonzero_per_quote", "Median", TEAL)]:
        axes[1, 1].bar(positions + offset, frame[statistic], width=.33, label=label, color=color)
    axes[1, 1].set(title="Nonzero features per quotation", ylabel="Features", xticks=positions, xticklabels=ids)
    axes[1, 1].legend(frameon=False)
    save_figure(fig, output, "01_sparse_matrix_properties")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for rid, color in zip(("R03", "R04", "R07", "R08", "R09"), PALETTE):
        empirical_cdf(axes[0, 0], features[rid]["document_frequency"], rid, color)
        empirical_cdf(axes[0, 1], features[rid]["idf_weight"], rid, color)
    axes[0, 0].set(title="Document frequency distribution", xlabel="Quotes containing a feature", xscale="log")
    axes[0, 1].set(title="Smoothed IDF distribution", xlabel="IDF weight")
    for ax in axes[0]:
        ax.set_ylabel("Cumulative share of features")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False)
    selected = pd.read_csv(source / "selected_term_weights.csv")
    selected_ids = ("R03", "R04", "R05")
    labels = selected.loc[selected["representation_id"].eq("R03"), "source_term"].tolist()
    positions = np.arange(len(labels))
    for offset, rid, color in zip((-.23, 0, .23), selected_ids, PALETTE):
        terms = selected.loc[selected["representation_id"].eq(rid)].set_index("source_term").reindex(labels)
        axes[1, 0].bar(positions + offset, terms["term_frequency"], width=.22, color=color, label=rid)
        axes[1, 1].bar(positions + offset, terms["mean_tfidf_weight"].fillna(0), width=.22, color=color, label=rid)
    axes[1, 0].set(title="Selected terms by raw frequency", ylabel="Occurrences", yscale="symlog", ylim=(0, None))
    axes[1, 1].set(title="Selected terms by mean TF-IDF", ylabel="Mean weight across all quotations")
    for ax in axes[1]:
        ax.set_xticks(positions, labels, rotation=42, ha="right")
        ax.legend(frameon=False)
    save_figure(fig, output, "02_document_frequency_and_feature_weighting")

    data = pd.read_csv(source / "min_df_sensitivity.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    for (rid, rows), color in zip(data.groupby("representation_id"), PALETTE):
        kind = "1–2 grams" if "bigrams" in rows["ngrams"].iat[0] else "unigrams"
        label = f"{rid} · {rows['variant'].iat[0]} {kind}"
        left.plot(rows["min_df"], rows["vocabulary_size"], "o-", label=label, color=color)
        right.plot(rows["min_df"], rows["zero_vectors"], "o-", label=label, color=color)
    left.set(title="Vocabulary under minimum DF filtering", ylabel="Retained features", yscale="log")
    right.set(title="Zero vectors under minimum DF filtering", ylabel="Quotations with zero vectors")
    right.yaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in (left, right):
        ax.set(xlabel="Minimum document frequency", xticks=[1, 2, 3, 5])
        ax.legend(frameon=False, fontsize=8)
    save_figure(fig, output, "03_minimum_document_frequency")


def lsa_figure(source: Path, output: Path) -> None:
    audit = pd.read_csv(source / "lsa_diagnostics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for (variant, rows), color in zip(audit.groupby("variant", sort=False), PALETTE):
        variance = pd.read_csv(source / f"{variant}_explained_variance.csv")
        axes[0].plot(variance["component"], variance["cumulative_explained_variance_ratio"], color=color, label=variant)
        axes[1].plot(rows["output_dimensions"], rows["cumulative_explained_variance_ratio"], "o-", color=color, label=variant)
        axes[2].plot(rows["output_dimensions"], rows["relative_reconstruction_error"], "o-", color=color, label=variant)
    axes[0].set(title="Cumulative explained variance", xlabel="SVD component", ylabel="Share of input variance")
    axes[1].set(title="Variance at selected dimensions", ylabel="Share of input variance")
    axes[2].set(title="Relative reconstruction error", ylabel="Error divided by input Frobenius norm")
    for ax in axes[1:]:
        ax.set(xlabel="Retained dimensions", xticks=[50, 100, 200])
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False)
    save_figure(fig, output, "04_lsa_variance_and_reconstruction")


def glove_figure(source: Path, output: Path) -> None:
    coverage = pd.read_csv(source / "coverage_by_quote.csv")
    lengths = pd.read_csv(source / "coverage_by_quote_length.csv")
    authors = pd.read_csv(source / "coverage_by_screened_author.csv")
    oov = pd.read_csv(source / "oov_terms.csv")
    selected = authors.loc[authors["variant"].eq("P4")].nlargest(4, "quotes")["author"].tolist()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.3), layout="constrained")
    for index, (variant, color) in enumerate(zip(("P4", "P5"), (BLUE, TEAL))):
        empirical_cdf(axes[0, 0], coverage.loc[coverage["variant"].eq(variant), "coverage"], variant, color)
        by_length = lengths.loc[lengths["variant"].eq(variant)]
        axes[0, 1].plot(by_length["quote_length_bin"], by_length["token_coverage"], "o-", color=color, label=variant)
        by_author = authors.loc[authors["variant"].eq(variant)].set_index("author").reindex(selected)
        axes[1, 0].scatter(by_author["token_coverage"], np.arange(len(selected)) + (index - .5) * .30,
                           color=color, label=variant, s=44, marker=("o", "s")[index])
    axes[0, 0].set(title="Per-quote vocabulary coverage", xlabel="Share of quote tokens covered", ylabel="Cumulative share of quotes")
    axes[0, 0].xaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 1].set(title="Coverage by quote length", xlabel="Quote length in P0 tokens", ylabel="Share of tokens covered")
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    sample_sizes = authors.loc[authors["variant"].eq("P4")].set_index("author")["quotes"]
    axes[1, 0].set_yticks(range(len(selected)), [f"{name} (n={sample_sizes[name]})" for name in selected])
    axes[1, 0].invert_yaxis()
    minimum = authors.loc[authors["author"].isin(selected), "token_coverage"].min()
    axes[1, 0].set(title="Coverage for selected screened authors", xlabel="Share of tokens covered",
                   xlim=(max(0, minimum - .003), 1.002))
    axes[1, 0].xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.legend(frameon=False)
    top = oov.loc[oov["variant"].eq("P4")].nlargest(10, "term_frequency")["term"].tolist()[::-1]
    for index, (variant, color) in enumerate(zip(("P4", "P5"), (BLUE, TEAL))):
        counts = oov.loc[oov["variant"].eq(variant)].set_index("term")["term_frequency"].reindex(top, fill_value=0)
        axes[1, 1].barh(np.arange(len(top)) + (index - .5) * .34, counts, height=.32, label=variant, color=color)
    axes[1, 1].set(title="Most frequent P4 out-of-vocabulary terms", xlabel="Occurrences", yticks=range(len(top)), yticklabels=top)
    axes[1, 1].legend(frameon=False)
    save_figure(fig, output, "05_glove_coverage_and_oov")


def sbert_figure(source: Path, output: Path) -> None:
    lengths = pd.read_csv(source / "model_token_lengths.csv")
    cases = pd.read_csv(source / "truncation_vs_chunking.csv")
    limit = lengths["sequence_limit"].iat[0]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.35), layout="constrained")
    axes[0].hist(lengths["model_subword_tokens"], bins=np.arange(0, lengths["model_subword_tokens"].max() + 26, 25),
                 color=BLUE, edgecolor="white", log=True)
    axes[0].axvline(limit, color=ORANGE, linestyle="--", label=f"{limit}-token limit")
    axes[0].set(title="MiniLM token lengths", xlabel="Subword tokens including special tokens", ylabel="Quotes (log scale)")
    axes[0].legend(frameon=False)
    counts = [len(lengths) - len(cases), len(cases)]
    bars = axes[1].bar(["Fits limit", "Requires truncation"], counts, color=[BLUE, ORANGE])
    axes[1].bar_label(bars, labels=[f"{n:,} ({n / len(lengths):.1%})" for n in counts], padding=4)
    axes[1].set(title="Quotation counts by token budget", ylabel="Quotes (log scale)", yscale="log",
                ylim=(.9, max(counts) * 2.4))
    for chunks, rows in cases.groupby("chunk_count"):
        axes[2].scatter(rows["model_subword_tokens"], rows["cosine_similarity"], s=29, label=f"{chunks} chunks")
    axes[2].set(title="Truncation versus chunking", xlabel="Untruncated subword tokens", ylabel="Cosine similarity")
    if len(cases):
        axes[2].legend(frameon=False)
    save_figure(fig, output, "06_sentence_bert_token_budget_and_chunking")


def unified_figure(summary: pd.DataFrame, source: Path, output: Path) -> None:
    frame = summary.sort_values("representation_id")
    ids = frame["representation_id"]
    colors = frame["family"].map(FAMILY_COLORS)
    fig, axes = plt.subplots(3, 2, figsize=(13, 9.5), layout="constrained")
    for ax, measure, title, ylabel, scale in (
            (axes[0, 0], "dimensions", "Representation dimensionality", "Dimensions", "log"),
            (axes[0, 1], "zero_vectors", "Zero vectors retained", "Quotations", "linear"),
            (axes[1, 1], "matrix_storage_bytes", "Approximate in-memory matrix size", "Mebibytes", "linear"),
            (axes[2, 0], "construction_seconds", "Per-matrix construction runtime", "Seconds", "log")):
        values = frame[measure] / (1024 ** 2 if measure == "matrix_storage_bytes" else 1)
        ax.bar(ids, values, color=colors)
        ax.set(title=title, ylabel=ylabel, yscale=scale)
        ax.tick_params(axis="x", labelrotation=55)
    axes[0, 1].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1, 0].plot(ids, frame["input_l2_norm_mean_nonzero"], "o-", color=BLUE, label="Before normalization")
    axes[1, 0].plot(ids, frame["output_l2_norm_mean_nonzero"], "s--", color=ORANGE, label="Stored main matrix")
    axes[1, 0].set(title="Vector norms before and after normalization", ylabel="Mean L2 norm of nonzero rows", yscale="log")
    axes[1, 0].tick_params(axis="x", labelrotation=55)
    axes[1, 0].legend(frameon=False)
    timings = pd.read_csv(source / "runtime_breakdown.csv")
    shared = timings.loc[timings["scope"].eq("shared")].groupby("family")["seconds"].sum().reindex(FAMILY_COLORS).dropna()
    axes[2, 1].bar(shared.index, shared, color=[FAMILY_COLORS[family] for family in shared.index])
    axes[2, 1].set(title="Shared preparation runtime", ylabel="Seconds", yscale="log")
    save_figure(fig, output, "07_unified_representation_audit")


def save_step2_figures(path: Path) -> None:
    output = path / "figures"
    output.mkdir(exist_ok=True)
    summary = pd.read_csv(path / "representation_summary.csv")
    families = set(summary["family"])
    style = {"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
             "font.size": 10, "axes.labelcolor": "#243347", "text.color": "#18283C"}
    with plt.rc_context(style):
        if "Sparse" in families:
            sparse_figures(path / "Sparse", summary, output)
        if "LSA" in families:
            lsa_figure(path / "LSA", output)
        if "GloVe" in families:
            glove_figure(path / "GloVe", output)
        if "SentenceBERT" in families:
            sbert_figure(path / "SentenceBERT", output)
        unified_figure(summary, path, output)
