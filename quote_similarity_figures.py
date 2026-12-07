"""English-language Step 3 figures assembled from the exported diagnostics."""

from pathlib import Path

from author import save_figure
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np
import pandas as pd


FAMILY_COLORS = {"Sparse": "#2D5191", "LSA": "#137D79", "GloVe": "#B65C32", "SentenceBERT": "#76569A"}
COLORS = ("#2D5191", "#137D79", "#B65C32", "#76569A", "#8C6733", "#AC557E", "#466F84")
PROFILES = ("R02", "R03", "R04", "R09", "R11", "R17", "R21")
REP_COLORS = {**dict(zip(PROFILES, COLORS)), "R10": "#689D70", "R14": "#86498B", "R16": "#9E742C", "R19": "#BC7D55"}
GROUPS = ("G1", "G2", "G3", "G4")


def load(out: Path, file: str) -> pd.DataFrame:
    return pd.read_csv(out / file)


def pairwise_figures(out: Path, figures: Path, family: dict) -> None:
    hist = load(out, "PairwiseSimilarity/similarity_histograms.csv")
    sim = load(out, "similarity_summary.csv").query("corpus_scope == 'Main common corpus'").set_index("representation_id")
    fig, grid = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    for ax, title, reps in zip(grid.ravel(), FAMILY_COLORS, [("R02", "R03", "R04", "R09"), ("R10", "R11", "R14"),
                                                          ("R16", "R17", "R19"), ("R21",)]):
        for rid in reps:
            d = hist.loc[hist.representation_id.eq(rid)]
            y = d.pairs / d.pairs.sum()
            ax.stairs(y, np.r_[d.bin_left, d.bin_right.iat[-1]], color=REP_COLORS[rid], label=rid)
        ax.set(title=title, xlabel="Cosine similarity", ylabel="Share of pairs per bin", xlim=(-1, 1), yscale="log", ylim=(1e-6, 1))
        ax.legend(frameon=False)
    save_figure(fig, figures, "01_cosine_distributions")
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    for rid, color in zip(PROFILES, COLORS):
        d = hist.loc[hist.representation_id.eq(rid)]
        left.plot(d.bin_right, d.pairs.cumsum() / d.pairs.sum(), color=color, label=rid)
    left.set(title="Empirical cosine cumulative distributions", xlabel="Cosine similarity (bin upper edge)",
             ylabel="Cumulative share of pairs", xlim=(-.75, 1))
    left.yaxis.set_major_formatter(PercentFormatter(1))
    left.legend(ncol=2, frameon=False)
    show = sim.drop(index="R20")
    right.bar(show.index, show.zero_similarity_fraction, color=[FAMILY_COLORS[family[rid]] for rid in show.index])
    right.set(title="Zero cosine pairs by representation", ylabel="Share of unordered pairs")
    right.tick_params(axis="x", labelrotation=60)
    right.yaxis.set_major_formatter(PercentFormatter(1))
    save_figure(fig, figures, "02_cosine_cdf_and_zero_pairs")


def neighborhood_figures(out: Path, figures: Path, family: dict) -> None:
    summary = load(out, "neighborhood_summary.csv")
    by10 = summary.query("k == 10 and representation_id != 'R20'")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    for rid, color in zip(PROFILES, COLORS):
        d = summary.loc[summary.representation_id.eq(rid)]
        axes[0].plot(d.k, d.mean_topk_similarity, "o-", label=rid, color=color)
    axes[0].set(title="Mean top-k cosine", xlabel="k", ylabel="Mean cosine across queries and ranks", xticks=[5, 10, 20])
    axes[0].legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.12))
    axes[1].bar(by10.representation_id, by10.reciprocal_edge_fraction,
                color=[FAMILY_COLORS[family[rid]] for rid in by10.representation_id])
    axes[1].set(title="Reciprocal top-10 links", ylabel="Share of directed edges also present in reverse")
    axes[1].tick_params(axis="x", labelrotation=60)
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    save_figure(fig, figures, "03_top_k_similarity_and_reciprocity")

    degree = load(out, "Neighborhoods/hubness_distribution.csv").query("k == 10")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), layout="constrained")
    for rid, color in zip(PROFILES, COLORS):
        d = degree.loc[degree.representation_id.eq(rid)]
        axes[0].step(d.occurrences, d.quotes.cumsum() / d.quotes.sum(), where="post", color=color, label=rid)
    axes[0].set(title="Incoming top-10 neighbor counts", xlabel="Number of times a quote is retrieved", ylabel="Cumulative share of quotes",
                xscale="symlog", xlim=(0, None))
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(ncol=2, frameon=False)
    axes[1].bar(by10.representation_id, by10.top_one_percent_hub_edge_share,
                color=[FAMILY_COLORS[family[rid]] for rid in by10.representation_id])
    axes[1].set(title="Neighbor concentration in the top 1% of hubs", ylabel="Share of all incoming top-10 edges")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].tick_params(axis="x", labelrotation=60)
    save_figure(fig, figures, "04_hubness")


def agreement_figure(out: Path, figures: Path) -> None:
    agreement = load(out, "representation_agreement.csv").query("k == 10")
    spearman = pd.read_csv(out / "RepresentationAgreement" / "spearman_matrix.csv", index_col=0)
    ids = spearman.index.tolist()
    positions = {rid: i for i, rid in enumerate(ids)}
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.5), layout="constrained")
    for ax, metric, title in zip(axes, ("overlap_mean", "positive_overlap_at_k_mean", "sampled_pair_spearman"),
                                 ("Mean Overlap@10", "Positive-only Overlap@10", "Matched-pair Spearman")):
        values = np.eye(len(ids))
        for row in agreement.itertuples():
            a, b = positions[row.representation_a], positions[row.representation_b]
            values[a, b] = values[b, a] = getattr(row, metric)
        minimum = min(0, values.min())
        im = ax.imshow(values, vmin=minimum, vmax=1, cmap="viridis")
        ax.set_xticks(range(len(ids)), ids, rotation=90, fontsize=7)
        ax.set_yticks(range(len(ids)), ids, fontsize=7)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=.75)
    save_figure(fig, figures, "05_representation_agreement")


def metadata_figures(out: Path, figures: Path) -> None:
    data = load(out, "metadata_similarity_summary.csv")
    reps = ("R04", "R11", "R17", "R21")
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    for ax, field, title in zip(axes, ("Tag overlap", "Author"), ("Shared tags and pairwise cosine", "Screened authors and pairwise cosine")):
        sample = data.loc[data.comparison.eq(field) & data.representation_id.isin(reps)]
        for offset, (label, rows), color in zip((-.17, .17), sample.groupby("pair_group", sort=False), COLORS):
            distances = rows.set_index("representation_id").reindex(reps)
            ax.bar(np.arange(len(reps)) + offset, distances["mean"], width=.32, label=label, color=color)
        ax.set(title=title, ylabel="Mean pairwise cosine", xticks=range(len(reps)), xticklabels=reps)
        ax.legend(frameon=False)
    save_figure(fig, figures, "06_tag_and_author_pair_similarity")

    groups = data.loc[data.comparison.eq("Author and theme")].copy()
    groups["group"] = groups.pair_group.str[:2]
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), layout="constrained")
    for ax, rid in zip(axes.ravel(), reps):
        color = REP_COLORS[rid]
        rows = groups.loc[groups.representation_id.eq(rid)].set_index("group").reindex(GROUPS)
        for position, row in enumerate(rows.itertuples()):
            ax.plot([row.p25, row.p75], [position, position], color=color, linewidth=4, alpha=.5)
        ax.scatter(rows["median"], range(4), color=color, marker="o", label="Median and IQR")
        ax.scatter(rows["length_and_author_balanced_mean"], range(4), color="#252E39", marker="D", s=20,
                   label="Length- and author-balanced mean")
        ax.set_yticks(range(4), GROUPS)
        ax.invert_yaxis()
        ax.set(title=rid, xlabel="Cosine similarity")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Same or different screened authors, with or without shared tags")
    save_figure(fig, figures, "07_author_theme_pair_groups")

    baseline = load(out, "random_baseline_summary.csv").query("k == 10 and metric == 'shared_tag_precision'")
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.45), layout="constrained")
    for ax, mode, color in zip(axes, ("All candidates", "Cross-author"), (COLORS[0], COLORS[1])):
        rows = baseline.loc[baseline["mode"].eq(mode)].set_index("representation_id").reindex(PROFILES)
        ax.bar(PROFILES, rows.observed, color=color, label="Exact retrieval")
        ax.axhline(rows.random_mean.iat[0], color="#202D3E", linestyle="--", label="Random mean")
        ax.axhspan(rows.random_p05.iat[0], rows.random_p95.iat[0], alpha=.22, color="#7D91A5", label="Random 5th–95th percentiles")
        ax.set(title=mode, ylabel="Macro shared-tag precision@10")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False, fontsize=8)
    save_figure(fig, figures, "08_thematic_retrieval_and_random_reference")


def linguistic_figures(out: Path, figures: Path) -> None:
    ling = load(out, "linguistic_sensitivity_summary.csv").query("k == 10")
    fig, axes = plt.subplots(2, 2, figsize=(13.1, 8.1), layout="constrained")
    neg = ling.loc[ling.analysis.eq("Negation") & ling.representation_id.isin(PROFILES)]
    for offset, (label, rows), color in zip((-.21, 0, .21), neg.groupby("group", sort=False), COLORS):
        values = rows.set_index("representation_id").reindex(PROFILES).mean_cosine
        axes[0, 0].bar(np.arange(len(PROFILES)) + offset, values, width=.19, label=label, color=color)
    axes[0, 0].set(title="Negation cohorts", ylabel="Mean top-10 cosine", xticks=range(len(PROFILES)), xticklabels=PROFILES)
    axes[0, 0].legend(frameon=False, fontsize=8)
    cont = load(out, "LinguisticSensitivity/not_feature_contribution.csv")
    axes[0, 1].bar(cont.representation_id, cont.dominant_not_pairs / cont.high_similarity_pairs, color=COLORS[2])
    axes[0, 1].set(title="Sparse pairs dominated by the ‘not’ coordinate", ylabel="Share of upper-tail shared-‘not’ pairs")
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(1))
    dialog = ling.loc[ling.analysis.eq("Dialogue") & ling.group.isin(["Affected", "Unaffected", "Cassandra Clare · affected",
                                                                      "J.K. Rowling · affected"])]
    groups = dialog.loc[dialog["mode"].eq("All candidates"), "group"].tolist()
    for offset, (mode, rows), color in zip((-.17, .17), dialog.groupby("mode", sort=False), COLORS):
        d = rows.set_index("group").reindex(groups)
        axes[1, 0].bar(np.arange(len(groups)) + offset, d.mean_overlap_at_k, width=.32, label=mode, color=color)
    axes[1, 0].set_xticks(range(len(groups)), [group.replace(" · ", "\n") for group in groups], fontsize=9)
    axes[1, 0].set(title="Dialogue trial · R04 to R05", ylabel="Mean Overlap@10", ylim=(0, 1.05))
    axes[1, 0].legend(frameon=False, fontsize=8)
    names = ling.loc[ling.analysis.eq("Fictional names") & ling["mode"].eq("All candidates")].set_index("representation_id").reindex(PROFILES)
    for offset, key, label, color in [(-.17, "shared_name_neighbor_rate", "Shared-name rate", COLORS[2]),
                                      (.17, "same_author_rate", "Same screened author", COLORS[3])]:
        axes[1, 1].bar(np.arange(len(PROFILES)) + offset, names[key], width=.32, label=label, color=color)
    axes[1, 1].set(title="Neighbors of character-name quotes", ylabel="Top-10 rate", xticks=range(len(PROFILES)), xticklabels=PROFILES)
    axes[1, 1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 1].legend(frameon=False, fontsize=8)
    save_figure(fig, figures, "09_linguistic_sensitivity")

    chunks = load(out, "linguistic_sensitivity_summary.csv").query("analysis == 'MiniLM chunking'")
    details = load(out, "LinguisticSensitivity/chunking_query_changes.csv").query("k == 10 and directly_chunked")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.35), layout="constrained")
    for (name, rows), color in zip(chunks.groupby("group", sort=False), COLORS):
        axes[0].plot(rows.k, rows.mean_overlap_at_k, "o-", color=color, label=name)
        axes[1].plot(rows.k, rows.changed_neighborhood_queries / rows.queries, "o-", color=color, label=name)
    axes[0].set(title="R20/R21 neighborhood overlap", ylabel="Mean Overlap@k", ylim=(0, 1.04))
    axes[1].set(title="Queries with changed membership", ylabel="Share of queries", ylim=(0, 1.04))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes[:2]:
        ax.set(xlabel="k", xticks=[5, 10, 20])
        ax.legend(frameon=False, fontsize=8)
    axes[2].scatter(details.overlap_at_k, details.delta_shared_tag_precision, s=22, color=COLORS[2])
    axes[2].axhline(0, color="#233247", linewidth=.8, linestyle="--")
    axes[2].set(title="Thematic changes for chunked queries", xlabel="Overlap@10", ylabel="Change in tag precision@10")
    save_figure(fig, figures, "10_minilm_chunking_neighborhoods")


def save_similarity_figures(out: Path) -> None:
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    families = {f"R{i:02d}": "Sparse" if i <= 9 else "LSA" if i <= 15 else "GloVe" if i <= 19 else "SentenceBERT"
                for i in range(1, 22)}
    style = {"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
             "font.size": 10, "axes.labelcolor": "#243347", "text.color": "#18283C"}
    with plt.rc_context(style):
        pairwise_figures(out, figures, families)
        neighborhood_figures(out, figures, families)
        agreement_figure(out, figures)
        metadata_figures(out, figures)
        linguistic_figures(out, figures)
