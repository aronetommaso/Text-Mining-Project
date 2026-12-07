"""Redraw Step 4 figures using saved coordinates and diagnostics."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd

from author import save_figure
from quote_preclustering import FOCUS, HEATMAP_THEMES, LABELS, PRIMARY


COLORS = dict(zip(PRIMARY, ("#546A82", "#146B82", "#944C84", "#377E53", "#AA521E", "#394CA5")))
AUTHOR_COLORS = ("#0072B2", "#D55E00", "#009E73", "#A74C80", "#A77C00", "#26435C", "#56A4BC", "#8A6145")
INK, GRAY = "#25394F", "#98A8B5"


def comparison(title, size=(12, 7)):
    fig, axes = plt.subplots(2, 3, figsize=size, layout="constrained")
    fig.suptitle(title, fontsize=15)
    return fig, axes.ravel()


def clean_scatter(ax, points, mask=None, color=INK):
    if mask is None:
        ax.scatter(*points.T, s=6, c=color, alpha=.49, linewidths=0)
    else:
        ax.scatter(*points[~mask].T, s=4, c=GRAY, alpha=.22, linewidths=0)
        ax.scatter(*points[mask].T, s=16, c=color, alpha=.86, linewidths=0)
    ax.set(xticks=[], yticks=[])


def rep_title(rid):
    return f"{rid}  {LABELS[rid]}"


def read_tables(source, *names):
    return [pd.read_csv(source / f"{name}.csv") for name in names]


def geometry_figures(source, out):
    geometry, spectra = read_tables(source, "geometry_summary", "Geometry/component_spectra")
    geometry = geometry.set_index("representation_id").loc[list(PRIMARY)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    x = np.arange(len(PRIMARY))
    axes[0].bar(x - .18, geometry.mean_pairwise_cosine, .36, label="Mean pairwise cosine", color="#44768E")
    axes[0].bar(x + .18, geometry.mean_vector_norm, .36, label="Mean unit-vector norm", color="#C87946")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].set(ylabel="Cosine or norm", ylim=(0, 1))
    axes[1].bar(x, geometry.first_two_variance_share, color=[COLORS[r] for r in PRIMARY], width=.63)
    axes[1].set(ylabel="Variance share", title="First two linear coordinates")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.set(xticks=x, xticklabels=PRIMARY)
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle("Directional concentration and linear projection variance")
    save_figure(fig, out, "01_geometry")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, family, ylabel in zip(axes, ("Uncentered singular energy", "Centered covariance variance"),
                                 ("Cumulative share of squared singular values", "Cumulative explained variance")):
        for rid, group in spectra.loc[spectra.spectrum.eq(family)].groupby("representation_id"):
            ax.plot(group.component, group.cumulative_fraction, label=rid, c=COLORS[rid], lw=2)
        ax.set(title=family, xlabel="Component", ylabel=ylabel, xscale="log")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False)
        ax.grid(alpha=.22)
    save_figure(fig, out, "02_component_spectra")


def projection_panels(out, coordinates, geometry):
    original = {}
    for method, heading, filename in (
        ("Linear", "Linear projections of the common quote corpus", "03_linear_projections"),
        ("UMAP", "Cosine UMAP of the common quote corpus", "04_umap_projections"),
    ):
        fig, axes = comparison(heading)
        for ax, rid in zip(axes, PRIMARY):
            select = coordinates.method.eq("UMAP")
            data = coordinates.loc[coordinates.representation_id.eq(rid) & coordinates.trial.eq("Baseline") &
                                   (select if method == "UMAP" else ~select)]
            points = data[["x", "y"]].to_numpy()
            clean_scatter(ax, points, color=COLORS[rid])
            ax.set_title(rep_title(rid))
            ax.set_aspect("equal", adjustable="datalim")
            if method == "UMAP":
                original[rid] = pd.DataFrame(points, index=data.canonical_quote_id, columns=["x", "y"])
            else:
                g = geometry.loc[rid]
                ax.set_xlabel(f"{g.linear_method}  •  {g.first_two_variance_share:.1%} variance")
        save_figure(fig, out, filename)
    return original


def multi_overlay(out, points, annotations, counts, kind, color, filename):
    counts = counts.query("annotation_type == @kind and quotes > 0")
    fig, axes = plt.subplots(len(counts), len(FOCUS), figsize=(10, 1.53 * len(counts) + .75),
                             squeeze=False, layout="constrained")
    titles = {"Theme": "Overlapping thematic tags on the same fitted UMAP maps",
              "Character": "Normalized character-name tokens on the same fitted UMAP maps"}
    fig.suptitle(titles[kind])
    for row, item in enumerate(counts.itertuples()):
        mask = annotations[f"{kind.lower()}::{item.annotation}"].to_numpy()
        for col, rid in enumerate(FOCUS):
            ax = axes[row, col]
            clean_scatter(ax, points[rid], mask, color)
            if row == 0:
                ax.set_title(rep_title(rid), fontsize=10)
            if col == 0:
                ax.set_ylabel(f"{item.annotation}\n(n={item.quotes})", rotation=0, ha="right", va="center", labelpad=9)
    save_figure(fig, out, filename)


def metadata_figures(out, points, annotations, counts):
    multi_overlay(out, points, annotations, counts, "Theme", "#9E431C", "05_theme_overlays")
    authors = counts.query("annotation_type == 'Author'")
    fig, axes = comparison("Selected screened authors on the same fitted UMAP maps", (12, 7.6))
    for ax, rid in zip(axes, PRIMARY):
        clean_scatter(ax, points[rid], np.zeros(len(annotations), dtype=bool))
        for palette, item in zip(AUTHOR_COLORS, authors.itertuples()):
            mask = annotations[f"author::{item.annotation}"].to_numpy()
            ax.scatter(*points[rid][mask].T, color=palette, s=13, alpha=.82, linewidths=0)
        ax.set_title(rep_title(rid))
    handles = [Line2D([], [], marker="o", linestyle="", color=c, label=f"{item.annotation} ({item.quotes})")
               for c, item in zip(AUTHOR_COLORS, authors.itertuples())]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
    save_figure(fig, out, "06_author_overlays")

    multi_overlay(out, points, annotations, counts, "Character", "#8F3176", "07_character_overlays")
    fig, axes = comparison("Original quotation length on the same fitted UMAP maps")
    length = annotations.word_tokens.to_numpy()
    norm = LogNorm(vmin=max(1, length.min()), vmax=length.max())
    order = np.argsort(length)
    for ax, rid in zip(axes, PRIMARY):
        view = ax.scatter(*points[rid][order].T, c=length[order], norm=norm, cmap="viridis", s=8, linewidths=0)
        ax.set(title=rep_title(rid), xticks=[], yticks=[])
    fig.colorbar(view, ax=axes, shrink=.78, label="Original word-token count (log scale)")
    save_figure(fig, out, "08_length_overlays")


def heatmap_figures(source, out):
    samples, cosines = read_tables(source, "SimilarityHeatmaps/sample_rows", "SimilarityHeatmaps/sample_cosines")
    for suffix, name in (("a_tags", "Thematic tags"), ("b_authors", "Screened authors"), ("c_random", "Random corpus")):
        rows = samples.loc[samples["sample"].eq(name)].sort_values("position")
        matched = cosines.loc[cosines["sample"].eq(name)]
        fig, axes = comparison(f"Original-space cosine similarity • {name} sample ({len(rows)} quotes)", (11.5, 8.3))
        axes[0].set_box_aspect(1)
        for ax, rid in zip(axes, PRIMARY):
            matrix = matched.loc[matched.representation_id.eq(rid)].pivot(index="row_position", columns="column_position",
                                                                         values="cosine_similarity")
            image = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r", interpolation="nearest")
            ax.set(title=rep_title(rid), xticks=[], yticks=[])
            if name == "Screened authors":
                labels = rows.screened_author.to_numpy()
                for i in np.flatnonzero(labels[1:] != labels[:-1]) + .5:
                    ax.axhline(i, color=INK, linewidth=.55)
                    ax.axvline(i, color=INK, linewidth=.55)
            if name == "Thematic tags":
                inset = ax.inset_axes([0, -.145, 1, .12])
                membership = [set(str(t).split(" | ")) for t in rows.tags]
                strip = np.array([[tag in values for values in membership] for tag in HEATMAP_THEMES])
                inset.imshow(strip, cmap="Greys", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
                inset.set(xticks=[], yticks=np.arange(len(HEATMAP_THEMES)), yticklabels=HEATMAP_THEMES)
                inset.tick_params(axis="y", labelsize=6, length=0, pad=2)
        if name == "Screened authors":
            authors = list(dict.fromkeys(rows.screened_author))
            fig.supxlabel("Row and column blocks in order  •  " + "  /  ".join(authors), fontsize=9)
        fig.colorbar(image, ax=axes, shrink=.65, label="Cosine similarity (shared scale)")
        save_figure(fig, out, f"09{suffix}_cosine_heatmaps")


def density_figures(source, out, points, annotations):
    (data,) = read_tables(source, "LocalDensity/quote_distances")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained", sharex=True, sharey=True)
    for ax, (k, group) in zip(axes.ravel(), data.groupby("k")):
        for rid, items in group.groupby("representation_id"):
            values = np.sort(items.kth_distance)
            ax.plot(np.linspace(0, 1, len(values)), values, c=COLORS[rid], lw=1.7, label=rid)
        ax.set(title=f"k = {k}", ylabel="Cosine distance", xlabel="Fraction of quotes in sorted order")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=6, frameon=False)
    fig.suptitle("Sorted distances to the kth original-space neighbor")
    save_figure(fig, out, "10_k_distance_curves")

    ten = data.query("k == 10").set_index(["representation_id", "canonical_quote_id"])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    for ax, column, label in zip(axes, ("kth_distance", "mean_distance"),
                                 ("Distance to the 10th neighbor", "Mean distance to the first 10 neighbors")):
        for rid in PRIMARY:
            values = np.sort(ten.loc[rid, column].to_numpy())
            ax.step(values, np.arange(1, len(values) + 1) / len(values), where="post", label=rid, c=COLORS[rid])
        ax.set(xlabel=label, ylabel="Cumulative fraction of quotes")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.2)
    axes[0].legend(loc="upper left", frameon=False, ncol=2)
    save_figure(fig, out, "11a_local_distance_distributions")

    fig, axes = comparison("Original-space 10th-neighbor distance overlaid on UMAP")
    norm = Normalize(vmin=ten.kth_distance.min(), vmax=ten.kth_distance.max())
    for ax, rid in zip(axes, PRIMARY):
        distance = ten.loc[rid, "kth_distance"].reindex(annotations.canonical_quote_id).to_numpy()
        order = np.argsort(distance)
        view = ax.scatter(*points[rid][order].T, c=distance[order], norm=norm, cmap="magma", s=8, linewidths=0)
        ax.set(title=rep_title(rid), xticks=[], yticks=[])
    fig.colorbar(view, ax=axes, shrink=.78, label="Cosine distance (shared scale)")
    save_figure(fig, out, "11b_local_distance_overlays")

    fig, axes = comparison("Quotation length and original-space 10th-neighbor distance")
    for ax, rid in zip(axes, PRIMARY):
        distance = ten.loc[rid, "kth_distance"].reindex(annotations.canonical_quote_id)
        ax.scatter(annotations.word_tokens, distance, c=COLORS[rid], s=7, alpha=.23, linewidths=0)
        bands = pd.cut(annotations.word_tokens, [0, 5, 10, 20, 35, 55, 85, np.inf])
        data = pd.DataFrame(dict(length=annotations.word_tokens, distance=distance.to_numpy()))
        medians = data.groupby(bands, observed=True).median()
        ax.plot(medians.length, medians.distance, c="#132436", lw=1.5, marker="o", ms=3)
        ax.set(title=rep_title(rid), xscale="log", xlabel="Original word-token count", ylabel="Cosine distance")
        ax.grid(alpha=.15)
    save_figure(fig, out, "11c_length_and_local_distance")


def graph_figure(source, out):
    (graph,) = read_tables(source, "graph_diagnostics")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained", sharex=True)
    configs = (("largest_component_share", "Largest component share", True),
               ("components", "Connected components", False), ("isolated_nodes", "Isolated node share", True))
    for row, kind in enumerate(("Directed", "Mutual")):
        for col, (metric, label, percent) in enumerate(configs):
            ax = axes[row, col]
            for (rid, mode), group in graph.query("graph == @kind").groupby(["representation_id", "edge_filter"]):
                group = group.sort_values("k")
                y = group[metric] / group.nodes if metric == "isolated_nodes" else group[metric]
                ax.plot(group.k, y, marker="o" if mode == "All ranks" else None, ms=4, c=COLORS[rid],
                        linestyle="-" if mode == "All ranks" else "--", lw=1.6)
            ax.set(title=f"{kind} • {label}", xlabel="k", xticks=[5, 10, 20])
            if kind == "Directed" and metric == "largest_component_share":
                ax.set_ylim(.995, 1.00035)
                ax.set_yticks([.995, .9975, 1])
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
            elif kind == "Directed" and metric == "isolated_nodes":
                ax.set_ylim(0, .01)
                ax.set_yticks([0, .005, .01])
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
            elif kind == "Directed":
                ax.set_ylim(bottom=.75)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            elif percent:
                ax.set_ylim(0, 1.02)
                ax.yaxis.set_major_formatter(PercentFormatter(1))
            else:
                ax.set_yscale("log")
            ax.grid(alpha=.2)
    handles = [Line2D([], [], color=COLORS[r], label=r) for r in PRIMARY]
    handles += [Line2D([], [], color=INK, label="All ranks"), Line2D([], [], color=INK, linestyle="--", label="Positive cosine")]
    fig.legend(handles=handles, loc="outside lower center", ncol=8, frameon=False, fontsize=9)
    fig.suptitle("KNN graph connectivity with a positive-similarity sensitivity check")
    save_figure(fig, out, "12_graph_connectivity")


def quality_figures(source, out):
    quality, trials = read_tables(source, "projection_quality", "umap_sensitivity")
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained", sharey="row")
    base = quality.query("trial == 'Baseline'")
    x = np.arange(len(PRIMARY))
    for col, k in enumerate((5, 10, 20)):
        selected = base.query("k == @k")
        for ax, column, title in zip(axes[:, col], ("trustworthiness", "neighbor_overlap"),
                                     ("Trustworthiness", "Original neighbors retained")):
            linear = selected.loc[selected.method.ne("UMAP")].set_index("representation_id")[column]
            umap = selected.loc[selected.method.eq("UMAP")].set_index("representation_id")[column]
            ax.bar(x - .17, linear.loc[list(PRIMARY)], width=.34, color="#798EA7", label="Linear")
            ax.bar(x + .17, umap.loc[list(PRIMARY)], width=.34, color="#275578", label="UMAP")
            ax.set(title=f"{title} at k={k}", xticks=x, xticklabels=PRIMARY, ylim=(0, 1))
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", alpha=.2)
    axes[0, 0].legend(frameon=False, loc="lower left")
    save_figure(fig, out, "13_projection_quality")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3), layout="constrained", sharey=True)
    by_k = trials.query("k == 10")
    labels = by_k.loc[by_k.representation_id.eq(FOCUS[0]), "trial"].tolist()
    x = np.arange(len(labels))
    for ax, rid in zip(axes, FOCUS):
        group = by_k.loc[by_k.representation_id.eq(rid)].set_index("trial").loc[labels]
        for column, title, marker in (("baseline_projection_overlap", "Overlap with baseline UMAP", "o"),
                                      ("neighbor_overlap", "Overlap with original space", "s"),
                                      ("trustworthiness", "Trustworthiness", "^")):
            ax.plot(x, group[column], marker=marker, markersize=4, lw=1.5, label=title)
        ax.set(title=rep_title(rid), xticks=x, xticklabels=labels, ylim=(0, 1.05))
        ax.tick_params(axis="x", labelrotation=55)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("UMAP stability when changing one setting at a time (k = 10)")
    save_figure(fig, out, "14_umap_sensitivity")


def save_preclustering_figures(source: Path) -> None:
    out = source / "figures"
    geometry, coordinates, annotations, counts = read_tables(source, "geometry_summary", "projection_coordinates",
                                                             "MetadataOverlays/annotations", "MetadataOverlays/annotation_counts")
    geometry_figures(source, out)
    maps = projection_panels(out, coordinates, geometry.set_index("representation_id"))
    points = {rid: frame.loc[annotations.canonical_quote_id].to_numpy() for rid, frame in maps.items()}
    metadata_figures(out, points, annotations, counts)
    heatmap_figures(source, out)
    density_figures(source, out, points, annotations)
    graph_figure(source, out)
    quality_figures(source, out)
