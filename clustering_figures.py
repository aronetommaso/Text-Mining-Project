"""Render clustering comparisons from persisted experiment and interpretation artifacts."""

import json

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram
from wordcloud import WordCloud

from author import save_figure
from clustering_experiments import assignment, rank_results


COLORS = ("#275578", "#2C8373", "#9C4B4B", "#947B32", "#766399", "#3984A5")
CLUSTER_COLORS = (*plt.get_cmap("tab20").colors, *plt.get_cmap("tab20b").colors)


def cluster_color(group):
    return "#9EA9B4" if group < 0 else CLUSTER_COLORS[int(group) % len(CLUSTER_COLORS)]


def short(label):
    parts = str(label).split("-")
    return f"{parts[0]} {parts[1][-4:]} {parts[-1][:3]}" if len(parts) == 3 else str(label)


def heatmap(ax, values, title, *, scale=None, cmap="viridis", annotate=False):
    data = np.ma.masked_invalid(values.to_numpy(dtype=float))
    palette = plt.get_cmap(cmap).copy()
    palette.set_bad("#E5E8EB")
    im = ax.imshow(data, aspect="auto", interpolation="nearest", cmap=palette,
                   vmin=scale[0] if scale else None, vmax=scale[1] if scale else None)
    ax.set(title=title, xticks=range(len(values.columns)), yticks=range(len(values.index)),
           xticklabels=[short(x) for x in values.columns], yticklabels=[short(x) for x in values.index])
    ax.tick_params(axis="x", labelrotation=50, labelsize=8)
    ax.tick_params(axis="y", labelsize=8)
    if annotate and data.size <= 85:
        norm = im.norm
        for (i, j), value in np.ndenumerate(values.to_numpy(dtype=float)):
            color = "black" if not np.isfinite(value) or norm(value) > .62 else "white"
            ax.text(j, i, f"{value:.2f}" if np.isfinite(value) else "—", ha="center", va="center", color=color, fontsize=8)
    return im


def curves_and_winners(results, out, approach):
    pool = results if approach == "A" else results.loc[results.threshold.eq(5)]
    ranked = rank_results(pool)
    if ranked.empty:
        return
    k_rows = pool.loc[pool.requested_k.notna()].copy()
    if not k_rows.empty:
        k_rows["family"] = np.where(k_rows.algorithm.eq("HAC"),
                                    "HAC " + k_rows.variant + " " + k_rows.fit_metric, k_rows.algorithm)
        families = sorted(k_rows.family.unique())
        lo = min(0, k_rows.primary_silhouette.min())
        hi = max(.01, k_rows.primary_silhouette.max())
        rows = (len(families) + 2) // 3
        fig, axes = plt.subplots(rows, 3, squeeze=False, figsize=(13, 3.2 * rows), layout="constrained")
        handles = {}
        for ax, family in zip(axes.flat, families):
            group = k_rows.loc[k_rows.family.eq(family)]
            for j, (rep, values) in enumerate(group.groupby("representation")):
                curve = values.groupby("requested_k").primary_silhouette.max()
                line, = ax.plot(curve.index, curve, marker=".", color=COLORS[j % len(COLORS)], label=short(rep),
                                linestyle="--" if j >= len(COLORS) else "-")
                handles[short(rep)] = line
            ax.set(title=family, xlabel="Number of clusters", ylabel="Silhouette", ylim=(lo - .02, hi + .03))
            ax.grid(alpha=.2)
        for ax in list(axes.flat)[len(families):]:
            ax.axis("off")
        fig.legend(handles.values(), handles.keys(), loc="outside lower center", ncol=min(6, len(handles)), fontsize=8)
        fig.suptitle("Silhouette versus cluster count" + (f" · minimum five quotes · up to {pool.observations.max()} authors" if approach != "A" else ""))
        save_figure(fig, out, "01_silhouette_vs_k")

        fig, axes = plt.subplots(rows, 3, squeeze=False, figsize=(13, 3.4 * rows), layout="constrained")
        for ax, family in zip(axes.flat, families):
            group = k_rows.loc[k_rows.family.eq(family)]
            view = group.pivot_table(index="representation", columns="requested_k", values="primary_silhouette",
                                     aggfunc="max", dropna=False)
            view.columns = view.columns.astype(int)
            im = heatmap(ax, view, family, scale=(lo, hi))
            if len(view.columns) > 16:
                ax.set_xticks(np.arange(0, len(view.columns), 3), view.columns[::3])
        for ax in list(axes.flat)[len(families):]:
            ax.axis("off")
        fig.colorbar(im, ax=list(axes.flat), label="Silhouette", shrink=.6)
        fig.suptitle("Silhouette grids · gray indicates an undefined or unavailable score")
        save_figure(fig, out, "02_representation_k")

    best = ranked.drop_duplicates(["representation", "algorithm"])
    grid = best.pivot(index="representation", columns="algorithm", values="primary_silhouette")
    fig, axes = plt.subplots(1, 2, figsize=(12, max(4.5, len(grid) * .34 + 2)), layout="constrained")
    im = heatmap(axes[0], grid, "Best silhouette by representation and algorithm", annotate=True)
    fig.colorbar(im, ax=axes[0], label="Primary silhouette", shrink=.7)
    values = best.pivot(index="representation", columns="algorithm", values="clusters")
    heatmap(axes[1], values, "Clusters in best configurations", annotate=True, cmap="cividis")
    save_figure(fig, out, "03_best_configurations")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for j, (label, group) in enumerate(ranked.groupby("algorithm")):
        assignments = group.drop_duplicates("representation")
        axes[0].scatter(assignments.coverage, assignments.primary_silhouette, c=COLORS[j % len(COLORS)], label=label)
        complement = "jensen_shannon_silhouette" if approach == "C" else "euclidean_silhouette"
        axes[1].scatter(assignments[complement], assignments.primary_silhouette, c=COLORS[j % len(COLORS)])
    axes[0].set(xlabel="Assigned coverage", ylabel="Primary silhouette", title="Best configurations")
    axes[1].set(xlabel="Complementary silhouette", ylabel="Primary silhouette", title="Distance comparison")
    axes[0].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(alpha=.21)
    save_figure(fig, out, "04_silhouette_comparisons")

    if approach != "A":
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        complete = rank_results(results)
        for j, (rid, part) in enumerate(complete.groupby("representation")):
            bests = part.drop_duplicates("threshold").sort_values("threshold")
            ax.plot(bests.threshold, bests.primary_silhouette, marker="o", c=COLORS[j % len(COLORS)], label=short(rid))
        sizes = results.groupby("threshold").observations.agg(["min", "max"])
        labels = [f"{i}\n{lo}–{hi} authors" if lo != hi else f"{i}\n{hi} authors" for i,lo,hi in sizes.itertuples()]
        ax.set(xticks=sizes.index, xticklabels=labels, xlabel="Minimum valid quotes", ylabel="Best silhouette",
               title="Selection by author eligibility threshold")
        ax.legend(ncol=2, fontsize=8, loc="best")
        save_figure(fig, out, "05_threshold_selection")


def density_figures(results, out, approach):
    subset = results.loc[results.algorithm.isin(["DBSCAN", "HDBSCAN"]) & results.status.isin(["valid", "degenerate"])]
    if subset.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained", sharey=True)
    for ax, kind in zip(axes, ("DBSCAN", "HDBSCAN")):
        data = subset.loc[subset.algorithm.eq(kind)]
        for j, (rep, group) in enumerate(data.groupby("representation")):
            ax.scatter(group.coverage, group.primary_silhouette, s=12, alpha=.56, color=COLORS[j % len(COLORS)],
                       label=short(rep))
        for x in (.5, .75, .9):
            ax.axvline(x, linestyle="--", c="gray", alpha=.4)
        ax.set(title=kind, xlabel="Assigned coverage", ylabel="Primary silhouette")
        if data.representation.nunique() <= 9 and not data.empty:
            ax.legend(frameon=False, fontsize=7, ncol=2)
    save_figure(fig, out, "06_density_coverage")
    for kind in ("DBSCAN", "HDBSCAN"):
        data = subset.loc[subset.algorithm.eq(kind)]
        if data.empty:
            continue
        winner = data.sort_values("primary_silhouette", ascending=False).iloc[0]
        data = data.loc[data.representation.eq(winner.representation) & data.threshold.eq(winner.threshold) &
                        data.fit_metric.eq(winner.fit_metric)].copy()
        params = data.hyperparameters.map(json.loads)
        data["min_samples"] = params.map(lambda row: row["min_samples"])
        parameter = "eps" if kind == "DBSCAN" else "min_cluster_size"
        data[parameter] = params.map(lambda row: row[parameter])
        if kind == "DBSCAN":
            data[parameter] = data.groupby("min_samples")[parameter].rank().astype(int)
            data = data.rename(columns={"eps": "Epsilon order"})
            parameter = "Epsilon order"
        fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), layout="constrained")
        for ax, metric in zip(axes, ("primary_silhouette", "noise_fraction", "clusters")):
            grid = data.pivot_table(index="min_samples", columns=parameter, values=metric, aggfunc="first", dropna=False)
            im = heatmap(ax, grid, metric.replace("_", " ").capitalize(), annotate=True)
            ax.set(xlabel=parameter.replace("_", " "), ylabel="Minimum samples")
            fig.colorbar(im, ax=ax, shrink=.65)
        fig.suptitle(f"{kind} parameter grid · {short(winner.representation)} · {int(winner.observations)} observations")
        save_figure(fig, out, f"07_{kind.lower()}_parameter_grid")


def selected_figures(stage, out, results, approach):
    detail_path = stage / "detail_finalists.csv"
    if not detail_path.is_file():
        return
    detail = pd.read_csv(detail_path)
    if not len(detail):
        return
    if approach != "A":
        detail = detail.loc[detail.threshold.eq(5)].nlargest(3, "primary_silhouette")
    fig, axes = plt.subplots(len(detail), 3, figsize=(12, max(3.1, 3.1 * len(detail))), squeeze=False, layout="constrained")
    coordinates_file = stage / "Interpretation" / ("quote_umap.csv" if approach == "A" else "author_coordinates.csv")
    coordinates = pd.read_csv(coordinates_file) if coordinates_file.is_file() else pd.DataFrame()
    for row_axes, row in zip(axes, detail.to_dict("records")):
        saved = assignment(stage, row)
        labels, sil = saved["labels"], saved["silhouette"]
        groups, sizes = np.unique(labels[labels >= 0], return_counts=True)
        a, b, c = row_axes
        offset = 0
        for group in groups:
            scores = np.sort(sil[labels == group])
            vertical = np.arange(offset, offset + len(scores))
            a.fill_betweenx(vertical, 0, scores, color=cluster_color(group))
            offset += len(scores) + 2
        a.axvline(row["primary_silhouette"], c="#101D2D", ls="--", lw=1.1)
        a.set(title=f"{short(row['representation'])} · {row['algorithm']}", xlabel="Individual silhouette", ylabel="Observations")
        b.bar(groups, sizes, color=[cluster_color(group) for group in groups])
        parameters = json.loads(row["hyperparameters"])
        subtitle = f"K={len(groups)}" if "k" in parameters else f"min. samples={parameters['min_samples']}"
        if "eps" in parameters:
            subtitle += f", eps={parameters['eps']:.3g}"
        elif "min_cluster_size" in parameters:
            subtitle += f", min. size={parameters['min_cluster_size']}"
        b.set(title=f"{subtitle} · {int(row['assigned'])}/{len(labels)} assigned", xlabel="Cluster", ylabel="Observations")
        if not coordinates.empty:
            id_name = "canonical_quote_id" if approach == "A" else "author_id"
            rep_name = "representation_id" if approach == "A" else "representation"
            points = coordinates.loc[coordinates[rep_name].eq(row["representation"])].set_index(id_name).loc[saved["ids"]]
            for group in np.unique(labels):
                ind = labels == group
                c.scatter(points.x[ind], points.y[ind], s=9 if approach == "A" else 19, alpha=.65,
                          color=cluster_color(group), linewidths=0)
            c.set(title="Existing quote UMAP" if approach == "A" else "Author linear projection", xticks=[], yticks=[])
        else:
            c.axis("off")
    save_figure(fig, out, "08_selected_partitions")

    trees = results.loc[results.algorithm.eq("HAC") & results.status.eq("valid")]
    if approach != "A":
        trees = trees.loc[trees.threshold.eq(5)]
    trees = trees.sort_values("primary_silhouette", ascending=False).drop_duplicates("representation").head(3)
    if len(trees):
        fig, axes = plt.subplots(1, len(trees), figsize=(4.8 * len(trees), 3.6), squeeze=False, layout="constrained")
        for ax, row in zip(axes.flat, trees.itertuples()):
            with np.load(stage / row.hierarchy_path, allow_pickle=False) as data:
                dendrogram(data["linkage"], truncate_mode="lastp", p=14, ax=ax, leaf_font_size=7)
            ax.set(title=f"{short(row.representation)} · {row.variant} · n={row.observations}", ylabel="Merge distance")
        save_figure(fig, out, "09_hac_dendrograms")
    return detail


def interpretation_figures(stage, out, approach, selected):
    if selected is None or selected.empty:
        return
    chosen = selected.iloc[0]
    eid = chosen.experiment_id
    if approach == "A":
        annotations = pd.read_csv(stage / "Interpretation" / "cluster_annotations.csv").query("experiment_id == @eid")
        terms = pd.read_csv(stage / "Interpretation" / "discriminative_terms.csv").query("experiment_id == @eid")
        inter = pd.read_csv(stage / "Interpretation" / "intercluster_similarity.csv").query("experiment_id == @eid")
        fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
        for ax, key in zip(axes, ("Tag", "Author")):
            part = annotations.loc[annotations.annotation_type.eq(key)]
            keep = part.groupby("annotation")["count"].sum().nlargest(12).index
            grid = part.loc[part.annotation.isin(keep)].pivot(index="cluster", columns="annotation", values="share").fillna(0)
            if not grid.empty:
                im = heatmap(ax, grid, f"Cluster × {key.lower()} share")
                fig.colorbar(im, ax=ax, shrink=.6)
        im = heatmap(axes[2], inter.pivot(index="cluster_a", columns="cluster_b", values="medoid_cosine"),
                     "Medoid cosine similarity", scale=(-1, 1), cmap="RdBu_r")
        fig.colorbar(im, ax=axes[2], shrink=.6)
        save_figure(fig, out, "10_quote_cluster_metadata")
        many = terms.cluster.value_counts().index[:6]
        if len(many):
            fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
            for ax, label in zip(axes.flat, many):
                group = terms.loc[terms.cluster.eq(label)].nlargest(8, "weight").sort_values("weight")
                ax.barh(group.term, group.weight, color=COLORS[int(label) % len(COLORS)])
                ax.set(title=f"Cluster {label}", xlabel="Class-based TF-IDF")
            for ax in list(axes.flat)[len(many):]:
                ax.axis("off")
            save_figure(fig, out, "11_discriminative_terms")
            fig, axes = plt.subplots(2, 3, figsize=(12, 5), layout="constrained")
            for ax, label in zip(axes.flat, many):
                group = terms.loc[terms.cluster.eq(label)].set_index("term").weight
                cloud = WordCloud(width=600, height=260, background_color="white", random_state=42,
                                  colormap="viridis").generate_from_frequencies(group.to_dict())
                ax.imshow(cloud)
                ax.set_title(f"Cluster {label}")
            for ax in axes.flat:
                ax.axis("off")
            save_figure(fig, out, "12_quote_cluster_wordclouds")
    else:
        metric = "cosine" if approach == "B" else "hellinger"
        pairs = pd.read_csv(stage / "Similarity" / f"{chosen.representation}_pairs.csv")
        pairs = pairs.loc[pairs.threshold.eq(5) & pairs.metric.eq(metric)]
        ids = sorted(set(pairs.author_a) | set(pairs.author_b))
        # Display the complete matched matrix, leaving row labels to the exported table.
        grid = pd.DataFrame(0., index=ids, columns=ids)
        for a, b, distance in pairs[["author_a", "author_b", "distance"]].itertuples(index=False):
            grid.at[a, b] = grid.at[b, a] = distance
        if not grid.empty:
            fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
            im = ax.imshow(grid, cmap="viridis")
            ax.set(title=f"{short(chosen.representation)} · {metric} distances · {len(grid)} authors",
                   xlabel="Canonical author order", ylabel="Canonical author order")
            fig.colorbar(im, ax=ax, shrink=.8)
            save_figure(fig, out, "10_author_distance")
        if approach == "C":
            profile = pd.read_csv(stage / "Interpretation" / "theme_profiles.csv").query("experiment_id == @eid")
            if not profile.empty:
                grid = profile.pivot(index="cluster", columns="theme_column", values="share")
                fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
                im = heatmap(axes[0], grid, "Author cluster × source quotation cluster")
                fig.colorbar(im, ax=axes[0], label="Equal-author mean share", shrink=.7)
                grid.plot.bar(stacked=True, legend=False, cmap="tab20", ax=axes[1], width=.85)
                axes[1].set(title="Mean thematic profiles", xlabel="Author cluster", ylabel="Profile share")
                save_figure(fig, out, "11_thematic_author_profiles")


def stage_figures(stage, approach):
    out = stage / "figures"
    out.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(stage / "experiment_results.csv")
    curves_and_winners(results, out, approach)
    density_figures(results, out, approach)
    detail = selected_figures(stage, out, results, approach)
    interpretation_figures(stage, out, approach, detail)
