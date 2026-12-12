"""Cluster English Quotes and authors from the exported representation package."""

import argparse
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import re
from shutil import copytree
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, pairwise_distances
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import row_norms
from threadpoolctl import threadpool_limits

from author_representations import make_authors, pool_vectors, thematic_profiles
from clustering_experiments import specification, table
from clustering_interpretation import cluster_terms, coherence, medoid_order, summarize_counter
from clustering_models import evaluate, fit_model, hierarchy, hierarchy_cuts
from clustering_storytelling import cloud, color, heat
from quote_preclustering_metrics import BASELINE, UMAP_OPTIONS
from quote_representations import load_corpus, sha256_file, write_json
from quote_similarity import ROOT, artifact_path, checked_row_alignment, read_matrix
from quote_similarity_metadata import metadata_for_quotes


INPUT = ROOT / "RepresentationWorkflow"
OUTPUT = ROOT / "ClusteringWorkflow"
INDEX = ["representation_row", "quote_id", "canonical_quote_id"]
ALGOS = {"HAC": "average_linkage", "K-Means": "euclidean_kmeans",
         "Spherical K-Means": "spherical_kmeans"}
QUOTE = "QuoteLevel"
DIRECT = "DirectAuthorLevel"
THEMATIC = "ThematicAuthorLevel"
LEVEL_NAMES = {QUOTE: "Quotation clustering", DIRECT: "Direct author clustering",
               THEMATIC: "Thematic author clustering"}
MIN_QUOTES = 5


def slug(value):
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


@dataclass
class Package:
    root: Path
    corpus: object
    catalog: pd.DataFrame
    files: dict
    rows: np.ndarray
    excluded: pd.DataFrame
    coordinates: pd.DataFrame
    projection_settings: dict

    def matrix(self, rid):
        x = read_matrix(self.files[rid])[self.rows].astype(np.float32, copy=False)
        return normalize(x, copy=False)


def load_package(root, requested):
    manifest_path = root / "workflow_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing representation package at {root}. Run author_representation_workflow.py first.")
    outputs = json.loads(manifest_path.read_text(encoding="utf-8"))["outputs"]

    def verified(relative):
        path = artifact_path(root, relative)
        if outputs.get(relative) != sha256_file(path):
            raise ValueError(f"Representation package checksum mismatch: {relative}.")
        return path

    for relative in (
        "DataPreparation/quotes_clean.jsonl", "DataPreparation/quotes_authors.jsonl",
        "Preprocessing/preprocessing_variants.jsonl", "Preprocessing/preprocessing_row_index.csv",
        "Preprocessing/preprocessing_summary.csv",
    ):
        verified(relative)
    corpus = load_corpus(root / "DataPreparation", root / "Preprocessing")
    catalog = pd.read_csv(verified("Representation/representation_catalog.csv"), keep_default_na=False)
    catalog = catalog.set_index("representation_id", verify_integrity=True)
    if catalog.empty or any(not re.fullmatch(r"[A-Za-z0-9_-]+", rid) for rid in catalog.index):
        raise ValueError("The representation catalog must contain valid representation IDs.")
    if requested and (unknown := set(requested).difference(catalog.index)):
        raise ValueError(f"Unknown representations: {', '.join(sorted(unknown))}.")
    # Keep the exported common population even when only a subset of models is requested.
    excluded = pd.read_csv(verified("Representation/UMAP/excluded_quotes.csv"), keep_default_na=False)
    if not excluded["representation_row"].is_unique or not excluded["representation_row"].isin(corpus.index.index).all():
        raise ValueError("Invalid row positions in the package exclusion table.")
    if not excluded.empty:
        checked_row_alignment(excluded, corpus.index.iloc[excluded.representation_row].reset_index(drop=True))
    available = ~corpus.index["representation_row"].isin(excluded["representation_row"])
    rows = np.flatnonzero(available.to_numpy())
    if len(rows) < 4:
        raise ValueError("The common quotation population needs at least four rows.")

    files, index_hashes = {}, {}
    selected = catalog if not requested else catalog.loc[catalog.index.isin(requested)]
    for rid, record in selected.iterrows():
        index_name = f"Representation/{record.row_index_file}"
        if index_name not in index_hashes:
            path = verified(index_name)
            checked_row_alignment(pd.read_csv(path), corpus.index)
            index_hashes[index_name] = outputs[index_name]
        if index_hashes[index_name] != record.row_index_sha256:
            raise ValueError(f"{rid} has a different row index checksum.")
        name = f"Representation/{record.matrix_file}"
        path = verified(name)
        if path.suffix not in (".npz", ".npy") or outputs[name] != record.matrix_sha256:
            raise ValueError(f"{rid} has an invalid matrix format or checksum.")
        x = read_matrix(path)
        data = x.data if sparse.issparse(x) else x
        if x.shape != (len(corpus.index), int(record.dimensions)) or not np.isfinite(data).all():
            raise ValueError(f"{rid} has an unexpected shape or non-finite features.")
        if np.any(row_norms(x[rows].astype(np.float64)) <= 1e-12):
            raise ValueError(f"{rid} has a zero vector in the exported common population.")
        files[rid] = path

    coord_path = "Representation/UMAP/umap_coordinates.csv"
    metadata_path = "Representation/UMAP/projection_metadata.json"
    coordinates, projection_settings = pd.DataFrame(), {}
    if coord_path in outputs and metadata_path in outputs:
        coordinates = pd.read_csv(verified(coord_path))
        projection_settings = json.loads(verified(metadata_path).read_text(encoding="utf-8"))
    return Package(root, corpus, selected, files, rows, excluded, coordinates, projection_settings)


def author_cohort(package, quotes):
    attribution = package.corpus.authors
    attribution = attribution.loc[~attribution.canonical_quote_id.duplicated(keep=False)].set_index("canonical_quote_id")
    quotes["screened_author_key"] = quotes.canonical_quote_id.map(attribution.author_key)
    quotes["screened_author"] = quotes.canonical_quote_id.map(attribution.author)
    authors = make_authors(SimpleNamespace(quotes=quotes), quotes.canonical_quote_id.to_numpy())
    eligible = authors.supports(MIN_QUOTES)
    positions = np.flatnonzero(eligible)
    if len(positions) < 4:
        raise ValueError("At least four screened authors with five valid quotations each are required.")
    groups = [authors.members[i] for i in positions]
    pooled = {}
    for rid in package.catalog.index:
        vectors, norms = pool_vectors(package.matrix(rid), groups)
        pooled[rid] = vectors
        for i in np.flatnonzero(norms <= 1e-12):
            key = positions[i]
            eligible[key] = False
            reason = authors.index.at[key, "exclusion_reason"]
            authors.index.at[key, "exclusion_reason"] = f"{reason}, {rid}".strip(", ")
    authors.index["included"] = eligible
    keep = eligible[positions]
    if keep.sum() < 4:
        raise ValueError("Fewer than four authors have nonzero pooled vectors in every selected representation.")
    return authors.index.loc[eligible].reset_index(drop=True), [g for g, ok in zip(groups, keep) if ok], {
        rid: x[keep] for rid, x in pooled.items()
    }, authors.index


@dataclass
class Sweep:
    rows: list
    fits: dict
    distances: np.ndarray


def fit_sweep(x, level, rid, name, k_max, starts):
    is_thematic = level == THEMATIC
    primary = "hellinger" if is_thematic else "cosine"
    distances = pairwise_distances(x, metric="euclidean" if is_thematic else "cosine")
    if is_thematic:
        distances /= np.sqrt(2)
    np.fill_diagonal(distances, 0)
    ks = range(2, min(k_max, x.shape[0] - 1) + 1)
    algorithms = ("K-Means",) if is_thematic else ALGOS
    rows, fits = [], {}
    for algorithm in algorithms:
        metric = "euclidean" if algorithm == "K-Means" else "cosine"
        cuts = {}
        if algorithm == "HAC":
            tree, _ = hierarchy(distances, "average")
            cuts = hierarchy_cuts(tree, ks)
        for k in ks:
            fit = None if algorithm == "HAC" else fit_model(
                x, {}, specification(algorithm, metric, k=k, starts=starts)
            )
            labels = cuts[k] if fit is None else fit.labels
            # Keep cluster IDs contiguous and stable in canonical observation order.
            _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
            labels = np.argsort(np.argsort(first))[inverse]
            stats, individual = evaluate(labels, {primary: distances}, primary)
            valid = stats["clusters"] == k and stats["primary_silhouette"] is not None
            balanced = valid and stats["largest_share"] <= .8 and stats["singleton_clusters"] / k <= .2
            experiment = f"{level}-{rid}-{ALGOS[algorithm]}-{k}"
            rows.append(dict(experiment_id=experiment, level=level, representation_id=rid,
                             representation=name, algorithm=algorithm, fit_metric=metric,
                             linkage="average" if fit is None else "", requested_k=k, seed=BASELINE[2],
                             starts=0 if fit is None else starts, primary_metric=primary,
                             convergence="not_applicable" if fit is None else fit.convergence,
                             valid=valid, balanced=balanced, **stats))
            if valid:
                fits[experiment] = (labels, individual)
    return Sweep(rows, fits, distances)


def rank(rows):
    return sorted((r for r in rows if r["valid"]),
                  key=lambda r: (-r["primary_silhouette"], r["requested_k"], r["representation_id"], r["algorithm"]))


def best_by_algorithm(sweep):
    ranked = rank(sweep.rows)
    return [next((r for r in ranked if r["algorithm"] == algorithm), None)
            for algorithm in dict.fromkeys(r["algorithm"] for r in sweep.rows)]


def select(rows):
    ranked = rank(rows)
    if not ranked:
        raise ValueError(f"No valid partition found for {rows[0]['level']}.")
    best = next((r for r in ranked if r["balanced"]), ranked[0])
    return dict(best, selection_reason="Highest eligible silhouette" if best["balanced"]
                else "Highest valid silhouette (balance thresholds not met)")


def select_quote_partition(sweep, partition):
    rid, algorithm, k = partition
    for row in sweep.rows:
        if row["representation_id"] == rid and row["algorithm"] == algorithm and row["requested_k"] == k:
            if not row["valid"]:
                raise ValueError(f"{row['experiment_id']} did not produce a valid partition.")
            return dict(row, selection_reason="Explicit quotation partition")
    raise ValueError(f"The quotation sweep did not include {rid}, {algorithm}, K={k}.")


def describe_partition(sweep, result, index):
    labels, scores = sweep.fits[result["experiment_id"]]
    membership = index.assign(experiment_id=result["experiment_id"], cluster=labels + 1, silhouette=scores)
    summary = []
    for label, block in membership.groupby("cluster"):
        i = block.index.to_numpy()
        n = len(i)
        distances = sweep.distances[np.ix_(i, i)]
        summary.append(dict(experiment_id=result["experiment_id"], cluster=label, size=n,
                            mean_silhouette=block.silhouette.mean(),
                            mean_intra_distance=float(distances.sum(dtype=np.float64) / (n * (n - 1))) if n > 1 else np.nan))
    return membership, pd.DataFrame(summary)


def save_figure(fig, path, vector=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=160, facecolor="white")
    if vector:
        fig.savefig(path.with_suffix(".svg"), facecolor="white")
    plt.close(fig)


def diagnostics(path, result, membership, summary):
    height = max(4.0, .20 * len(summary) + 2.1)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(11.5, height), layout="constrained",
                                  gridspec_kw={"width_ratios": [1.65, 1, 1.15]})
    start = 0
    centers = []
    gap = max(2, round(.025 * len(membership)))
    for label, block in membership.groupby("cluster"):
        size = len(block)
        scores = np.sort(block.silhouette)
        y = start + np.arange(size + 1)
        a.fill_betweenx(y, 0, np.r_[scores, scores[-1]], step="post", color=color(label), alpha=.86)
        if size == 1:
            a.scatter(scores, [start + .5], color=color(label), s=12, zorder=3)
        centers.append(start + size / 2)
        start += size + gap
    a.axvline(0, color="#8493a2", lw=.8)
    a.axvline(membership.silhouette.mean(), color="#263748", ls="--", lw=1.1, label="Mean")
    a.set(xlabel="Individual silhouette", ylabel="Cluster", title="Silhouette by cluster",
          yticks=centers, yticklabels=summary.cluster)
    a.tick_params(axis="y", labelsize=7)
    a.xaxis.set_major_locator(MaxNLocator(nbins=6))
    a.legend(frameon=False, loc="best", fontsize=8)
    a.invert_yaxis()
    positions = np.arange(len(summary))
    palette = [color(i) for i in summary.cluster]
    b.barh(positions, summary["size"], color=palette)
    b.set(xlabel="Quotations" if result["level"] == QUOTE else "Authors", title="Cluster size")
    observed = summary.mean_intra_distance.notna().to_numpy()
    c.barh(positions[observed], summary.mean_intra_distance[observed],
           color=[shade for shade, shown in zip(palette, observed) if shown])
    for y in positions[~observed]:
        c.text(.025, y, "n/a", transform=c.get_yaxis_transform(), va="center", fontsize=8)
    c.set(xlabel=f"Mean {result['primary_metric']} distance", title="Within-cluster distance")
    for ax in (b, c):
        ax.set(yticks=positions, yticklabels=summary.cluster, ylim=(-.6, len(summary) - .4), xlim=(0, None))
        ax.invert_yaxis()
        ax.set_ylabel("Cluster")
        ax.tick_params(axis="y", labelsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=ax is b))
    fig.suptitle(f"{result['representation']} · {result['algorithm']} · K = {result['requested_k']}")
    save_figure(fig, path, vector=False)


def score_curves(folder, results, best, chosen, families):
    for algorithm, group in results.groupby("algorithm", sort=False):
        for family, ids in families.items():
            data = group[group.representation_id.isin(ids)]
            if data.empty:
                continue
            fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
            for j, (rid, points) in enumerate(data.groupby("representation_id", sort=False)):
                points = points.sort_values("requested_k")
                line, = ax.plot(points.requested_k, points.primary_silhouette.where(points.valid),
                                marker=".", color=color(j), label=points.representation.iloc[0])
                optimal = best.loc[(best.algorithm == algorithm) & (best.representation_id == rid)]
                ax.scatter(optimal.requested_k, optimal.primary_silhouette, facecolor="white",
                           edgecolor=line.get_color(), marker="o", zorder=4)
            if chosen["algorithm"] == algorithm and chosen["representation_id"] in ids:
                ax.scatter(chosen["requested_k"], chosen["primary_silhouette"], marker="*", s=120,
                           color="#202020", label="Selected partition", zorder=5)
            metric = data.primary_metric.iloc[0].capitalize()
            level = data.level.iloc[0]
            family_title = "" if level == THEMATIC else f" · {family}"
            ax.set(title=f"{LEVEL_NAMES[level]} · {algorithm}{family_title}",
                   xlabel="Number of clusters (K)", ylabel=f"{metric} silhouette")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(axis="y", alpha=.18)
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -.16), ncol=2, fontsize=8)
            filename = "selecting_thematic_author_clusters" if level == THEMATIC else f"{ALGOS[algorithm]}_{slug(family)}"
            save_figure(fig, folder / filename)


def project(x, membership, package, result):
    settings = package.projection_settings
    metric = "euclidean" if result["level"] == THEMATIC else "cosine"
    neighbors, min_dist, seed = BASELINE
    if result["level"] == QUOTE and (settings.get("n_neighbors"), settings.get("min_dist"), settings.get("seed")) == BASELINE:
        saved = package.coordinates
        cached = saved.loc[saved.representation_id.eq(result["representation_id"])]
        if (settings.get("options") == UMAP_OPTIONS and
                np.array_equal(cached.canonical_quote_id, membership.canonical_quote_id) and
                np.isfinite(cached[["x", "y"]].to_numpy()).all()):
            return cached[["x", "y"]].to_numpy(), "Reused from the representation package"
    from umap import UMAP

    options = dict(UMAP_OPTIONS, metric=metric)
    points = UMAP(**options, n_neighbors=min(neighbors, x.shape[0] - 1), min_dist=min_dist, random_state=seed).fit_transform(x)
    if points.shape != (len(membership), 2) or not np.isfinite(points).all():
        raise ValueError(f"Invalid UMAP coordinates for {result['experiment_id']}.")
    return points, "Fitted on the original clustering features"


def draw_projection(folder, result, membership, points, source):
    coords = membership.assign(x=points[:, 0], y=points[:, 1], projection_source=source)
    table(folder / "umap_coordinates.csv", coords)
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    for label, block in coords.groupby("cluster"):
        ax.scatter(block.x, block.y, s=12 if result["level"] == QUOTE else 34,
                   color=color(label), alpha=.78, linewidths=0, label=f"Cluster {label}")
    ax.set(title=f"{LEVEL_NAMES[result['level']]} · {result['algorithm']} · K = {result['requested_k']}",
           xlabel="UMAP 1", ylabel="UMAP 2")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1),
              ncol=1 if result["requested_k"] <= 15 else 2, frameon=False, fontsize=8)
    save_figure(fig, folder / "figures" / "selected_partition_umap")


def top_labels(splits, limit):
    return [word for word, _ in sorted(splits.items(), key=lambda item: (-item[1], item[0]))[:limit]]


def supported_theme_tags(counts, size, overall, population):
    """Return within-cluster tag shares with support and enrichment."""
    return {tag: count / size for tag, count in counts.items()
            if count >= 5 and count / size >= .10 and count / size >= 2 * overall[tag] / population}


def compare_quote_partitions(quotes, selected, labels, baseline, baseline_labels):
    meta = metadata_for_quotes(quotes, [set() for _ in range(len(quotes))])
    overall = Counter(tag for tags in meta.tags for tag in tags)
    rows = []
    for role, result, membership in [("Selected", selected, labels), ("Silhouette reference", baseline, baseline_labels)]:
        stats = coherence(meta, membership)
        supported_sizes = []
        for label in np.unique(membership):
            positions = np.flatnonzero(membership == label)
            counts = Counter(tag for i in positions for tag in meta.tags[i])
            if supported_theme_tags(counts, len(positions), overall, len(quotes)):
                supported_sizes.append(len(positions))
        rows.append(dict(role=role, experiment_id=result["experiment_id"], representation=result["representation"],
                         algorithm=result["algorithm"], clusters=result["clusters"],
                         cosine_silhouette=result["primary_silhouette"],
                         cross_author_tag_pairs=stats["cross_author_tag_pairs"],
                         cross_author_tag_shared_rate=stats["cross_author_tag_shared_rate"],
                         cross_author_tag_mean_jaccard=stats["cross_author_tag_mean_jaccard"],
                         clusters_with_supported_tags=len(supported_sizes),
                         quotation_share_in_supported_clusters=sum(supported_sizes) / len(quotes)))
    return rows


def author_frequency(documents, groups, per_quote=False):
    blocks = []
    for positions in groups:
        counter = Counter(word for pos in positions for word in documents[pos])
        total = len(positions) if per_quote else counter.total()
        blocks.append(Counter({word: value / total for word, value in counter.items()}))
    return blocks


def write_interpretation(folder, membership, summary, distances, quotes, docs, author_groups=None):
    is_quote = author_groups is None
    tags = quotes.tags_normalized.map(lambda values: sorted(set(values))).tolist()
    ids = membership.canonical_quote_id.to_numpy() if is_quote else membership.author_id.to_numpy()
    groups = {label: block.index.to_numpy() for label, block in membership.groupby("cluster")}
    if is_quote:
        terms, cloud_weights = cluster_terms(docs, groups)
        tag_counts = {label: Counter(tag for i in positions for tag in tags[i]) for label, positions in groups.items()}
        all_tags = Counter(tag for quote_tags in tags for tag in quote_tags)
    else:
        author_words = author_frequency(docs, author_groups)
        author_tags = author_frequency(tags, author_groups, per_quote=True)
        terms, tag_counts = {}, {}
        for label, positions in groups.items():
            terms[label] = Counter()
            tag_counts[label] = Counter()
            for i in positions:
                terms[label].update(author_words[i])
                tag_counts[label].update(author_tags[i])
            terms[label] = Counter({word: value / len(positions) for word, value in terms[label].items()})
            tag_counts[label] = Counter({tag: value / len(positions) for tag, value in tag_counts[label].items()})
        cloud_weights = terms

    identifiers, descriptions, examples, details = {}, [], [], []
    for label, positions in groups.items():
        order, _ = medoid_order(distances, positions, ids)
        top_tags = top_labels(tag_counts[label], 2)
        distinctive_tags = {}
        if is_quote:
            for tag, count in tag_counts[label].items():
                lift = count / len(positions) - all_tags[tag] / len(quotes)
                if count >= max(2, np.ceil(.02 * len(positions))) and lift > 0:
                    distinctive_tags[tag] = lift
            representative = order[:3]
            named = Counter(quotes.screened_author.iloc[positions].dropna())
            repeated = summarize_counter(named, 8)
        else:
            medoid_quotes = author_groups[order[0]]
            centroid = Counter(cloud_weights[label])
            representative = sorted(medoid_quotes, key=lambda i: (
                -sum(centroid[word] for word in set(docs[i])) / max(len(set(docs[i])), 1),
                quotes.canonical_quote_id.iloc[i],
            ))[:3]
            repeated = " | ".join(membership.author.iloc[order[:8]])
        supported = supported_theme_tags(tag_counts[label], len(positions), all_tags, len(quotes)) if is_quote else {}
        descriptors = top_labels(supported, 2) if is_quote else top_tags or top_labels(terms[label], 2)
        identifiers[label] = f"C{label} · " + " / ".join(descriptors or ["Mixed quotations"])
        descriptions.append(dict(cluster=label, cluster_label=identifiers[label], medoid_id=ids[order[0]],
                                 frequent_words=summarize_counter(terms[label]),
                                 frequent_tags=summarize_counter(tag_counts[label]), representative_authors=repeated))
        if is_quote:
            descriptions[-1]["distinctive_tags"] = summarize_counter(distinctive_tags)
            descriptions[-1]["supported_theme_tags"] = summarize_counter(supported)
        for kind, counts in [("term", terms[label]), ("tag", tag_counts[label])]:
            for value in top_labels(counts, 30):
                details.append(dict(cluster=label, kind=kind, value=value, weight=counts[value]))
        for i in representative:
            quote = quotes.iloc[i]
            examples.append(dict(cluster=label, canonical_quote_id=quote.canonical_quote_id,
                                 author=quote.screened_author, quotation=quote.quote_text,
                                 tags=" | ".join(tags[i])))
        fig, ax = plt.subplots(figsize=(5.6, 2.5), layout="constrained")
        cloud(ax, cloud_weights[label], identifiers[label])
        if not cloud_weights[label]:
            ax.text(.5, .5, "No retained terms", ha="center", va="center", transform=ax.transAxes)
        save_figure(fig, folder / "figures" / "wordclouds" / f"cluster_{label}", vector=False)
    table(folder / "cluster_statistics.csv", summary.merge(pd.DataFrame(descriptions), on="cluster"))
    table(folder / "cluster_terms_and_tags.csv", pd.DataFrame(details, columns=["cluster", "kind", "value", "weight"]))
    table(folder / "representative_quotations.csv", examples)
    return identifiers


def thematic_figures(folder, membership, profiles, theme_names):
    labelled = pd.DataFrame(profiles, columns=list(theme_names.values()))
    means = labelled.groupby(membership.cluster).mean()
    lift = means - labelled.mean()
    sizes = membership.groupby("cluster").size()
    theme_table = means.rename_axis(columns="theme").stack().rename("mean_share").to_frame()
    theme_table["share_difference"] = lift.rename_axis(columns="theme").stack()
    table(folder / "cluster_theme_profiles.csv", theme_table.reset_index())
    distinct = lift.abs().max().sort_values(ascending=False, kind="stable")
    shares = means[distinct.index[:6]].copy()
    if shares.shape[1] < means.shape[1]:
        shares["Other themes"] = means.drop(columns=shares.columns).sum(axis=1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained", sharey=True,
                               gridspec_kw={"width_ratios": [1, 2.3]})
    a.barh(np.arange(len(sizes)), sizes, color=[color(i) for i in sizes.index])
    a.set(xlabel="Authors", ylabel="Cluster", title="Cluster sizes")
    shades = [color(i) for i in range(len(shares.columns))]
    if "Other themes" in shares:
        shades[-1] = "#c6ced7"
    shares.plot.barh(stacked=True, color=shades, ax=b, width=.72)
    b.set(title="Average thematic profiles", xlabel="Mean proportion of quotations", xlim=(0, 1))
    b.xaxis.set_major_formatter(PercentFormatter(1))
    b.invert_yaxis()
    b.legend(loc="upper left", bbox_to_anchor=(0, -.16), frameon=False, ncol=2, fontsize=8)
    save_figure(fig, folder / "figures" / "authors_grouped_by_thematic_interests")
    grid = lift[distinct.index[:9]]
    limit = max(.01, np.abs(grid.to_numpy()).max())
    fig, ax = plt.subplots(figsize=(10.5, 5.7), layout="constrained")
    image = heat(ax, grid, fig, "Share difference from the author population",
                 vmin=-limit, vmax=limit, cmap="RdBu_r")
    image.colorbar.ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="Which themes distinguish author groups?", ylabel="Cluster")
    save_figure(fig, folder / "figures" / "which_themes_distinguish_author_groups")


def collect(folder, sweep, index, assignments, clusters):
    best = [r for r in best_by_algorithm(sweep) if r is not None]
    for result in best:
        member, summary = describe_partition(sweep, result, index)
        # Per-experiment diagnostics use IDs even when two representations have the same title.
        name = f"{result['representation_id'].lower()}_{ALGOS[result['algorithm']]}"
        diagnostics(folder / "figures" / "intracluster" / name, result, member, summary)
        assignments.append(member)
        clusters.append(summary)
    return best


def write_level(folder, rows, best, assignments, clusters, selection, families):
    results = pd.DataFrame(rows)
    optimal = pd.DataFrame(best) if best else results.iloc[:0].copy()
    table(folder / "experiment_results.csv", results)
    table(folder / "best_configurations.csv", optimal)
    table(folder / "best_assignments.csv", pd.concat(assignments, ignore_index=True))
    table(folder / "best_cluster_statistics.csv", pd.concat(clusters, ignore_index=True))
    score_curves(folder / "figures" / "silhouette", results, optimal, selection, families)


def finalize_level(folder, package, sweep, result, x, index, quotes, docs, groups=None):
    membership, summary = describe_partition(sweep, result, index)
    table(folder / "selected_assignments.csv", membership)
    points, source = project(x, membership, package, result)
    draw_projection(folder, result, membership, points, source)
    themes = write_interpretation(folder, membership, summary, sweep.distances, quotes, docs, groups)
    return membership, themes


def write_report(folder, selections, package, author_index, ari, ami, args, theme_comparison):
    lines = ["# English Quotes clustering", "",
             f"The workflow evaluated {len(package.catalog)} representations on {len(package.rows):,} common quotations.",
             f"The two author analyses used the same {len(author_index)} authors with at least {MIN_QUOTES} screened quotations each.",
             "", "## Selected solutions", "",
             "| Level | Representation | Algorithm | K | Silhouette | Selection |",
             "| --- | --- | --- | ---: | ---: | --- |"]
    for entry in selections:
        lines.append(f"| {LEVEL_NAMES[entry['level']]} | {entry['representation']} | {entry['algorithm']} | "
                     f"{entry['requested_k']} | {entry['primary_silhouette']:.4f} ({entry['primary_metric']}) | "
                     f"{entry['selection_reason']} |")
    if theme_comparison:
        selected, reference = theme_comparison
        lines += ["", "## Quotation theme evidence", "",
                  "| Partition | K | Cosine silhouette | Cross-author pairs sharing a tag | Clusters with supported tags |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for entry in (selected, reference):
            lines.append(f"| {entry['representation']} ({entry['role']}) | {entry['clusters']} | "
                         f"{entry['cosine_silhouette']:.4f} | {entry['cross_author_tag_shared_rate']:.1%} | "
                         f"{entry['clusters_with_supported_tags']} |")
        lines += ["", "Tag agreement considers pairs in the same cluster with tags and different screened authors. "
                  "These dataset tags provide exploratory theme evidence."]
    lines += ["", "## Method and reading guide", "",
              f"- Quotations were clustered on L2-normalized features for K from 2 through {args.quote_k_max}, "
              f"and authors for K from 2 through {args.author_k_max}, capped at population size minus one. "
              f"Centroid algorithms used {args.starts} starts and seed {BASELINE[2]}.",
              "- Direct author vectors average the normalized quotation vectors and then apply L2 normalization.",
              "- Average-linkage HAC uses cosine distance. Euclidean K-Means and cosine Spherical K-Means "
              "share the cosine silhouette evaluation with HAC. Thematic author clustering fits K-Means to "
              "the square roots of the quotation-cluster proportions and evaluates with Hellinger distance.",
              "- Open each level's `experiment_results.csv` for the sweep and `best_configurations.csv` for the "
              "maximum valid silhouette per representation and algorithm. Circles mark those optima and a star "
              "marks the selected partition. A valid fit must produce exactly K clusters.",
              "- Automatic level-wide selection favors solutions with a largest cluster share of at most 80% and at most "
              "20% singleton clusters. Ties favor smaller K, then representation ID and algorithm name.",
              "- Within-cluster distance is the mean over distinct pairs. A singleton has no within-cluster pair.",
              "- The three UMAP maps use the selected assignments as a color overlay. Clustering and silhouette "
              "evaluation use the original feature spaces.",
              "- Quotation word clouds weight frequent terms by how distinctive they are across clusters. "
              "Author terms and tags average per-author frequencies with equal author weights.",
              "- A supported quotation tag occurs in at least five quotations and at least 10% of its cluster, "
              "with at least twice its corpus-wide prevalence. Clusters without a supported tag are labelled "
              "mixed. The selected quotation groups define the profiles used in thematic author clustering.",
              f"- The two author partitions have adjusted Rand index {ari:.4f} and adjusted mutual information "
              f"{ami:.4f} on identical author IDs.", ""]
    (folder / "report.md").write_text("\n".join(lines), encoding="utf-8")


def analyze(package, output, args):
    quote_index = package.corpus.index.iloc[package.rows].reset_index(drop=True)
    quotes = package.corpus.quotes.iloc[package.rows].reset_index(drop=True).copy()
    docs = [package.corpus.tokens["p5"][i] for i in package.rows]
    quotes["word_tokens"] = [len(package.corpus.tokens["p4"][i]) for i in package.rows]
    authors, groups, pooled, eligibility = author_cohort(package, quotes)
    author_index = authors[["author_id", "author", "quote_count"]]
    table(output / "excluded_quotations.csv", package.excluded)
    table(output / "author_cohort.csv", eligibility)
    families = {family: block.index for family, block in package.catalog.groupby("family", sort=False)}
    selections, selected_members = [], {}
    theme_comparison = []

    for level, index, k_max in [(QUOTE, quote_index, args.quote_k_max), (DIRECT, author_index, args.author_k_max)]:
        folder = output / level
        rows, best, assignments, clusters = [], [], [], []
        winner, winning_sweep, winning_x = None, None, None
        manual = args.quote_partition if level == QUOTE else None
        reference, reference_labels = None, None
        for rid, entry in package.catalog.iterrows():
            print(f"{LEVEL_NAMES[level]}: {rid} {entry['name']}", flush=True)
            x = package.matrix(rid) if level == QUOTE else pooled[rid]
            sweep = fit_sweep(x, level, rid, entry["name"], k_max, args.starts)
            rows.extend(sweep.rows)
            best.extend(collect(folder, sweep, index, assignments, clusters))
            if not sweep.fits:
                continue
            candidate = select(sweep.rows)
            if manual:
                if reference is None or select([reference, candidate])["experiment_id"] == candidate["experiment_id"]:
                    reference, reference_labels = candidate, sweep.fits[candidate["experiment_id"]][0]
                if rid == manual[0]:
                    winner, winning_sweep, winning_x = select_quote_partition(sweep, manual), sweep, x
            else:
                if winner is None or select([winner, candidate])["experiment_id"] == candidate["experiment_id"]:
                    winner, winning_sweep, winning_x = candidate, sweep, x
        if manual and winner is None:
            raise ValueError(f"The requested quotation partition has no valid fit: {manual}.")
        selection = winner if manual else select(rows)
        write_level(folder, rows, best, assignments, clusters, selection, families)
        selected_members[level], theme_names = finalize_level(
            folder, package, winning_sweep, selection, winning_x, index, quotes, docs,
            groups if level == DIRECT else None,
        )
        if level == QUOTE:
            quote_themes = theme_names
            if manual:
                theme_comparison = compare_quote_partitions(quotes, selection, selected_members[QUOTE].cluster.to_numpy(),
                                                            reference, reference_labels)
                table(folder / "quote_selection_comparison.csv", theme_comparison)
        selections.append(selection)

    folder = output / THEMATIC
    source = selected_members[QUOTE]
    labels = source.cluster.to_numpy()
    counts, profiles, themes, valid, _, _ = thematic_profiles(labels, groups)
    if not valid.all() or not np.array_equal(counts.sum(axis=1), authors.quote_count):
        raise ValueError("The thematic profiles do not cover the shared author cohort.")
    source_id = selections[0]["experiment_id"]
    profile_export = pd.DataFrame({"author_id": np.repeat(authors.author_id.to_numpy(), len(themes)),
                                   "quote_cluster": np.tile(themes, len(authors)),
                                   "quote_count": counts.flatten(), "quotation_share": profiles.flatten(),
                                   "quote_experiment_id": source_id})
    table(folder / "author_theme_profiles.csv", profile_export)
    print(f"Thematic author clustering: profiles from {source_id}", flush=True)
    x = np.sqrt(profiles)
    sweep = fit_sweep(x, THEMATIC, "QuoteProportions", "Quotation-cluster proportions", args.author_k_max, args.starts)
    selection = select(sweep.rows)
    selection["quote_experiment_id"] = source_id
    assignments, clusters = [], []
    best = collect(folder, sweep, author_index, assignments, clusters)
    write_level(folder, sweep.rows, best, assignments, clusters, selection, {"Thematic profiles": ["QuoteProportions"]})
    selected_members[THEMATIC], _ = finalize_level(folder, package, sweep, selection, x, author_index, quotes, docs, groups)
    thematic_figures(folder, selected_members[THEMATIC], profiles, quote_themes)
    selections.append(selection)
    table(output / "selected_configurations.csv", selections)

    comparison = selected_members[DIRECT][["author_id", "author", "cluster"]].rename(columns={"cluster": "direct_cluster"})
    comparison["thematic_cluster"] = selected_members[THEMATIC].cluster
    ari = adjusted_rand_score(comparison.direct_cluster, comparison.thematic_cluster)
    ami = adjusted_mutual_info_score(comparison.direct_cluster, comparison.thematic_cluster)
    table(output / "author_partition_comparison.csv", comparison)
    table(output / "author_partition_agreement.csv", [{"authors": len(comparison), "ari": ari, "ami": ami}])
    write_report(output, selections, package, author_index, ari, ami, args, theme_comparison)


def matches(output, stamp, settings):
    files = stamp.get("outputs", {})
    return stamp.get("settings") == settings and bool(files) and all(
        (output / name).resolve().is_relative_to(output) and (output / name).is_file()
        and sha256_file(output / name) == checksum for name, checksum in files.items()
    )


def run(args):
    source, output = args.input_dir.resolve(), args.output_dir.resolve()
    protected = [ROOT / location for location in ("DataPreparation", "Preprocessing", "Representation", "EDA",
                                                    "RepresentationAnalysis", "PreClustering", "Clustering", "Final")]
    protected.append(ROOT.parent / "AIhuman")
    if (source.is_relative_to(output) or output.is_relative_to(source) or ROOT.resolve().is_relative_to(output)
            or any(output.is_relative_to(path.resolve()) for path in protected)):
        raise ValueError("Choose a dedicated output directory outside the input package and existing analyses.")
    package = load_package(source, args.representations)
    if args.quote_partition:
        rid, _, k = args.quote_partition
        if rid not in package.catalog.index or k > min(args.quote_k_max, len(package.rows) - 1):
            raise ValueError("The requested quotation partition must be included in the quotation sweep.")
    settings = dict(input_sha256=sha256_file(source / "workflow_manifest.json"), representations=list(package.catalog.index),
                    quote_k_max=args.quote_k_max, author_k_max=args.author_k_max, starts=args.starts, seed=BASELINE[2],
                    quote_partition=args.quote_partition,
                    versions={name: version(name) for name in ("numpy", "scipy", "pandas", "scikit-learn",
                                                              "matplotlib", "umap-learn", "wordcloud")},
                    code={name: sha256_file(Path(__file__).with_name(name)) for name in
                          (Path(__file__).name, "clustering_models.py", "author_representations.py",
                           "clustering_interpretation.py", "clustering_storytelling.py", "quote_preclustering_metrics.py")})
    stamp_path = output / "workflow_manifest.json"
    previous = json.loads(stamp_path.read_text(encoding="utf-8")) if stamp_path.is_file() else {}
    if not args.rebuild and matches(output, previous, settings):
        print(f"Verified existing clustering workflow at {output}.")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="clustering-", dir=output.parent) as temporary:
        staged = Path(temporary)
        with threadpool_limits(limits=1):
            analyze(package, staged, args)
        outputs = {path.relative_to(staged).as_posix(): sha256_file(path) for path in staged.rglob("*") if path.is_file()}
        copytree(staged, output, dirs_exist_ok=True)
        for name, checksum in previous.get("outputs", {}).items():
            path = (output / name).resolve()
            if name not in outputs and path.is_relative_to(output) and path.is_file() and sha256_file(path) == checksum:
                path.unlink()
        write_json(stamp_path, dict(settings=settings, outputs=outputs))
    print(f"Saved English Quotes clustering workflow to {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--representations", nargs="+", help="Catalog IDs to analyze (default: all exported representations).")
    parser.add_argument("--quote-k-max", type=int, default=30)
    parser.add_argument("--author-k-max", type=int, default=15)
    parser.add_argument("--starts", type=int, default=3, help="Random initializations for each centroid fit (default: 3).")
    parser.add_argument("--quote-partition", nargs=3, metavar=("REPRESENTATION", "METHOD", "K"),
                        help="Choose the quotation partition used for interpretation and thematic author profiles. "
                             "Methods: average_linkage, euclidean_kmeans, spherical_kmeans.")
    parser.add_argument("--rebuild", action="store_true", help="Recompute even when matching results already exist.")
    args = parser.parse_args()
    if min(args.quote_k_max, args.author_k_max) < 2 or args.starts < 1:
        parser.error("Both K limits must be at least 2 and starts must be positive.")
    if args.quote_partition:
        rid, method, k_text = args.quote_partition
        methods = {value: key for key, value in ALGOS.items()}
        try:
            k = int(k_text)
        except ValueError:
            parser.error("The quotation partition K must be an integer.")
        if method not in methods or k < 2:
            parser.error("Choose a supported quotation partition method and K of at least 2.")
        args.quote_partition = [rid, methods[method], k]
    try:
        run(args)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(1, f"Clustering workflow: {error}\n")


if __name__ == "__main__":
    main()
