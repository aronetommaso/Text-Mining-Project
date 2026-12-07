"""Original-space and projection diagnostics for the English Quotes study."""

from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA, TruncatedSVD

from quote_similarity import cosine_block, overlap_at_k
from quote_similarity_metadata import describe


SEED = 42
DENSITY_K = (5, 10, 15, 20)
QUALITY_K = (5, 10, 20)
BASELINE = (15, .1, SEED)
UMAP_TRIALS = (BASELINE, (5, .1, SEED), (30, .1, SEED), (50, .1, SEED),
               (15, .5, SEED), (15, .1, 43), (15, .1, 44))
UMAP_OPTIONS = dict(n_components=2, metric="cosine", output_metric="euclidean", init="spectral",
                    n_epochs=500, spread=1.0, learning_rate=1.0, local_connectivity=1.0,
                    set_op_mix_ratio=1.0, repulsion_strength=1.0, negative_sample_rate=5,
                    transform_seed=42, n_jobs=1, compatibility_layout=True)


def rank_order(values: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Return column positions in ascending distance order, omitting self."""
    id_order = np.argsort(ids, kind="stable")
    distances = values[:, id_order].copy()
    distances[id_order, np.arange(len(ids))] = np.inf
    return id_order[np.argsort(distances, axis=1, kind="stable")[:, :-1]]


def original_rank_data(matrix, ids: np.ndarray, neighbors: np.ndarray, scores: np.ndarray,
                       dense_layout: tuple[int, np.ndarray] | None = None):
    """Reuse validated top-20 IDs and build full ranks in memory for trustworthiness."""
    if dense_layout is None:
        similarities = cosine_block(matrix)
    else:
        # Match Step 3's float32 BLAS block layout. Only valid vectors enter the product.
        size, rows = dense_layout
        padded = np.zeros((size, matrix.shape[1]), dtype=matrix.dtype)
        padded[rows] = matrix
        similarities = cosine_block(padded)[np.ix_(rows, rows)]
    order = rank_order(-similarities, ids)
    if not np.array_equal(order[:, :20], neighbors):
        raise ValueError("The exact common-corpus ranks differ from the saved Step 3 neighbor IDs.")
    full_scores = similarities[np.arange(len(ids))[:, None], neighbors]
    if not np.allclose(full_scores, scores, atol=1e-8, rtol=0):
        raise ValueError("The saved Step 3 scores differ from the common-corpus cosine scores.")
    inverse = np.zeros(similarities.shape, dtype=np.int32)
    inverse[np.arange(len(ids))[:, None], order] = np.arange(1, len(ids), dtype=np.int32)
    omitted = (similarities == full_scores[:, [14]]).sum(axis=1) - (full_scores[:, :15] == full_scores[:, [14]]).sum(axis=1)
    # The query itself can have unit cosine equal to a tied boundary.
    omitted -= np.diag(similarities) == full_scores[:, 14]
    return inverse, omitted


def geometry_and_linear(matrix) -> tuple[dict, pd.DataFrame, np.ndarray]:
    """Summarize unit-vector concentration and fit a two-dimensional linear map."""
    work = matrix.astype(np.float64)
    mean = np.asarray(work.mean(axis=0)).ravel()
    norm = np.linalg.norm(mean)
    direction = np.asarray(work @ (mean / norm)).ravel() if norm > 0 else np.full(matrix.shape[0], np.nan)
    data = dict(mean_vector_norm=norm, mean_cosine_to_mean_direction=np.nanmean(direction),
                dimensions=matrix.shape[1], effective_rank=np.nan,
                sparse_input=sparse.issparse(matrix))
    if sparse.issparse(matrix):
        fit = TruncatedSVD(n_components=2, n_iter=15, random_state=SEED)
        points = fit.fit_transform(work)
        spectrum_fit = TruncatedSVD(n_components=min(40, min(work.shape) - 1), n_iter=15, random_state=SEED)
        spectrum_fit.fit(work)
        spectrum = pd.DataFrame(dict(spectrum="Uncentered singular energy",
                                     component_value=spectrum_fit.singular_values_,
                                     fraction=spectrum_fit.singular_values_ ** 2 / work.power(2).sum()))
        data.update(linear_method="Truncated SVD", centered=False, solver="randomized")
    else:
        fit = PCA(svd_solver="full")
        points = fit.fit_transform(work)[:, :2]
        weights = fit.explained_variance_ratio_
        positive = weights[weights > 0]
        data["effective_rank"] = np.exp(-np.sum(positive * np.log(positive)))
        spectrum = pd.DataFrame(dict(spectrum="Centered covariance variance", component_value=fit.explained_variance_,
                                     fraction=weights))
        data.update(linear_method="PCA", centered=True, solver="full")
    spectrum["component"] = np.arange(1, len(spectrum) + 1)
    spectrum["cumulative_fraction"] = spectrum["fraction"].cumsum()
    data.update(first_component_variance_share=fit.explained_variance_ratio_[0],
                first_two_variance_share=fit.explained_variance_ratio_[:2].sum(),
                direction_p05=np.nanquantile(direction, .05), direction_p95=np.nanquantile(direction, .95))
    return data, spectrum, points


def fit_umap(matrix, parameters: tuple[int, float, int]) -> np.ndarray:
    """Fit on text features alone, keeping sparse input sparse."""
    from umap import UMAP

    neighbors, min_dist, seed = parameters
    points = UMAP(**UMAP_OPTIONS, n_neighbors=neighbors, min_dist=min_dist, random_state=seed).fit_transform(matrix)
    if points.shape != (matrix.shape[0], 2) or not np.isfinite(points).all():
        raise ValueError(f"Invalid UMAP coordinates for {parameters}.")
    return points


def projected_neighbors(points: np.ndarray, ids: np.ndarray, k: int = 20) -> np.ndarray:
    return rank_order(cdist(points, points, metric="sqeuclidean"), ids)[:, :k].copy()


def projection_quality(original: np.ndarray, rank_inverse: np.ndarray, projected: np.ndarray,
                       tied: dict[int, np.ndarray], ks=QUALITY_K) -> list[dict]:
    n = len(original)
    if any(not 0 < k < n / 2 for k in ks):
        raise ValueError("Trustworthiness requires 0 < k < n/2.")
    projected_ranks = rank_inverse[np.arange(n)[:, None], projected]
    rows = []
    for k in ks:
        values = overlap_at_k(original, projected, k)
        penalty = np.maximum(projected_ranks[:, :k] - k, 0).sum()
        untied = ~tied[k]
        rows.append(dict(k=k, trustworthiness=1 - 2 * penalty / (n * k * (2 * n - 3 * k - 1)),
                         neighbor_overlap=values.mean(), median_neighbor_overlap=np.median(values),
                         overlap_random_expectation=k / (n - 1), untied_queries=untied.sum(),
                         untied_neighbor_overlap=values[untied].mean() if untied.any() else np.nan))
    return rows


def density_table(ids: np.ndarray, scores: np.ndarray, omitted: dict[int, np.ndarray]) -> pd.DataFrame:
    rows = []
    for k in DENSITY_K:
        selected = scores[:, :k]
        distances = 1 - selected
        q10, median, q90 = np.quantile(distances, [.1, .5, .9], axis=1)
        rows.append(pd.DataFrame(dict(canonical_quote_id=ids, k=k, kth_distance=distances[:, -1],
                                      mean_distance=distances.mean(axis=1), distance_p10=q10, distance_p50=median,
                                      distance_p90=q90, positive_neighbors=(selected > 0).sum(axis=1),
                                      zero_neighbors=(selected == 0).sum(axis=1), boundary_tied=omitted[k] > 0,
                                      boundary_candidates_omitted=omitted[k])))
    return pd.concat(rows, ignore_index=True)


def density_summary(table: pd.DataFrame, lengths: np.ndarray) -> list[dict]:
    results = []
    for k, group in table.groupby("k", sort=True):
        row = dict(k=k, queries=len(group), queries_without_k_positive=(group.positive_neighbors < k).sum(),
                   tied_queries=group.boundary_tied.sum(), length_spearman_kth=spearmanr(lengths, group.kth_distance).statistic,
                   length_spearman_mean=spearmanr(lengths, group.mean_distance).statistic)
        for column in ("kth_distance", "mean_distance"):
            row.update({f"{column}_{key}": value for key, value in describe(group[column].to_numpy()).items()})
        results.append(row)
    return results


def knn_adjacency(neighbors: np.ndarray, scores: np.ndarray, positive_only: bool) -> sparse.csr_matrix:
    n, k = neighbors.shape
    source = np.repeat(np.arange(n), k)
    target = neighbors.ravel()
    use = (source != target) & ((scores.ravel() > 0) if positive_only else True)
    return sparse.csr_matrix((np.ones(use.sum(), dtype=bool), (source[use], target[use])), shape=(n, n))


def edge_metadata(meta, left: np.ndarray, right: np.ndarray) -> dict:
    similarity = meta.jaccard[left, right]
    known_tags = np.isfinite(similarity)
    known_authors = (meta.authors[left] >= 0) & (meta.authors[right] >= 0)
    same = meta.authors[left] == meta.authors[right]
    return dict(tag_evaluable_edges=known_tags.sum(),
                shared_tag_rate=np.mean(similarity[known_tags] > 0) if known_tags.any() else np.nan,
                author_evaluable_edges=known_authors.sum(),
                same_author_rate=np.mean(same[known_authors]) if known_authors.any() else np.nan,
                cross_author_rate=np.mean(~same[known_authors]) if known_authors.any() else np.nan)


def graph_diagnostics(neighbors: np.ndarray, scores: np.ndarray, omitted: dict[int, np.ndarray], meta):
    diagnostics, degrees, distributions = [], [], []
    n = len(neighbors)
    for k in QUALITY_K:
        cols = neighbors[:, :k]
        values = scores[:, :k]
        all_direct = np.repeat(np.arange(n), k)
        weight = sparse.csr_matrix((values.ravel(), (all_direct, cols.ravel())), shape=(n, n))
        for mode, positive in (("All ranks", False), ("Positive similarity", True)):
            directed = knn_adjacency(cols, values, positive)
            mutual = directed.multiply(directed.T)
            reciprocal = mutual.nnz / directed.nnz if directed.nnz else np.nan
            for kind, adjacency in (("Directed", directed), ("Mutual", mutual)):
                edges = sparse.triu(adjacency, k=1) if kind == "Mutual" else adjacency
                left, right = edges.nonzero()
                similarity = np.asarray(weight[left, right]).ravel() if len(left) else np.array([])
                groups, labels = connected_components(adjacency, directed=kind == "Directed", connection="weak")
                incoming = adjacency.getnnz(axis=0)
                outgoing = adjacency.getnnz(axis=1)
                isolated = (incoming == 0) & (outgoing == 0)
                key = dict(k=k, edge_filter=mode, graph=kind)
                diagnostics.append(dict(**key, nodes=n, edges=len(left), reciprocal_directed_edge_share=reciprocal,
                                        components=groups, largest_component_share=np.bincount(labels).max() / n,
                                        isolated_nodes=isolated.sum(), zero_similarity_edges=(similarity == 0).sum(),
                                        boundary_tied_queries=(omitted[k] > 0).sum(),
                                        **edge_metadata(meta, left, right),
                                        **{f"edge_cosine_{stat}": value for stat, value in describe(similarity).items()}))
                by_degree = {"Degree": incoming} if kind == "Mutual" else {"In-degree": incoming, "Out-degree": outgoing}
                for label, per_quote in by_degree.items():
                    degrees.extend(dict(**key, degree_type=label, degree=degree, quotes=count)
                                   for degree, count in sorted(Counter(per_quote).items()))
                counts, boundaries = np.histogram(similarity, bins=np.linspace(-1, 1, 41))
                distributions.extend(dict(**key, cosine_lower=a, cosine_upper=b, edges=count)
                                     for a, b, count in zip(boundaries[:-1], boundaries[1:], counts))
    return diagnostics, degrees, distributions


def overlay_diagnostics(meta, groups: dict[str, dict[str, np.ndarray]], neighbors: np.ndarray) -> list[dict]:
    """Measure annotation concentrations after fitting, including author-conditioned name rates."""
    results = []
    for kind, labels in groups.items():
        for label, members in labels.items():
            queries = np.flatnonzero(members)
            if not len(queries):
                continue
            targets = neighbors[queries, :10]
            same_annotation = members[targets]
            left = np.broadcast_to(queries[:, None], targets.shape)
            known_author = (meta.authors[left] >= 0) & (meta.authors[targets] >= 0)
            same_author = known_author & (meta.authors[left] == meta.authors[targets])
            cross_author = known_author & ~same_author
            known_queries = queries[meta.authors[queries] >= 0]
            same_pool = (meta.authors[known_queries, None] == meta.authors)
            candidates = same_pool.sum(axis=1) - 1
            same_expected = (same_pool & members).sum(axis=1) - 1
            weights = same_author[meta.authors[queries] >= 0].sum(axis=1)
            weighted = weights > 0
            return_metrics = edge_metadata(meta, left, targets)
            results.append(dict(annotation_type=kind, annotation=label, queries=len(queries),
                                same_annotation_rate=same_annotation.mean(), uniform_expected=(len(queries) - 1) / (len(members) - 1),
                                same_author_neighbor_edges=same_author.sum(),
                                same_annotation_among_same_author=same_annotation[same_author].mean() if same_author.any() else np.nan,
                                same_author_edge_weighted_uniform=np.average(same_expected[weighted] / candidates[weighted],
                                                                             weights=weights[weighted])
                                if weighted.any() else np.nan,
                                cross_author_neighbor_edges=cross_author.sum(),
                                same_annotation_among_cross_author=same_annotation[cross_author].mean() if cross_author.any() else np.nan,
                                **return_metrics))
    return results
