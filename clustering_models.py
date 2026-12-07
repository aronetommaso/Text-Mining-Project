"""Sparse-compatible clustering and distance-based evaluation."""

from dataclasses import dataclass
import warnings

import numpy as np
from scipy import sparse
from scipy.cluster.hierarchy import cophenet, linkage
from scipy.spatial.distance import jensenshannon, pdist, squareform
from sklearn.cluster import DBSCAN, HDBSCAN, KMeans, kmeans_plusplus
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import pairwise_distances, silhouette_samples
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import row_norms


@dataclass
class Fit:
    labels: np.ndarray
    artifacts: dict
    objective: float | None = None
    iterations: int | None = None
    convergence: str = "not_applicable"


def spherical_kmeans(x, k, seed=42, starts=20, max_iter=300, tol=1e-6):
    x = normalize(x)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(starts):
        centers, _ = kmeans_plusplus(x, k, random_state=int(rng.integers(2**31 - 1)))
        previous_labels = None
        trace = []
        convergence = "iteration_limit"
        for iteration in range(1, max_iter + 1):
            sims = x @ centers.T
            labels = sims.argmax(axis=1)
            membership = sparse.csr_matrix((np.ones(len(labels)), (labels, np.arange(len(labels)))),
                                           shape=(k, len(labels)))
            sums = membership @ x
            sums = sums.toarray() if sparse.issparse(sums) else sums
            norms = row_norms(sums)
            sizes = np.bincount(labels, minlength=k)
            loss_order = np.argsort(sims[np.arange(len(labels)), labels], kind="stable")
            for empty in np.flatnonzero(norms <= 1e-12):
                donor = next((i for i in loss_order if labels[i] != empty and sizes[labels[i]] > 1
                              and (sizes[empty] == 0 or norms[labels[i]] > 1e-12)), None)
                if donor is None:
                    continue
                old = labels[donor]
                row = x[donor].toarray().ravel() if sparse.issparse(x) else x[donor]
                sums[old] -= row
                sums[empty] += row
                sizes[old] -= 1
                sizes[empty] += 1
                labels[donor] = empty
                norms[[old, empty]] = row_norms(sums[[old, empty]])
            updated = normalize(sums)
            zero = norms <= 1e-12
            updated[zero] = centers[zero]
            centers = updated
            objective = max(0., float(len(labels) - norms.sum()))
            trace.append(objective)
            if np.array_equal(previous_labels, labels) or (
                len(trace) > 1 and 0 <= trace[-2] - objective <= tol * max(1., trace[-2])
            ):
                convergence = "converged"
                break
            previous_labels = labels.copy()
        sims = x @ centers.T
        # Keep a repaired nonempty assignment when the winning cosine is tied.
        winners = sims.argmax(axis=1)
        better = sims[np.arange(len(labels)), winners] > sims[np.arange(len(labels)), labels] + 1e-12
        labels[better] = winners[better]
        objective = float(np.clip(1 - sims[np.arange(len(labels)), labels], 0, 2).sum())
        if best is None or objective < best.objective:
            best = Fit(labels, {"centroids": centers, "objective_trace": np.array(trace)}, objective, iteration, convergence)
    return best


def distance_spaces(x, thematic=False):
    if thematic:
        if np.any(x < 0) or not np.allclose(x.sum(axis=1), 1):
            raise ValueError("Thematic profiles must be probability vectors.")
        features = np.sqrt(x)
        distances = {"hellinger": pairwise_distances(features) / np.sqrt(2),
                     "jensen_shannon": squareform(pdist(x, metric=lambda a, b: jensenshannon(a, b, base=2)))}
    else:
        features = x
        distances = {name: pairwise_distances(x, metric=name) for name in ("cosine", "euclidean")}
    for d in distances.values():
        np.fill_diagonal(d, 0)
        if not np.isfinite(d).all() or not np.allclose(d, d.T) or (d < 0).any():
            raise ValueError("Invalid pairwise distances.")
    return features, distances


def hierarchy(d, method):
    condensed = squareform(d, checks=False).astype(np.float64, copy=False)
    z = linkage(condensed, method=method)
    with np.errstate(divide="ignore", invalid="ignore"):
        coefficient = float(cophenet(z, condensed)[0])
    return z, coefficient


def hierarchy_cuts(z, ks):
    """Replay merges in recorded order so equal merge heights still yield exact cuts."""
    n = len(z) + 1
    parent = np.arange(n)
    representatives = np.empty(2 * n - 1, dtype=int)
    representatives[:n] = np.arange(n)
    cuts = {}
    requested = set(ks)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, (left, right, _, _) in enumerate(z):
        count = n - i
        if count in requested:
            cuts[count] = np.unique([root(j) for j in range(n)], return_inverse=True)[1]
        a, b = root(representatives[int(left)]), root(representatives[int(right)])
        parent[max(a, b)] = min(a, b)
        representatives[n + i] = min(a, b)
    return cuts


def fit_model(x, distances, spec):
    algorithm, metric = spec["algorithm"], spec["fit_metric"]
    seed, params = spec["seed"], spec["params"]
    if algorithm == "Spherical K-Means":
        return spherical_kmeans(x, params["k"], seed, params["starts"])
    if algorithm == "K-Means":
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            fit = KMeans(n_clusters=params["k"], n_init=params["starts"], max_iter=300, random_state=seed).fit(x)
        status = "warning" if caught else "converged" if fit.n_iter_ < 300 else "iteration_limit"
        return Fit(fit.labels_, {"centroids": fit.cluster_centers_}, fit.inertia_, fit.n_iter_, status)
    if algorithm == "HAC":
        z, corr = hierarchy(distances[metric], params["linkage"])
        return Fit(hierarchy_cuts(z, [params["k"]])[params["k"]], {"linkage": z, "cophenetic": np.array(corr)})
    if algorithm == "DBSCAN":
        fit = DBSCAN(metric="precomputed", eps=params["eps"], min_samples=params["min_samples"]).fit(distances[metric])
        return Fit(fit.labels_, {"core_indices": fit.core_sample_indices_})
    fit = HDBSCAN(metric="precomputed", algorithm="brute", min_cluster_size=params["min_cluster_size"],
                  min_samples=params["min_samples"], cluster_selection_method="eom", copy=True).fit(distances[metric])
    return Fit(fit.labels_, {"probabilities": fit.probabilities_})


def evaluate(labels, distances, primary, cosine=None):
    assigned = labels >= 0
    group = labels[assigned]
    _, sizes = np.unique(group, return_counts=True)
    total = int(assigned.sum())
    counts = dict(observations=len(labels), assigned=total, clusters=len(sizes), noise=len(labels) - total,
                  coverage=total / len(labels), noise_fraction=1 - total / len(labels),
                  min_size=int(sizes.min()) if total else None, median_size=float(np.median(sizes)) if total else None,
                  max_size=int(sizes.max()) if total else None, largest_share=float(sizes.max() / total) if total else None,
                  singleton_clusters=int(np.count_nonzero(sizes == 1)))
    if total:
        probabilities = sizes / total
        counts["size_entropy"] = float(-np.sum(probabilities * np.log(probabilities)))
    scores = np.full(len(labels), np.nan)
    for name in distances:
        counts[f"{name}_silhouette"] = None
    counts.update(primary_silhouette=None, negative_silhouette_share=None, mean_intra_cosine=None)
    if 1 < len(sizes) < total:
        for name, distance in distances.items():
            selected = distance if assigned.all() else distance[np.ix_(assigned, assigned)]
            values = silhouette_samples(selected, group, metric="precomputed")
            counts[f"{name}_silhouette"] = float(values.mean())
            if name == primary:
                scores[assigned] = values
                counts.update(primary_silhouette=float(values.mean()), negative_silhouette_share=float(np.mean(values < 0)))
    if cosine is not None and total:
        pair_sum, pairs = 0., 0
        for label in np.unique(group):
            mask = labels == label
            n = int(mask.sum())
            if n > 1:
                pair_sum += n * (n - 1) - cosine[np.ix_(mask, mask)].sum()
                pairs += n * (n - 1)
        counts["mean_intra_cosine"] = float(pair_sum / pairs) if pairs else None
    return counts, scores
