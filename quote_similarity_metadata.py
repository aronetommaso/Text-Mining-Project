"""Weak thematic labels, screened author metadata, and matched random baselines."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse


K_VALUES = (5, 10, 20)
LENGTH_LABELS = ("1–10", "11–25", "26–50", "51+")
PAIR_GROUPS = ("G1 Same author, shared tags", "G2 Same author, no shared tags",
               "G3 Different authors, shared tags", "G4 Different authors, no shared tags")


def tag_jaccard(left: set[str], right: set[str]) -> float:
    """Use a missing value when either quote has no tags."""
    return len(left & right) / len(left | right) if left and right else np.nan


def quote_lengths(words: np.ndarray) -> np.ndarray:
    return np.digitize(words, [11, 26, 51])


def describe(values: np.ndarray) -> dict:
    points = np.asarray(values)
    points = points[np.isfinite(points)]
    if not len(points):
        return {key: (0 if key == "count" else np.nan) for key in
                ("count", "mean", "median", "std", "min", "p05", "p25", "p75", "p95", "p99", "max")}
    q05, q25, median, q75, q95, q99 = np.quantile(points, [.05, .25, .50, .75, .95, .99])
    return dict(count=len(points), mean=points.mean(dtype=np.float64), median=median, std=points.std(dtype=np.float64),
                min=points.min(), p05=q05, p25=q25, p75=q75, p95=q95, p99=q99, max=points.max())


def label_matrix(labels: list[set[str]]) -> tuple[sparse.csr_matrix, list[str]]:
    vocabulary = sorted(set().union(*labels))
    by_label = {label: i for i, label in enumerate(vocabulary)}
    locations = [(i, by_label[word]) for i, group in enumerate(labels) for word in sorted(group)]
    rows, columns = zip(*locations) if locations else ([], [])
    matrix = sparse.csr_matrix((np.ones(len(rows), dtype=np.int16), (rows, columns)), shape=(len(labels), len(vocabulary)))
    return matrix, vocabulary


@dataclass
class Metadata:
    quotes: pd.DataFrame
    authors: np.ndarray
    tagged: np.ndarray
    jaccard: np.ndarray
    lengths: np.ndarray
    tags: list[set[str]]
    name_sets: list[set[str]]
    cross_queries: np.ndarray
    cross_candidates: list[np.ndarray]


def cross_author_candidates(authors: np.ndarray, tagged: np.ndarray, k: int = 20) -> tuple[np.ndarray, list[np.ndarray]]:
    eligible = (authors >= 0) & tagged
    queries, candidates = [], []
    for query in np.flatnonzero(eligible):
        pool = np.flatnonzero(eligible & (authors != authors[query]))
        if len(pool) >= k:
            queries.append(query)
            candidates.append(pool)
    return np.asarray(queries, dtype=int), candidates


def metadata_for_quotes(quotes: pd.DataFrame, name_sets: list[set[str]]) -> Metadata:
    named = quotes["screened_author_key"].fillna("")
    authors = pd.factorize(named.mask(named.eq("")), sort=True)[0]
    tags = [set(values) if isinstance(values, (list, tuple, set, np.ndarray)) else set() for values in quotes["tags_normalized"]]
    membership, _ = label_matrix(tags)
    counts = membership.getnnz(axis=1)
    intersections = (membership @ membership.T).toarray()
    jaccard = np.full(intersections.shape, np.nan, dtype=np.float32)
    unions = counts[:, None] + counts - intersections
    tagged = counts > 0
    np.divide(intersections, unions, out=jaccard, where=tagged[:, None] & tagged)
    cross_queries, pools = cross_author_candidates(authors, tagged)
    return Metadata(quotes, authors, tagged, jaccard, quote_lengths(quotes["word_tokens"].to_numpy()), tags,
                    name_sets, cross_queries, pools)


class PairMetadata:
    """Fixed tag, author, and length masks for the same unordered corpus pairs."""

    def __init__(self, meta: Metadata, left: np.ndarray, right: np.ndarray):
        jaccard = meta.jaccard[left, right]
        tag_known = np.isfinite(jaccard)
        author_known = (meta.authors[left] >= 0) & (meta.authors[right] >= 0)
        same = meta.authors[left] == meta.authors[right]
        shared = jaccard > 0
        self.tag_known, self.author_known = tag_known, author_known
        self.groups = {
            ("Tag overlap", "Shared tags"): np.flatnonzero(tag_known & shared),
            ("Tag overlap", "No shared tags"): np.flatnonzero(tag_known & ~shared),
            ("Author", "Same screened author"): np.flatnonzero(author_known & same),
            ("Author", "Different screened authors"): np.flatnonzero(author_known & ~same),
        }
        for lo, hi in [(0, .25), (.25, .5), (.5, 1)]:
            self.groups["Tag Jaccard", f"({lo:g}, {hi:g}]"] = np.flatnonzero((jaccard > lo) & (jaccard <= hi))
        masks = [same & shared, same & ~shared, ~same & shared, ~same & ~shared]
        known = author_known & tag_known
        author_base = int(meta.authors.max()) + 1
        length_base = len(LENGTH_LABELS)
        length_key = np.minimum(meta.lengths[left], meta.lengths[right]) * length_base + np.maximum(meta.lengths[left], meta.lengths[right])
        author_pair = np.minimum(meta.authors[left], meta.authors[right]) * author_base + np.maximum(meta.authors[left], meta.authors[right])
        self.strata = {}
        for group, mask in zip(PAIR_GROUPS, masks):
            self.groups["Author and theme", group] = np.flatnonzero(known & mask)
            for key in np.unique(length_key[known & mask]):
                indices = np.flatnonzero(known & mask & (length_key == key))
                _, inverse, counts = np.unique(author_pair[indices], return_inverse=True, return_counts=True)
                self.strata[group, int(key)] = indices, inverse, counts
        self.common_length_strata = set.intersection(*[{key for label, key in self.strata if label == group} for group in PAIR_GROUPS])

    def evaluate(self, rid: str, values: np.ndarray) -> tuple[list[dict], list[dict]]:
        summaries = [dict(representation_id=rid, comparison=kind, pair_group=group, **describe(values[indices]))
                     for (kind, group), indices in self.groups.items()]
        strata = []
        for (group, length_key), (indices, units, counts) in self.strata.items():
            observations = values[indices]
            unit_mean = np.bincount(units, weights=observations) / counts
            strata.append(dict(representation_id=rid, pair_group=group, length_key=length_key,
                               length_band_a=LENGTH_LABELS[length_key // len(LENGTH_LABELS)],
                               length_band_b=LENGTH_LABELS[length_key % len(LENGTH_LABELS)], pairs=len(indices),
                               author_pair_units=len(unit_mean), pair_weighted_mean=observations.mean(dtype=np.float64),
                               author_pair_balanced_mean=unit_mean.mean(), common_length_stratum=length_key in self.common_length_strata))
        for row in summaries:
            if row["comparison"] == "Author and theme":
                subset = [x for x in strata if x["pair_group"] == row["pair_group"] and x["common_length_stratum"]]
                row["length_strata_in_balanced_estimate"] = len(subset)
                row["length_and_author_balanced_mean"] = (np.mean([x["author_pair_balanced_mean"] for x in subset]) if subset else np.nan)
        return summaries, strata


def masked_mean(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    counts = valid.sum(axis=1)
    totals = np.where(valid, values, 0).sum(axis=1, dtype=np.float64)
    return np.divide(totals, counts, out=np.full(len(counts), np.nan), where=counts > 0)


def neighborhood_metrics(meta: Metadata, queries: np.ndarray, neighbors: np.ndarray) -> dict[str, np.ndarray]:
    tags = meta.jaccard[queries[:, None], neighbors]
    tag_valid = np.isfinite(tags)
    known_author = (meta.authors[queries, None] >= 0) & (meta.authors[neighbors] >= 0)
    same = meta.authors[queries, None] == meta.authors[neighbors]
    return {"shared_tag_precision": masked_mean(tags > 0, tag_valid),
            "mean_tag_jaccard": masked_mean(tags, tag_valid),
            "same_author_rate": masked_mean(same, known_author),
            "tag_edge_coverage": tag_valid.mean(axis=1), "author_edge_coverage": known_author.mean(axis=1),
            "tagless_neighbor_fraction": (~meta.tagged[neighbors]).mean(axis=1)}


def macro_metrics(metrics: dict[str, np.ndarray]) -> dict:
    output = {}
    for key, values in metrics.items():
        valid = np.isfinite(values)
        output[key] = values[valid].mean() if valid.any() else np.nan
        output[f"{key}_evaluable_queries"] = int(valid.sum())
    return output


def ordinary_candidates(size: int) -> list[np.ndarray]:
    positions = np.arange(size)
    return [positions[positions != i] for i in positions]


def random_neighbors(pools: list[np.ndarray], rng: np.random.Generator, k: int) -> np.ndarray:
    """Draw uniformly without replacement within each query's allowed pool."""
    return np.stack([rng.choice(pool, size=k, replace=False) for pool in pools])


def baseline_draws(meta: Metadata, seed: int, n_draws: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    setups = [("All candidates", np.arange(len(meta.quotes)), ordinary_candidates(len(meta.quotes))),
              ("Cross-author", meta.cross_queries, meta.cross_candidates)]
    rows = []
    for mode, queries, pools in setups:
        for draw in range(n_draws):
            neighbors = random_neighbors(pools, rng, max(K_VALUES))
            for k in K_VALUES:
                rows.append(dict(mode=mode, k=k, draw=draw + 1, queries=len(queries),
                                 **macro_metrics(neighborhood_metrics(meta, queries, neighbors[:, :k]))))
    return pd.DataFrame(rows)


def baseline_comparison(observed: pd.DataFrame, random: pd.DataFrame) -> pd.DataFrame:
    measures = ["shared_tag_precision", "mean_tag_jaccard", "same_author_rate", "tag_edge_coverage",
                "author_edge_coverage", "tagless_neighbor_fraction"]
    by_draw = random.melt(id_vars=["mode", "k"], value_vars=measures, var_name="metric", value_name="random_score")
    stats = by_draw.groupby(["mode", "k", "metric"])["random_score"].agg(
        random_mean="mean", random_std="std", random_p05=lambda x: x.quantile(.05), random_p95=lambda x: x.quantile(.95)
    ).reset_index()
    measured = observed.melt(id_vars=["representation_id", "mode", "k", "queries"], value_vars=measures,
                             var_name="metric", value_name="observed")
    result = measured.merge(stats, on=["mode", "k", "metric"], validate="many_to_one")
    result["absolute_improvement"] = result["observed"] - result["random_mean"]
    return result


def per_tag_retrieval(meta: Metadata, rid: str, neighbors: np.ndarray, cross: np.ndarray) -> list[dict]:
    """For common individual tags, estimate retrieval of that tag among tagged neighbors."""
    frequency = Counter(tag for tags in meta.tags for tag in tags)
    tags = sorted(frequency, key=lambda tag: (-frequency[tag], tag))[:12]
    output = []
    for mode, queries, ranks in [("All candidates", np.arange(len(meta.quotes)), neighbors),
                                  ("Cross-author", meta.cross_queries, cross)]:
        for tag in tags:
            has_tag = np.fromiter((tag in values for values in meta.tags), dtype=bool)
            selected = has_tag[queries]
            candidates = ranks[selected, :10]
            values = masked_mean(has_tag[candidates], meta.tagged[candidates])
            scores = values[np.isfinite(values)]
            output.append(dict(representation_id=rid, mode=mode, tag=tag, query_count=int(selected.sum()),
                               evaluable_queries=len(scores), tag_precision_at_10=scores.mean() if len(scores) else np.nan))
    return output
