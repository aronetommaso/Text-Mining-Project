"""Build reusable direct and thematic profiles for screened authors."""

import argparse
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import xlogy
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import row_norms
from threadpoolctl import threadpool_limits

from clustering_experiments import (OUTPUT, PRIMARY, THRESHOLDS, assignment, digest, load_corpus, save_arrays,
                                    source_receipt, table)
from clustering_models import distance_spaces
from quote_representations import sha256_file, write_json
from quote_similarity import overlap_at_k


QUOTE_STAGE = OUTPUT / "QuoteLevel"
COHORT = OUTPUT / "AuthorCorpus"


def author_stage(approach):
    return OUTPUT / "AuthorLevel" / approach.title()


@dataclass
class Authors:
    index: pd.DataFrame
    members: list[np.ndarray]

    @property
    def ids(self):
        return self.index.author_id.to_numpy(dtype=str)

    def supports(self, threshold):
        return self.index.quote_count.to_numpy() >= threshold


def make_authors(metadata, ids):
    source = metadata.quotes[["screened_author_key", "screened_author"]].copy()
    source["position"] = np.arange(len(ids))
    groups, rows = [], []
    for key, group in source.dropna(subset=["screened_author_key"]).groupby("screened_author_key", sort=True):
        positions = group.position.to_numpy()
        if len(positions) != len(set(ids[positions])):
            raise ValueError(f"Duplicate canonical quotes for {key}.")
        count = len(positions)
        names = group.screened_author.dropna().value_counts()
        name = sorted(names[names.eq(names.max())].index)[0] if not names.empty else key
        rows.append(dict(author_id=key, author=name, quote_count=count,
                         canonical_quote_ids=" ".join(map(str, ids[positions])),
                         **{f"eligible_{n}": count >= n for n in THRESHOLDS},
                         exclusion_reason="Fewer than five screened quotes" if count < 5 else ""))
        groups.append(positions)
    return Authors(pd.DataFrame(rows), groups)


def save_cohorts(authors, corpus):
    table(COHORT / "author_eligibility.csv", authors.index)
    counts = authors.index.quote_count
    summary = []
    for n in (1, *THRESHOLDS):
        selected = counts[counts.ge(n)]
        summary.append(dict(threshold=n, eligible_authors=len(selected), eligible_quotes=selected.sum(),
                            author_coverage=len(selected) / len(counts), quote_coverage=selected.sum() / len(corpus.ids),
                            screened_quote_coverage=selected.sum() / counts.sum(),
                            mean_quotes=selected.mean(), median_quotes=selected.median(),
                            min_quotes=selected.min(), max_quotes=selected.max()))
    table(COHORT / "author_threshold_summary.csv", summary)
    unscreened = corpus.metadata.quotes.loc[corpus.metadata.authors < 0, ["canonical_quote_id", "author"]].copy()
    unscreened["exclusion_reason"] = "No unique screened author attribution"
    table(COHORT / "unscreened_quotes.csv", unscreened)


def pool_vectors(x, groups):
    sizes = np.array([len(rows) for rows in groups])
    weights = sparse.csr_matrix((np.repeat(1 / sizes, sizes), (np.repeat(np.arange(len(groups)), sizes),
                                                               np.concatenate(groups))),
                                shape=(len(groups), x.shape[0]))
    averages = weights @ x
    return normalize(averages), row_norms(averages)


def thematic_profiles(quote_labels, groups, include_noise=False):
    themes = np.unique(quote_labels[quote_labels >= 0]).astype(int)
    columns = np.r_[themes, -1] if include_noise else themes
    counts = np.array([[np.count_nonzero(quote_labels[rows] == label) for label in columns] for rows in groups], dtype=int)
    total = np.array([len(rows) for rows in groups])
    assigned = np.array([np.count_nonzero(quote_labels[rows] >= 0) for rows in groups])
    coverage = assigned / total
    valid = np.ones(len(groups), dtype=bool) if include_noise else (assigned >= 5) & (coverage >= .5)
    denominators = counts.sum(axis=1)
    profiles = np.divide(counts, denominators[:, None], out=np.zeros(counts.shape, dtype=float), where=denominators[:, None] > 0)
    if not np.allclose(profiles[valid].sum(axis=1), 1):
        raise ValueError("Thematic profiles must sum to one for eligible authors.")
    return counts, profiles, columns, valid, assigned, coverage


def similarity_tables(stage, profile, authors, x, valid, thematic):
    if not valid.any():
        return []
    locations = np.flatnonzero(valid)
    _, distances = distance_spaces(x[locations], thematic)
    results, edges = [], []
    for n in THRESHOLDS:
        local = np.flatnonzero(authors.supports(n)[locations])
        ids = authors.ids[locations[local]]
        for metric, full in distances.items():
            if metric == "euclidean":
                continue
            d = full[np.ix_(local, local)]
            left, right = np.triu_indices(len(ids), 1)
            results.extend(dict(representation=profile, threshold=n, metric=metric, author_a=ids[i], author_b=ids[j],
                                distance=d[i, j], similarity=1 - d[i, j] if metric == "cosine" else np.nan)
                           for i, j in zip(left, right))
            np.fill_diagonal(d, np.inf)
            ranking = np.argsort(d, axis=1, kind="stable")[:, :min(5, max(0, len(ids)-1))]
            edges.extend(dict(representation=profile, threshold=n, metric=metric, author_id=ids[i],
                              neighbor_id=ids[j], rank=k, distance=d[i, j])
                         for i, row in enumerate(ranking) for k, j in enumerate(row, 1))
    table(stage / "Similarity" / f"{profile}_pairs.csv", results)
    table(stage / "Similarity" / f"{profile}_neighbors.csv", edges)
    return edges


def store_profile(stage, profile, authors, x, valid, diagnostics, identity, **metadata):
    path = stage / "Representations"
    path.mkdir(parents=True, exist_ok=True)
    matrix = path / f"{profile}.npz"
    sparse_input = sparse.issparse(x)
    if sparse_input:
        temporary = matrix.with_suffix(".tmp")
        with temporary.open("wb") as stream:
            sparse.save_npz(stream, x.tocsr())
        temporary.replace(matrix)
    else:
        save_arrays(matrix, matrix=x)
    rows = path / f"{profile}_rows.csv"
    table(rows, authors.index.assign(profile_valid=valid, **diagnostics))
    record = dict(representation=profile, matrix_path=matrix.relative_to(stage).as_posix(), matrix_sha256=sha256_file(matrix),
                  row_path=rows.relative_to(stage).as_posix(), row_sha256=sha256_file(rows), input_fingerprint=identity,
                  dimensions=x.shape[1], authors=len(valid), valid_profiles=int(valid.sum()), sparse=sparse_input, **metadata)
    write_json(path / f"{profile}.json", record)
    return record


def build_direct(stage, authors, corpus):
    manifests, edges = [], []
    for rid in PRIMARY:
        profile = "A" + rid[1:]
        x = corpus.matrix(rid)
        pooled, norms = pool_vectors(x, authors.members)
        valid = norms > 1e-12
        summary = []
        for i, positions in enumerate(authors.members):
            subset = x[positions]
            product = subset @ subset.T
            product = product.toarray() if sparse.issparse(product) else product
            values = product[np.triu_indices(len(positions), 1)]
            centroid = pooled[i:i+1]
            cosine = subset @ centroid.T
            cosine = cosine.toarray() if sparse.issparse(cosine) else cosine
            summary.append(dict(author_id=authors.ids[i], representation=profile, quote_count=len(positions),
                                mean_within_cosine=values.mean() if len(values) else np.nan,
                                median_within_cosine=np.median(values) if len(values) else np.nan,
                                mean_cosine_to_centroid=np.mean(cosine) if valid[i] else np.nan, raw_centroid_norm=norms[i]))
        table(stage / "Representations" / f"{profile}_diagnostics.csv", summary)
        identity = digest([corpus.identity, rid])
        manifests.append(store_profile(stage, profile, authors, pooled, valid, {"raw_centroid_norm": norms}, identity,
                                       quote_representation=rid))
        edges.extend(similarity_tables(stage, profile, authors, pooled, valid, False))
        print(f"Built {profile} for {valid.sum()} screened authors.", flush=True)
    return manifests, edges


def build_thematic(stage, authors, corpus):
    sources = pd.read_csv(QUOTE_STAGE / "thematic_source_partitions.csv")
    profiles = pd.read_csv(QUOTE_STAGE / "cluster_profiles.csv")
    manifests, edges = [], []
    for source in sources.to_dict("records"):
        saved = assignment(QUOTE_STAGE, source)
        if not np.array_equal(saved["ids"], corpus.ids):
            raise ValueError("Source quote assignments fail canonical alignment.")
        labels = saved["labels"]
        modes = ("inclusive", "assigned") if (labels < 0).any() else ("assigned",)
        for mode in modes:
            profile = f"T{source['representation'][1:]}-{source['experiment_id'].split('-')[-1]}-{mode}"
            counts, x, columns, valid, assigned, coverage = thematic_profiles(labels, authors.members, mode == "inclusive")
            evidence = profiles.loc[profiles.experiment_id.eq(source["experiment_id"])].set_index("cluster")
            column_labels = ["Unassigned quotes" if j < 0 else evidence.at[j, "profile_label"] for j in columns]
            table(stage / "Representations" / f"{profile}_columns.csv",
                  dict(column=np.arange(len(columns)), source_cluster=columns, profile_label=column_labels))
            save_arrays(stage / "Representations" / f"{profile}_counts.npz", counts=counts, source_labels=labels,
                        canonical_quote_ids=corpus.ids, author_ids=authors.ids, source_clusters=columns)
            theme_only = counts[:, columns >= 0]
            norm = np.divide(theme_only, assigned[:, None], out=np.zeros(theme_only.shape, dtype=float),
                             where=assigned[:, None] > 0)
            entropy = -xlogy(norm, norm).sum(axis=1)
            detail = dict(assigned_quotes=assigned, coverage=coverage, thematic_entropy=np.where(assigned > 0, entropy, np.nan),
                          effective_themes=np.where(assigned > 0, np.exp(entropy), np.nan),
                          occupied_themes=np.count_nonzero(theme_only, axis=1),
                          dominant_theme=np.where(assigned > 0, columns[columns >= 0][norm.argmax(axis=1)], -1),
                          dominant_theme_share=np.where(assigned > 0, norm.max(axis=1), np.nan),
                          profile_exclusion_reason=np.where(valid, "", "Below five assigned quotes or 50% coverage"))
            coverage_path = stage / "Representations" / f"{profile}_counts.npz"
            manifests.append(store_profile(stage, profile, authors, x, valid, detail,
                                           digest([corpus.identity, source["assignment_sha256"], mode]),
                                           quote_representation=source["representation"], source_experiment=source["experiment_id"],
                                           source_assignment_sha256=source["assignment_sha256"], source_quote_clusters=len(norm[0]),
                                           noise_mode=mode, counts_sha256=sha256_file(coverage_path)))
            edges.extend(similarity_tables(stage, profile, authors, x, valid, True))
            print(f"Built {profile} for {valid.sum()} screened authors.", flush=True)
    return manifests, edges


def nearest_agreement(edges):
    rows = []
    for (threshold, metric), group in edges.groupby(["threshold", "metric"]):
        neighbors = {key: block for key, block in group.groupby("representation")}
        for a, b in combinations(neighbors, 2):
            left, right = neighbors[a], neighbors[b]
            shared = sorted(set(left.author_id) & set(right.author_id))
            population = set(shared)
            pools = [frame.loc[frame.neighbor_id.isin(population)].groupby("author_id").neighbor_id.agg(set)
                     for frame in (left, right)]
            overlap = [len(pools[0].get(i, set()) & pools[1].get(i, set())) /
                       max(len(pools[0].get(i, set())), len(pools[1].get(i, set())), 1) for i in shared]
            rows.append(dict(threshold=threshold, metric=metric, representation_a=a, representation_b=b,
                             authors=len(shared), top5_overlap=np.mean(overlap) if shared else np.nan))
    return rows


def load_profile(stage, manifest, authors):
    for key in ("matrix", "row"):
        if sha256_file(stage / manifest[f"{key}_path"]) != manifest[f"{key}_sha256"]:
            raise ValueError(f"Invalid {key} hash for {manifest['representation']}.")
    rows = pd.read_csv(stage / manifest["row_path"], dtype={"author_id": str})
    if not np.array_equal(rows.author_id.to_numpy(dtype=str), authors.ids):
        raise ValueError("Author representation fails canonical alignment.")
    file = stage / manifest["matrix_path"]
    if manifest["sparse"]:
        x = sparse.load_npz(file)
    else:
        with np.load(file, allow_pickle=False) as data:
            x = data["matrix"]
    if x.shape != (len(authors.ids), manifest["dimensions"]):
        raise ValueError("Author representation shape does not match the manifest.")
    return x, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approach", required=True, choices=("direct", "thematic"))
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    corpus = load_corpus()
    authors = make_authors(corpus.metadata, corpus.ids)
    save_cohorts(authors, corpus)
    stage = author_stage(args.approach)
    manifest_path = stage / "author_representation_manifest.csv"
    root = stage / "representation_receipt.json"
    files = [QUOTE_STAGE / "thematic_source_partitions.csv", QUOTE_STAGE / "cluster_profiles.csv"]
    source_hashes = {path.name: sha256_file(path) for path in files} if args.approach == "thematic" else {}
    identity = digest([corpus.identity, args.approach, source_hashes, sha256_file(Path(__file__))])
    if args.reuse and root.is_file():
        saved = source_receipt(root)
        if saved["input"] == identity and all((stage / f).is_file() and sha256_file(stage / f) == h
                                              for f, h in saved["outputs"].items()):
            print(f"Reused verified {args.approach} profiles.", flush=True)
            return
    with threadpool_limits(limits=4):
        build = build_direct if args.approach == "direct" else build_thematic
        records, edges = build(stage, authors, corpus)
    table(manifest_path, records)
    neighbors = pd.DataFrame(edges)
    table(stage / "Similarity" / "nearest_authors.csv", neighbors)
    table(stage / "Similarity" / "nearest_author_agreement.csv", nearest_agreement(neighbors))
    output_files = [manifest_path, *list((stage / "Representations").glob("*")), *list((stage / "Similarity").glob("*"))]
    write_json(root, dict(input=identity, outputs={p.relative_to(stage).as_posix(): sha256_file(p) for p in output_files}))


if __name__ == "__main__":
    main()
