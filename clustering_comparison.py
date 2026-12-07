"""Compare and perturb completed quote and author clustering experiments."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations, product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy import sparse
from scipy.spatial.distance import jensenshannon, pdist, squareform
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from threadpoolctl import threadpool_limits

from author import save_figure
from author_clustering import validated_profiles
from author_representations import author_stage, make_authors, pool_vectors, thematic_profiles
from clustering_experiments import (OUTPUT, assignment, digest, load_corpus, rank_results, save_arrays, source_receipt,
                                    table)
from clustering_figures import heatmap, short
from clustering_models import distance_spaces, evaluate, fit_model
from quote_clustering import STAGE as QUOTES
from quote_representations import sha256_file, write_json


COMPARISON = OUTPUT / "Comparison"
ROBUST = OUTPUT / "Robustness"
SEEDS = range(42, 52)


def agreement(ids_a, labels_a, ids_b, labels_b):
    common, a, b = np.intersect1d(ids_a, ids_b, return_indices=True)
    left, right = labels_a[a], labels_b[b]
    keep = (left >= 0) & (right >= 0)
    n = len(common)
    assigned_left, assigned_right = left[keep], right[keep]
    stats = dict(common_observations=n, commonly_assigned=int(keep.sum()),
                 assigned_coverage=float(keep.mean()) if n else np.nan,
                 noise_agreement=float(np.mean((left < 0) == (right < 0))) if n else np.nan,
                 both_noise=int(((left < 0) & (right < 0)).sum()), ari=np.nan, ami=np.nan,
                 co_cluster_agreement=np.nan, co_cluster_jaccard=np.nan)
    if keep.sum() >= 2:
        stats.update(ari=adjusted_rand_score(assigned_left, assigned_right),
                     ami=adjusted_mutual_info_score(assigned_left, assigned_right))
        i, j = np.triu_indices(keep.sum(), 1)
        same_left, same_right = assigned_left[i] == assigned_left[j], assigned_right[i] == assigned_right[j]
        stats["co_cluster_agreement"] = float(np.mean(same_left == same_right))
        union = np.count_nonzero(same_left | same_right)
        stats["co_cluster_jaccard"] = float(np.count_nonzero(same_left & same_right) / union) if union else np.nan
    return stats, common, left, right


def top_five(distance):
    d = distance.copy()
    np.fill_diagonal(d, np.inf)
    return np.argsort(d, axis=1, kind="stable")[:, :min(5, max(0, len(d)-1))]


def mean_overlap(a, b):
    return float(np.mean([len(set(left) & set(right)) / max(1, len(left), len(right))
                          for left, right in zip(a, b)])) if len(a) else np.nan


def profile_distances(matrix, author_ids, selected, thematic):
    pos = pd.Index(author_ids).get_indexer(selected)
    if (pos < 0).any():
        raise ValueError("An author is missing from the validated profile index.")
    return distance_spaces(matrix[pos], thematic)[1]["hellinger" if thematic else "cosine"]


def tags_by_author(corpus, authors):
    tags = sorted(set().union(*corpus.metadata.tags))
    positions = {tag: i for i, tag in enumerate(tags)}
    profiles = np.zeros((len(authors.ids), len(tags)))
    coverage = np.zeros(len(authors.ids))
    for i, group in enumerate(authors.members):
        tagged = [corpus.metadata.tags[j] for j in group if corpus.metadata.tags[j]]
        for items in tagged:
            profiles[i, [positions[tag] for tag in items]] += 1 / len(items)
        if tagged:
            profiles[i] /= len(tagged)
        coverage[i] = len(tagged) / len(group)
    return profiles, tags, coverage


def compare(corpus, authors, blocks):
    direct, thematic = blocks
    rows, pairs, membership = [], [], []
    details = [pd.read_csv(block[0] / "detail_finalists.csv") for block in blocks]
    distances = {}
    relevant = {name: author for name, author in zip(authors.ids, authors.index.author)}
    tags, terms, coverage = tags_by_author(corpus, authors)
    save_arrays(COMPARISON / "tag_metadata_baseline.npz", ids=authors.ids, profiles=tags, tags=np.array(terms), coverage=coverage)
    baseline, tabled = [], set()
    for b, c in product(details[0].to_dict("records"), details[1].to_dict("records")):
        if b["threshold"] != c["threshold"]:
            continue
        ia, ib = b["experiment_id"], c["experiment_id"]
        saved_a, saved_b = assignment(direct[0], b), assignment(thematic[0], c)
        info, ids, left, right = agreement(saved_a["ids"], saved_a["labels"], saved_b["ids"], saved_b["labels"])
        if len(ids) < 2:
            continue
        for side, row, block in (("B", b, direct), ("C", c, thematic)):
            cache_key = row["representation"], tuple(ids)
            if cache_key not in distances:
                distances[cache_key] = profile_distances(block[1][row["representation"]][0], authors.ids, ids, side == "C")
        da, dc = (distances[(row["representation"], tuple(ids))] for row in (b, c))
        nns = mean_overlap(top_five(da), top_five(dc))
        key = dict(direct_experiment=ia, thematic_experiment=ib, direct_representation=b["representation"],
                   thematic_representation=c["representation"], threshold=b["threshold"])
        rows.append(dict(**key, nearest_author_overlap=nns, **info))
        for a_label in np.unique(left):
            for b_label in np.unique(right):
                membership.append(dict(**key, direct_cluster=a_label, thematic_cluster=b_label,
                                       authors=np.count_nonzero((left == a_label) & (right == b_label))))
        for side, row, d in (("B", b, da), ("C", c, dc)):
            tag_key = (row["experiment_id"], tuple(ids))
            if tag_key in tabled:
                continue
            tabled.add(tag_key)
            locations = pd.Index(authors.ids).get_indexer(ids)
            usable = coverage[locations] > 0
            x = tags[locations[usable]]
            if len(x) >= 2:
                tag_distance = squareform(pdist(x, lambda p, q: jensenshannon(p, q, base=2)))
                baseline.append(dict(approach=side, experiment_id=row["experiment_id"], representation=row["representation"],
                                     threshold=b["threshold"], matched_authors=len(x),
                                     tag_top5_overlap=mean_overlap(top_five(d[np.ix_(usable, usable)]), top_five(tag_distance))))
        if b["threshold"] == 5:
            i, j = np.triu_indices(len(ids), 1)
            known = (left[i] >= 0) & (right[i] >= 0) & (left[j] >= 0) & (right[j] >= 0)
            together_a, together_c = left[i] == left[j], right[i] == right[j]
            relations = (("Both", together_a & together_c), ("Direct only", together_a & ~together_c),
                         ("Thematic only", ~together_a & together_c))
            for relation, mask in relations:
                selected = np.flatnonzero(known & mask)
                ranking = (da[i[selected], j[selected]] + dc[i[selected], j[selected]]).argsort()
                for pair in selected[ranking[:3]]:
                    a, b_pos = i[pair], j[pair]
                    pairs.append(dict(**key, grouping=relation, author_a=relevant[ids[a]], author_b=relevant[ids[b_pos]],
                                      author_id_a=ids[a], author_id_b=ids[b_pos], cosine_distance=da[a, b_pos],
                                      hellinger_distance=dc[a, b_pos]))
    table(OUTPUT / "cross_approach_comparison.csv", rows)
    table(COMPARISON / "author_contingencies.csv", membership)
    table(COMPARISON / "author_pair_examples.csv", pairs)
    table(COMPARISON / "metadata_tag_neighbor_agreement.csv", baseline)


def refit(base, x, distances, primary, seed):
    spec = dict(algorithm=base["algorithm"], fit_metric=base["fit_metric"], seed=int(seed),
                params=json.loads(base["hyperparameters"]))
    start = perf_counter()
    if x.shape[0] < 3 or spec["params"].get("k", 0) >= x.shape[0]:
        return None, dict(status="skipped", error="Too few observations for a valid refit", seconds=perf_counter()-start)
    try:
        labels = fit_model(x, distances, spec).labels
        metrics, _ = evaluate(labels, distances, primary)
        return labels, dict(status="valid" if metrics["primary_silhouette"] is not None else "degenerate",
                            seconds=perf_counter()-start, **metrics)
    except (ValueError, RuntimeError, FloatingPointError, MemoryError) as error:
        return None, dict(status="failed", error=str(error), seconds=perf_counter()-start)


def sliced(distances, ids):
    return {key: values[np.ix_(ids, ids)] for key, values in distances.items()}


def perturbation(base, original, ids, subset, matrix, distances, primary, method, draw, seed, records,
                 grouping=None, reuse=False, partitions=None):
    key = dict(experiment_id=base["experiment_id"], representation=base["representation"], approach=base["approach"],
               threshold=int(base["threshold"]), algorithm=base["algorithm"], perturbation=method, draw=int(draw), seed=int(seed),
               hyperparameters=base["hyperparameters"])
    name = digest([key, ids[subset].tolist(), sha256_file(Path(__file__))])[:26]
    directory = ROBUST / "Refits"
    receipt = directory / f"{name}.json"
    out = directory / f"{name}.npz"
    labels, stats = None, None
    if reuse and receipt.is_file() and out.is_file():
        saved = source_receipt(receipt)
        if sha256_file(out) == saved["sha256"]:
            with np.load(out, allow_pickle=False) as data:
                if np.array_equal(data["ids"], ids[subset]):
                    labels, stats = data["labels"], saved["metrics"]
    if stats is None:
        labels, stats = refit(base, matrix[subset], sliced(distances, subset), primary, seed)
        if labels is not None:
            save_arrays(out, ids=ids[subset], labels=labels)
            write_json(receipt, dict(sha256=sha256_file(out), metrics=stats))
    row = dict(**key, **stats)
    if labels is not None:
        row.update(agreement(original["ids"], original["labels"], ids[subset], labels)[0])
        if partitions is not None:
            partitions.append((draw, ids[subset], labels))
        if grouping is not None:
            grouping(ids[subset], labels)
    records.append(row)


def seed_runs(row, original, x, d, primary, records, pairs, reuse):
    if row["algorithm"] not in ("K-Means", "Spherical K-Means"):
        return
    partitions = []
    for seed in SEEDS:
        perturbation(row, original, original["ids"], np.arange(len(original["ids"])), x, d, primary,
                     "Initialization", seed, seed, records, reuse=reuse, partitions=partitions)
    summarize_seed_pairs(row, partitions, pairs)


def summarize_seed_pairs(row, partitions, pairs):
    for (a, ids_a, left), (b, ids_b, right) in combinations(partitions, 2):
        pairs.append(dict(experiment_id=row["experiment_id"], seed_a=a, seed_b=b,
                          **agreement(ids_a, left, ids_b, right)[0]))


def quote_robustness(corpus, rows, pairs, reuse):
    finalists = pd.read_csv(QUOTES / "detail_finalists.csv")
    for rid, group in finalists.groupby("representation"):
        x, d = distance_spaces(corpus.matrix(rid))
        for row in group.to_dict("records"):
            original = assignment(QUOTES, row)
            jobs = []
            if row["algorithm"] in ("K-Means", "Spherical K-Means"):
                jobs.extend(("Initialization", seed, seed, np.arange(len(corpus.ids))) for seed in SEEDS)
            for fraction in (.8, .9):
                rng = np.random.default_rng(42 + int(100 * fraction))
                for i in range(20):
                    subset = np.sort(rng.choice(len(corpus.ids), size=round(len(corpus.ids)*fraction), replace=False))
                    jobs.append((f"Subsample {fraction:.0%}", i+1, 42, subset))

            def execute(job):
                method, draw, seed, subset = job
                outcome, partitions = [], []
                perturbation(row, original, corpus.ids, subset, x, d, "cosine", method, draw, seed, outcome,
                             reuse=reuse, partitions=partitions if method == "Initialization" else None)
                return outcome[0], partitions

            seeds = []
            with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=4) as executor:
                for outcome, partitions in executor.map(execute, jobs):
                    rows.append(outcome)
                    seeds.extend(partitions)
                    if outcome["draw"] == 20:
                        print(f"{rid}: completed {outcome['perturbation'].lower()}.", flush=True)
            summarize_seed_pairs(row, seeds, pairs)
        print(f"Completed quote robustness for {rid}.", flush=True)


def draw_author_quotes(groups, rng):
    return [rng.choice(group, size=len(group), replace=True) for group in groups]


def author_robustness(corpus, authors, blocks, rows, pairs, reuse):
    deviations, unstable = [], []
    for stage, profiles in blocks:
        choices = pd.read_csv(stage / "detail_finalists.csv")
        main = choices.loc[choices.threshold.eq(5)]
        for row in main.to_dict("records"):
            rid = row["representation"]
            x, idx, info = profiles[rid]
            thematic = "source_experiment" in info
            primary = "hellinger" if thematic else "cosine"
            mask = idx.profile_valid.to_numpy(dtype=bool)
            first = authors.supports(5) & mask
            valid = np.flatnonzero(first)
            ids = authors.ids[first]
            if len(ids) < 3:
                continue
            features, d = distance_spaces(x[first], thematic)
            original = assignment(stage, row)
            if not np.array_equal(original["ids"], ids):
                raise ValueError("Author stability IDs differ from original assignments.")
            seed_runs(row, original, features, d, primary, rows, pairs, reuse)
            for threshold in (10, 20):
                local = np.flatnonzero(authors.supports(threshold)[first])
                runs = []
                perturbation(row, original, ids, local, features, d, primary, f"Fixed threshold {threshold}",
                             threshold, 42, rows, reuse=reuse, partitions=runs)
                if len(local) > 1:
                    a = top_five(d[primary])[local]
                    new = local[top_five(d[primary][np.ix_(local, local)])]
                    rows[-1]["nearest_overlap"] = mean_overlap(a, new)
                if runs:
                    _, subset_ids, labels = runs[0]
                    _, observed, before, after = agreement(original["ids"], original["labels"], subset_ids, labels)
                    for i, a_id in enumerate(observed):
                        joint = (before >= 0) & (after >= 0)
                        a_set = set(observed[joint & (before == before[i])]) - {a_id} if before[i] >= 0 else set()
                        b_set = set(observed[joint & (after == after[i])]) - {a_id} if after[i] >= 0 else set()
                        overlap = len(a_set & b_set) / len(a_set | b_set) if a_set or b_set else np.nan
                        unstable.append(dict(experiment_id=row["experiment_id"], author_id=a_id, threshold=threshold,
                                             co_membership_overlap=overlap, noise_changed=(before[i] < 0) != (after[i] < 0)))
                high = choices.loc[choices.representation.eq(rid) & choices.threshold.eq(threshold)]
                if not high.empty:
                    other = assignment(stage, high.iloc[0])
                    rows.append(dict(experiment_id=row["experiment_id"], representation=rid, approach=row["approach"],
                                     threshold=threshold, algorithm=row["algorithm"], perturbation=f"Reselected threshold {threshold}",
                                     status="valid", primary_silhouette=high.iloc[0].primary_silhouette,
                                     **agreement(original["ids"], original["labels"], other["ids"], other["labels"])[0]))

            groups = [authors.members[i] for i in valid]
            if thematic:
                path = stage / "Representations" / f"{rid}_counts.npz"
                if sha256_file(path) != info["counts_sha256"]:
                    raise ValueError("Thematic bootstrap source checksum mismatch.")
                with np.load(path, allow_pickle=False) as data:
                    source_labels = data["source_labels"]
                noise_inclusive = info["noise_mode"] == "inclusive"
            else:
                quote_matrix = corpus.matrix(info["quote_representation"])
            rng = np.random.default_rng(42)
            for draw in range(1, 101):
                boot = draw_author_quotes(groups, rng)
                if thematic:
                    _, matrix, _, keep, _, _ = thematic_profiles(source_labels, boot, noise_inclusive)
                    deviation = np.linalg.norm(np.sqrt(x[valid])-np.sqrt(matrix), axis=1) / np.sqrt(2)
                else:
                    matrix, norms = pool_vectors(quote_matrix, boot)
                    keep = norms > 1e-12
                    dots = (x[valid].multiply(matrix).sum(axis=1).A1 if sparse.issparse(matrix)
                            else np.sum(x[valid]*matrix, axis=1))
                    deviation = np.clip(dots, -1, 1)
                deviations.extend(dict(experiment_id=row["experiment_id"], representation=rid, approach=row["approach"],
                                       author_id=key, supports=len(group), draw=draw, profile_valid=bool(keep[j]),
                                       metric="Hellinger distance" if thematic else "Cosine similarity",
                                       deviation=deviation[j] if keep[j] else np.nan)
                                  for j, (key, group) in enumerate(zip(ids, groups)))
                if draw <= 20 and keep.sum() >= 2:
                    space, metrics = distance_spaces(matrix[keep], thematic)
                    perturbation(row, original, ids[keep], np.arange(keep.sum()), space, metrics, primary,
                                 "Author bootstrap", draw, 42, rows, reuse=reuse)
            print(f"Completed author robustness for {rid}.", flush=True)
    table(ROBUST / "bootstrap_author_profiles.csv", deviations)
    table(ROBUST / "threshold_author_membership.csv", unstable)


def reduction(rows):
    frame = pd.DataFrame(rows)
    columns = ["experiment_id", "representation", "approach", "algorithm", "perturbation"]
    summary = frame.groupby(columns, dropna=False).agg(
        trials=("status", "size"), mean_ari=("ari", "mean"), mean_ami=("ami", "mean"),
        silhouette_mean=("primary_silhouette", "mean"), silhouette_std=("primary_silhouette", "std"),
        silhouette_min=("primary_silhouette", "min"), silhouette_max=("primary_silhouette", "max"),
        common_mean=("common_observations", "mean"), coverage_mean=("assigned_coverage", "mean"),
        noise_agreement_mean=("noise_agreement", "mean")).reset_index()
    return frame, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse", action="store_true")
    mode.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    blocks = None
    if not args.figures_only:
        corpus = load_corpus()
        authors = make_authors(corpus.metadata, corpus.ids)
        blocks = [(stage, {record["representation"]: (matrix, index, record)
                           for record, matrix, index in validated_profiles(stage, authors)})
                  for stage in (author_stage("direct"), author_stage("thematic"))]
        with threadpool_limits(limits=4):
            compare(corpus, authors, blocks)
            rows, pairs = [], []
            quote_robustness(corpus, rows, pairs, args.reuse)
            author_robustness(corpus, authors, blocks, rows, pairs, args.reuse)
        frame, summary = reduction(rows)
        table(ROBUST / "refit_results.csv", frame)
        table(ROBUST / "initialization_seed_pairs.csv", pairs)
        table(OUTPUT / "stability_summary.csv", summary)
    from clustering_report import finalize

    finalize(OUTPUT)
    print(f"Saved end-to-end clustering reports in {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
