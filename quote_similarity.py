"""Audit similarities and exact neighborhoods from the saved English Quotes representations."""

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata
from sklearn.utils.extmath import row_norms, safe_sparse_dot
from threadpoolctl import threadpool_limits

from quote_preprocessing import PROTECTED_NEGATIONS
from quote_representations import INDEX_COLUMNS, SELECTED_NAMES, load_corpus, sha256_file, write_json
from quote_similarity_metadata import (K_VALUES, LENGTH_LABELS, PAIR_GROUPS, PairMetadata, baseline_comparison,
                                       baseline_draws, describe, macro_metrics, metadata_for_quotes, neighborhood_metrics,
                                       per_tag_retrieval)


ROOT = Path(__file__).resolve().parent / "output" / "Authors"
REP_IDS = tuple(f"R{i:02d}" for i in range(1, 22))
SEED = 42
ZERO_TOLERANCE = 1e-7
NORM_TOLERANCE = 2e-6
PAIR_SAMPLE_SIZE = 120_000
BASELINE_DRAWS = 50
QUALITATIVE_REPS = ("R02", "R04", "R09", "R14", "R17", "R21")
CONTROLLED = {
    ("R03", "R04"): "Standard stopword filtering", ("R04", "R05"): "Dialogue stopword trial",
    ("R04", "R06"): "Stemming", ("R04", "R07"): "Lemmatization", ("R03", "R08"): "Adding bigrams",
    ("R04", "R09"): "Adding filtered bigrams", ("R16", "R17"): "GloVe stopword filtering",
    ("R16", "R18"): "GloVe IDF weighting", ("R17", "R19"): "Filtered GloVe IDF weighting",
    ("R20", "R21"): "MiniLM chunking",
    **{pair: "P5 LSA dimensionality" for pair in combinations(("R10", "R11", "R12"), 2)},
    **{pair: "P10 LSA dimensionality" for pair in combinations(("R13", "R14", "R15"), 2)},
}
OUTPUT_DIRS = ("Validation", "PairwiseSimilarity", "Neighborhoods", "RepresentationAgreement", "MetadataAnalysis",
               "LinguisticSensitivity", "figures")


def csv(path: Path, rows) -> None:
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.9g")


def checked_row_alignment(rows: pd.DataFrame, expected: pd.DataFrame) -> None:
    if not rows["canonical_quote_id"].is_unique or rows[INDEX_COLUMNS].isna().any().any():
        raise ValueError("Every representation row needs a unique canonical ID and complete index fields.")
    if not rows[INDEX_COLUMNS].equals(expected[INDEX_COLUMNS]):
        raise ValueError("Step 2 row order or IDs differ from the validated preprocessing order.")


def common_nonzero_rows(zero_by_rep: dict[str, np.ndarray], low: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    valid_with_low = ~np.logical_or.reduce(list(zero_by_rep.values()))
    return np.flatnonzero(valid_with_low & ~low), np.flatnonzero(valid_with_low)


def artifact_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise FileNotFoundError(f"Step 2 artifact is missing or outside its manifest directory: {relative}.")
    return path


@dataclass
class Inputs:
    corpus: object
    manifest: pd.DataFrame
    summary: pd.DataFrame
    low: pd.DataFrame
    zero: pd.DataFrame
    chunking: pd.DataFrame
    matrix_paths: dict[str, Path]
    vocabularies: dict[str, list[str]]
    identity: dict


def load_inputs(step2: Path, prepared: Path, preprocessing: Path) -> Inputs:
    corpus = load_corpus(prepared, preprocessing)
    sources = ("representation_manifest.csv", "representation_summary.csv", "row_index.csv", "input_fingerprints.json",
               "zero_vectors.csv", "LSA/low_projection_norm_rows.csv", "LSA/lsa_diagnostics.csv",
               "SentenceBERT/truncation_vs_chunking.csv")
    fingerprints = {file: sha256_file(artifact_path(step2, file)) for file in sources}
    supplied = json.loads((step2 / "input_fingerprints.json").read_text(encoding="utf-8"))
    identity = sha256(json.dumps(corpus.fingerprints, sort_keys=True).encode()).hexdigest()
    if any(supplied.get(key) != value for key, value in corpus.fingerprints.items()) \
            or supplied.get("input_identity") != identity or supplied.get("saved_row_index_sha256") != fingerprints["row_index.csv"]:
        raise ValueError("Prepared corpora, token artifacts or the saved index do not match Step 2 fingerprints.")
    rows = pd.read_csv(step2 / "row_index.csv")
    checked_row_alignment(rows, corpus.index)
    manifest = pd.read_csv(step2 / "representation_manifest.csv", keep_default_na=False).set_index("representation_id")
    summary = pd.read_csv(step2 / "representation_summary.csv").set_index("representation_id")
    if not manifest.index.is_unique or tuple(sorted(manifest.index)) != REP_IDS or not summary.index.is_unique \
            or set(summary.index) != set(REP_IDS) or set(manifest["input_identity"]) != {identity}:
        raise ValueError("The complete R01–R21 Step 2 manifest and summary must share one validated input identity.")
    if set(manifest["row_index_file"]) != {"row_index.csv"} or set(manifest["row_index_sha256"]) != {fingerprints["row_index.csv"]}:
        raise ValueError("The representation manifest does not reference the validated Step 2 index.")

    receipts = {}
    for family in manifest["family"].unique():
        relative = f"{family}/build_receipt.json"
        path = artifact_path(step2, relative)
        receipt = json.loads(path.read_text(encoding="utf-8"))
        if receipt["status"] != "complete" or receipt["input_identity"] != identity \
                or receipt["row_index_sha256"] != fingerprints["row_index.csv"]:
            raise ValueError(f"Stale or incomplete Step 2 receipt for {family}.")
        receipts[family] = receipt["artifacts"]
        fingerprints[relative] = sha256_file(path)
    vocabularies, paths = {}, {}
    for rid, record in manifest.iterrows():
        receipt = receipts[record.family]
        for field in ("matrix_file", "l2_companion_file", "vocabulary_file"):
            if not (relative := record[field]):
                continue
            resolved = artifact_path(step2, relative)
            digest = sha256_file(resolved)
            if digest != receipt.get(relative) or (field == "matrix_file" and digest != record.matrix_sha256):
                raise ValueError(f"Checksum mismatch for {rid} {field}.")
            fingerprints[relative] = digest
        paths[rid] = artifact_path(step2, record.l2_companion_file or record.matrix_file)
        if record.vocabulary_file:
            vocabulary = pd.read_csv(step2 / record.vocabulary_file, keep_default_na=False)
            if not vocabulary["feature_name"].is_unique or not np.array_equal(vocabulary["matrix_column"], np.arange(record.dimensions)):
                raise ValueError(f"{rid} vocabulary does not match the manifest column order.")
            vocabularies[rid] = vocabulary["feature_name"].tolist()
    for relative in ("LSA/low_projection_norm_rows.csv", "LSA/lsa_diagnostics.csv", "SentenceBERT/truncation_vs_chunking.csv"):
        if fingerprints[relative] != receipts[relative.split("/")[0]].get(relative):
            raise ValueError(f"Checksum mismatch for the diagnostic {relative}.")
    return Inputs(corpus, manifest.loc[list(REP_IDS)], summary.loc[list(REP_IDS)],
                  pd.read_csv(step2 / "LSA/low_projection_norm_rows.csv"), pd.read_csv(step2 / "zero_vectors.csv"),
                  pd.read_csv(step2 / "SentenceBERT/truncation_vs_chunking.csv"), paths, vocabularies,
                  dict(step2_input_identity=identity, step2_files=fingerprints, corpus_files=corpus.fingerprints,
                       versions={package: version(package) for package in ("numpy", "scipy", "pandas", "scikit-learn")}))


def read_matrix(path: Path):
    return sparse.load_npz(path).tocsr() if path.suffix == ".npz" else np.load(path, allow_pickle=False)


def validate_matrices(inputs: Inputs, out: Path) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    rows = inputs.corpus.index
    inventory, zeros = [], {}
    for rid, record in inputs.manifest.iterrows():
        matrix = read_matrix(inputs.matrix_paths[rid])
        if matrix.shape != (len(rows), int(record.dimensions)) or inputs.summary.at[rid, "quotes"] != len(rows) \
                or inputs.summary.at[rid, "dimensions"] != matrix.shape[1]:
            raise ValueError(f"{rid} shape differs from the aligned Step 2 inventory.")
        data = matrix.data if sparse.issparse(matrix) else matrix
        if not np.isfinite(data).all():
            raise ValueError(f"{rid} contains invalid values.")
        norms = row_norms(matrix.astype(np.float64))
        zero = norms == 0
        selected = inputs.zero.loc[inputs.zero["representation_id"].eq(rid), INDEX_COLUMNS]
        if not rows.loc[zero, INDEX_COLUMNS].reset_index(drop=True).equals(selected.reset_index(drop=True)) \
                or int(zero.sum()) != int(inputs.summary.at[rid, "zero_vectors"]):
            raise ValueError(f"{rid} zero vectors differ from the validated Step 2 audit.")
        max_error = np.max(abs(norms[~zero] - 1))
        if max_error > NORM_TOLERANCE:
            raise ValueError(f"{rid} nonzero rows are not L2-normalized to the required tolerance.")
        zeros[rid] = zero
        inventory.append(dict(representation_id=rid, dimensions=matrix.shape[1], original_quotes=len(rows),
                              valid_nonzero_quotes=int((~zero).sum()), zero_vectors=int(zero.sum()),
                              max_unit_norm_error=max_error, matrix_source=record.l2_companion_file or record.matrix_file))

    def verify_diagnostic_index(table: pd.DataFrame):
        positions = table["representation_row"].to_numpy(dtype=int)
        if not rows.iloc[positions][INDEX_COLUMNS].reset_index(drop=True).equals(table[INDEX_COLUMNS].reset_index(drop=True)):
            raise ValueError("A Step 2 diagnostic row has mismatched quotation IDs.")

    verify_diagnostic_index(inputs.chunking)
    verify_diagnostic_index(inputs.low)
    low_ids = inputs.low["canonical_quote_id"]
    low = rows["canonical_quote_id"].isin(low_ids).to_numpy()
    main, inclusive = common_nonzero_rows(zeros, low)
    for record in inventory:
        record["main_common_quotes"] = len(main)
        record["common_quotes_with_low_energy"] = len(inclusive)
    csv(out / "Validation" / "representation_validation.csv", inventory)
    for rid, zero in zeros.items():
        if (recorded := inputs.low.loc[inputs.low["representation_id"].eq(rid), "representation_row"].to_numpy(dtype=int)).size:
            if zero[recorded].any():
                raise ValueError(f"{rid} low-energy diagnostic includes a zero vector.")
    lsa = pd.read_csv(inputs.matrix_paths["R13"].parent / "lsa_diagnostics.csv").set_index("representation_id")
    energy = inputs.low.copy()
    energy["source_representation_id"] = energy["representation_id"].map(lsa["input_representation"])
    energy["source_l2_norm"] = np.nan
    for source, group in energy.groupby("source_representation_id"):
        energy.loc[group.index, "source_l2_norm"] = row_norms(read_matrix(inputs.matrix_paths[source])[group["representation_row"]].astype(np.float64))
    energy["retained_projection_energy_fraction"] = (energy["unnormalized_l2_norm"] / energy["source_l2_norm"]) ** 2
    energy["quote_text"] = inputs.corpus.quotes["quote_text"].iloc[energy["representation_row"]].to_numpy()
    csv(out / "Validation" / "low_energy_lsa.csv", energy)
    excluded = []
    for i in np.flatnonzero(~np.isin(np.arange(len(rows)), main)):
        zero_ids = [rid for rid, mask in zeros.items() if mask[i]]
        low_reps = inputs.low.loc[inputs.low["representation_row"].eq(i), "representation_id"].tolist()
        excluded.append({**rows.iloc[i].to_dict(), "reason": "Zero vector" if zero_ids else "Low-energy LSA projection",
                         "zero_representations": " ".join(zero_ids), "low_energy_representations": " ".join(low_reps)})
    csv(out / "excluded_quotes.csv", excluded)
    csv(out / "valid_corpus.csv", rows.iloc[main])
    return main, inclusive, energy


def rank_neighbors(scores: np.ndarray, canonical_ids: np.ndarray, query: int, pool: np.ndarray | None = None,
                   ks: tuple[int, ...] = K_VALUES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return exact top-k scores and boundary-tie counts with canonical ID tie-breaking."""
    work = scores.copy()
    if pool is not None:
        work.fill(-np.inf)
        work[pool] = scores[pool]
    work[query] = -np.inf
    max_k = max(ks)
    cutoff = np.partition(work, -max_k)[-max_k]
    if not np.isfinite(cutoff):
        raise ValueError(f"Query {canonical_ids[query]} has fewer than {max_k} eligible neighbors.")
    above = np.flatnonzero(work > cutoff)
    tied = np.flatnonzero(work == cutoff)
    tied = tied[np.argsort(canonical_ids[tied], kind="stable")[:max_k - len(above)]]
    indexes = np.r_[above, tied]
    order = np.lexsort((canonical_ids[indexes], -work[indexes]))
    indexes = indexes[order]
    values = work[indexes]
    to_break = np.array([np.count_nonzero(work == values[k - 1]) - np.count_nonzero(values[:k] == values[k - 1])
                         for k in ks], dtype=int)
    return indexes, values, to_break


@dataclass
class Ranks:
    indexes: np.ndarray
    scores: np.ndarray
    boundary_omissions: np.ndarray


def rank_matrix(scores: np.ndarray, canonical_ids: np.ndarray, queries: np.ndarray | None = None,
                pools: list[np.ndarray] | None = None, ks: tuple[int, ...] = K_VALUES) -> Ranks:
    queries = np.arange(len(canonical_ids)) if queries is None else queries
    results = [rank_neighbors(scores[i], canonical_ids, int(i), pools[j] if pools is not None else None, ks)
               for j, i in enumerate(queries)]
    return Ranks(*(np.stack(column) for column in zip(*results)))


def align_main_metadata(inputs: Inputs, main: np.ndarray):
    quote_metadata = inputs.corpus.quotes.iloc[main].reset_index(drop=True).copy()
    attribution = inputs.corpus.authors
    known = attribution.loc[~attribution["canonical_quote_id"].duplicated(keep=False)].set_index("canonical_quote_id")
    quote_metadata["screened_author_key"] = quote_metadata["canonical_quote_id"].map(known["author_key"])
    quote_metadata["screened_author"] = quote_metadata["canonical_quote_id"].map(known["author"])
    quote_metadata["word_tokens"] = [len(inputs.corpus.tokens["p0"][i]) for i in main]
    vocabulary = [set(inputs.corpus.tokens["p4"][i]) for i in main]
    names = [words.intersection(SELECTED_NAMES) for words in vocabulary]
    effects = np.array([inputs.corpus.tokens["p5"][i] != inputs.corpus.tokens["p7"][i] for i in main])
    negated = np.array([bool(words & PROTECTED_NEGATIONS) or any(t.endswith("n't") for t in words) for words in vocabulary])
    has_not = np.array(["not" in words for words in vocabulary])
    return metadata_for_quotes(quote_metadata, names), dict(dialogue_affected=effects, negated=negated, has_not=has_not)


def cosine_block(matrix) -> np.ndarray:
    scores = safe_sparse_dot(matrix, matrix.T, dense_output=True)
    np.clip(scores, -1, 1, out=scores)
    scores[np.abs(scores) <= ZERO_TOLERANCE] = 0
    return scores


def overlap_at_k(left: np.ndarray, right: np.ndarray, k: int) -> np.ndarray:
    return (left[:, :k, None] == right[:, None, :k]).sum(axis=(1, 2)) / k


def cosine_summary(rid: str, values: np.ndarray, scope: str) -> dict:
    stats = describe(values)
    tail = values[values >= stats["p95"]]
    return dict(representation_id=rid, corpus_scope=scope, **stats, zero_similarity_fraction=np.mean(values == 0),
                negative_similarity_fraction=np.mean(values < 0), similarity_at_least_point_five=np.mean(values >= .5),
                mean_at_or_above_p95=tail.mean(dtype=np.float64), pairs_at_or_above_p95=len(tail))


def quote_fields(meta, i: int, prefix: str = "") -> dict:
    row = meta.quotes.iloc[i]
    return {f"{prefix}canonical_quote_id": int(row["canonical_quote_id"]), f"{prefix}text": row["quote_text"],
            f"{prefix}attributed_author": row["author"], f"{prefix}screened_author": row["screened_author"],
            f"{prefix}tags": " | ".join(sorted(meta.tags[i])), f"{prefix}word_tokens": int(row["word_tokens"])}


def record_neighborhood(rid: str, ranks: Ranks, meta, stream, write_header: bool) -> tuple[list, list, list, pd.DataFrame]:
    n = len(meta.quotes)
    canonical = meta.quotes["canonical_quote_id"].to_numpy()
    kmax = max(K_VALUES)
    edge_data = dict(representation_id=rid, query_canonical_id=np.repeat(canonical, kmax),
                     neighbor_canonical_id=canonical[ranks.indexes.ravel()], rank=np.tile(np.arange(1, kmax + 1), n),
                     cosine_similarity=ranks.scores.ravel(), forced_zero_match=ranks.scores.ravel() == 0,
                     positive_similarity=ranks.scores.ravel() > 0)
    for column, k in enumerate(K_VALUES):
        edge_data[f"query_boundary_tied_at_{k}"] = np.repeat(ranks.boundary_omissions[:, column] > 0, kmax)
    pd.DataFrame(edge_data).to_csv(stream, index=False, header=write_header, float_format="%.9g")
    summaries, hubs, degree_rows, by_query = [], [], [], []
    query = np.arange(n)
    gap = ranks.scores[:, 0] - ranks.scores[:, 9]
    for column, k in enumerate(K_VALUES):
        selected = ranks.indexes[:, :k]
        scores = ranks.scores[:, :k]
        occurrences = np.bincount(selected.ravel(), minlength=n)
        graph = sparse.csr_matrix((np.ones(n * k, dtype=bool), (np.repeat(query, k), selected.ravel())), shape=(n, n))
        reciprocal = graph.multiply(graph.T).getnnz(axis=1)
        positive = (scores > 0).sum(axis=1)
        tied = ranks.boundary_omissions[:, column]
        summaries.append(dict(representation_id=rid, k=k, queries=n, mean_top1_similarity=ranks.scores[:, 0].mean(),
                              mean_topk_similarity=scores.mean(), mean_similarity_at_rank_k=scores[:, -1].mean(),
                              mean_top1_to_rank10_gap=gap.mean(), mean_positive_neighbors=positive.mean(),
                              queries_without_k_positive=int((positive < k).sum()), forced_zero_matches=int((scores == 0).sum()),
                              negative_matches=int((scores < 0).sum()), boundary_tied_queries=int((tied > 0).sum()),
                              reciprocal_edge_fraction=reciprocal.sum() / (n * k), maximum_hub_occurrences=int(occurrences.max()),
                              hub_occurrence_p95=np.quantile(occurrences, .95), zero_indegree_quotes=int((occurrences == 0).sum()),
                              hub_occurrence_skew=(pd.Series(occurrences).skew() if np.std(occurrences) else 0),
                              top_one_percent_hub_edge_share=np.sort(occurrences)[-int(np.ceil(n * .01)):].sum() / (n * k)))
        ordered = np.lexsort((canonical, -occurrences))[:10]
        hubs.extend(dict(representation_id=rid, k=k, hub_rank=place, occurrences=int(occurrences[index]), **quote_fields(meta, index))
                    for place, index in enumerate(ordered, 1))
        degree_rows.extend(dict(representation_id=rid, k=k, occurrences=value, quotes=count)
                           for value, count in sorted(Counter(occurrences).items()))
        by_query.append(pd.DataFrame(dict(representation_id=rid, k=k, query_canonical_id=canonical,
                                          top1_similarity=ranks.scores[:, 0], mean_topk_similarity=scores.mean(axis=1),
                                          similarity_at_rank_k=scores[:, -1], top1_to_rank10_gap=gap,
                                          positive_neighbors=positive, forced_zero_matches=(scores == 0).sum(axis=1),
                                          boundary_tied_candidates_omitted=tied, reciprocal_neighbors=reciprocal,
                                          incoming_neighbors=occurrences)))
    return summaries, hubs, degree_rows, pd.concat(by_query, ignore_index=True)


def qualitative_queries(meta, traits: dict) -> list[tuple[str, int]]:
    filters = [("Short", meta.quotes["word_tokens"].le(8).to_numpy()),
               ("Philosophical", np.array(["philosophy" in tags for tags in meta.tags])),
               ("Dialogue", traits["dialogue_affected"]), ("Fictional name", np.array([bool(names) for names in meta.name_sets])),
               ("Negation", traits["has_not"])]
    rng = np.random.default_rng(SEED)
    selected = []
    seen = set()
    for group, mask in filters:
        pool = np.array([i for i in np.flatnonzero(mask) if i not in seen])
        choices = sorted(rng.choice(pool, min(4, len(pool)), replace=False))
        selected.extend((group, int(i)) for i in choices)
        seen.update(choices)
    return selected


def qualitative_export(meta, traits: dict, all_ranks: dict[str, Ranks], out: Path) -> list[tuple[str, int]]:
    selected = qualitative_queries(meta, traits)
    details, markdown = [], ["# Qualitative neighborhood comparisons", "",
        "Quotes were selected from five prespecified metadata or lexical categories with seed 42, four per category "
        "where available. Prior selections were excluded. The table shows the top match for each displayed "
        "representation. `qualitative_neighbors.csv` includes the first five ranks for all 21 representations.", ""]
    for group, i in selected:
        query = quote_fields(meta, i, "query_")
        quote_id = query["query_canonical_quote_id"]
        markdown.extend([f"## {group} · Quote {quote_id}", "", f"{query['query_text']}  ",
                         f"*Attributed author: {query['query_attributed_author']}*", "",
                         "| Representation | Neighbor | Cosine | Attributed author | Excerpt |", "| --- | ---: | ---: | --- | --- |"])
        for rid, ranks in all_ranks.items():
            for position, j in enumerate(ranks.indexes[i, :5], 1):
                score = ranks.scores[i, position - 1]
                neighbor = quote_fields(meta, j, "neighbor_")
                details.append(dict(selection_group=group, representation_id=rid, rank=position,
                                    cosine_similarity=score, forced_zero_match=score == 0,
                                    shared_tags=" | ".join(sorted(meta.tags[i] & meta.tags[j])), **query, **neighbor))
                if rid in QUALITATIVE_REPS and position == 1:
                    text = " ".join(neighbor["neighbor_text"].replace("|", "\\|").split())
                    excerpt = text[:210] + ("…" if len(text) > 210 else "")
                    markdown.append(f"| {rid} | {neighbor['neighbor_canonical_quote_id']} | {score:.3f} | "
                                    f"{neighbor['neighbor_attributed_author']} | {excerpt} |")
        markdown.append("")
    csv(out / "Neighborhoods" / "qualitative_queries.csv", [dict(selection_group=group, **quote_fields(meta, i)) for group, i in selected])
    csv(out / "Neighborhoods" / "qualitative_neighbors.csv", details)
    (out / "qualitative_neighbors.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    return selected


def agreement_tables(all_ranks: dict[str, Ranks], sample: np.ndarray, ids: np.ndarray, out: Path) -> pd.DataFrame:
    scaled_ranks = rankdata(sample, axis=1, method="average")
    spearman = np.corrcoef(scaled_ranks)
    pd.DataFrame(spearman, index=list(all_ranks), columns=list(all_ranks)).rename_axis("representation_id").to_csv(
        out / "RepresentationAgreement" / "spearman_matrix.csv", float_format="%.9g"
    )
    summaries, controlled_details = [], []
    for (ia, a), (ib, b) in combinations(enumerate(all_ranks), 2):
        left, right = all_ranks[a], all_ranks[b]
        matches = left.indexes[:, :, None] == right.indexes[:, None, :]
        for column, k in enumerate(K_VALUES):
            intersections = matches[:, :k, :k]
            overlap = intersections.sum(axis=(1, 2)) / k
            strictly_positive = (left.scores[:, :k, None] > 0) & (right.scores[:, None, :k] > 0)
            shared_positive = (intersections & strictly_positive).sum(axis=(1, 2))
            positive_union = (left.scores[:, :k] > 0).sum(1) + (right.scores[:, :k] > 0).sum(1) - shared_positive
            pos_jaccard = np.divide(shared_positive, positive_union, out=np.full(len(ids), np.nan), where=positive_union > 0)
            untied = (left.boundary_omissions[:, column] == 0) & (right.boundary_omissions[:, column] == 0)
            stats = describe(overlap)
            summaries.append(dict(representation_a=a, representation_b=b, k=k, controlled_comparison=CONTROLLED.get((a, b), ""),
                                  sampled_pair_spearman=spearman[ia, ib], sampled_pairs=sample.shape[1],
                                  **{f"overlap_{key}": val for key, val in stats.items()},
                                  positive_overlap_at_k_mean=(shared_positive / k).mean(),
                                  positive_neighbor_jaccard_mean=np.nanmean(pos_jaccard),
                                  positive_union_queries=int((positive_union > 0).sum()), untied_queries=int(untied.sum()),
                                  untied_overlap_mean=overlap[untied].mean() if untied.any() else np.nan))
            if (a, b) in CONTROLLED:
                controlled_details.append(pd.DataFrame(dict(representation_a=a, representation_b=b, k=k, query_canonical_id=ids,
                                                             overlap=overlap, positive_neighbor_jaccard=pos_jaccard,
                                                             positive_overlap_at_k=shared_positive / k, untied_boundaries=untied)))
    frame = pd.DataFrame(summaries)
    csv(out / "representation_agreement.csv", frame)
    csv(out / "RepresentationAgreement" / "controlled_comparisons.csv", frame.loc[frame["controlled_comparison"].ne("")])
    csv(out / "RepresentationAgreement" / "controlled_per_query.csv.gz", pd.concat(controlled_details, ignore_index=True))
    return frame


def analyze(inputs: Inputs, main: np.ndarray, inclusive: np.ndarray, out: Path):
    from quote_similarity_linguistic import negation_rows, not_feature_contribution, paired_neighborhood_changes, name_rows, chunk_rows

    meta, traits = align_main_metadata(inputs, main)
    ids = meta.quotes["canonical_quote_id"].to_numpy()
    inclusive_ids = inputs.corpus.index["canonical_quote_id"].iloc[inclusive].to_numpy()
    main_in_inclusive = np.searchsorted(inclusive, main)
    full_to_main = np.full(len(inclusive), -1, dtype=int)
    full_to_main[main_in_inclusive] = np.arange(len(main))
    if not len(meta.cross_queries):
        raise ValueError("The prepared corpus has too few screened and tagged cross-author candidates.")
    upper = np.triu_indices(len(main), 1)
    all_upper = np.triu_indices(len(inclusive), 1)
    picks = np.sort(np.random.default_rng(SEED).choice(len(upper[0]), size=min(PAIR_SAMPLE_SIZE, len(upper[0])), replace=False))
    csv(out / "RepresentationAgreement" / "pair_sample.csv.gz", {"canonical_id_a": ids[upper[0][picks]],
                                                                 "canonical_id_b": ids[upper[1][picks]]})
    sample = np.empty((len(REP_IDS), len(picks)), dtype=np.float32)
    pair_metadata = PairMetadata(meta, *upper)
    random = baseline_draws(meta, SEED, BASELINE_DRAWS)
    csv(out / "MetadataAnalysis" / "random_baseline_draws.csv", random)
    metrics, per_rep, cross_ranks, pair_rows, strata_rows, tag_specific = [], {}, {}, [], [], []
    similarities, histograms, nn_summaries, all_hubs, all_degrees, low_changes, low_query_changes = [], [], [], [], [], [], []
    negations, negation_strata, contributions, not_examples = [], [], [], []
    bins = np.linspace(-1, 1, 201)
    with gzip.open(out / "nearest_neighbors.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=4) as edge_stream, \
            gzip.open(out / "Neighborhoods" / "query_metrics.csv.gz", "wt", encoding="utf-8", newline="", compresslevel=4) as query_stream:
        for position, rid in enumerate(REP_IDS):
            print(f"Analyzing {rid} ({position + 1}/{len(REP_IDS)}).", flush=True)
            matrix = read_matrix(inputs.matrix_paths[rid])[inclusive]
            full = cosine_block(matrix)
            scores = full[np.ix_(main_in_inclusive, main_in_inclusive)]
            values = scores[upper]
            main_summary = cosine_summary(rid, values, "Main common corpus")
            sensitivity = cosine_summary(rid, full[all_upper], "Including low-energy LSA rows")
            similarities.extend((main_summary, sensitivity))
            frequency, _ = np.histogram(values, bins=bins)
            histograms.extend(dict(representation_id=rid, bin_left=left, bin_right=right, pairs=int(count))
                              for left, right, count in zip(bins[:-1], bins[1:], frequency))
            sample[position] = values[picks]
            groups, lengths = pair_metadata.evaluate(rid, values)
            pair_rows.extend(groups)
            strata_rows.extend(lengths)

            ranks = rank_matrix(scores, ids)
            cross = rank_matrix(scores, ids, meta.cross_queries, meta.cross_candidates)
            per_rep[rid], cross_ranks[rid] = ranks, cross
            common_with_low = rank_matrix(full, inclusive_ids, queries=main_in_inclusive, ks=(10,))
            mapped = full_to_main[common_with_low.indexes]
            overlap = overlap_at_k(ranks.indexes, mapped, 10)
            for i in np.flatnonzero(overlap < 1):
                previous = set(ids[ranks.indexes[i, :10]])
                admitted = set(inclusive_ids[common_with_low.indexes[i]])
                low_query_changes.append(dict(representation_id=rid, query_canonical_id=ids[i], overlap_at_10=overlap[i],
                                              entered_canonical_ids=" ".join(map(str, sorted(admitted - previous))),
                                              left_canonical_ids=" ".join(map(str, sorted(previous - admitted)))))
            main_meta = macro_metrics(neighborhood_metrics(meta, np.arange(len(ids)), ranks.indexes[:, :10]))
            # Low-energy rows remain valid candidates for this sensitivity calculation.
            tag_table = inputs.corpus.quotes["tags_normalized"].iloc[inclusive].tolist()
            tag_sets = [set(values) if isinstance(values, (tuple, list, np.ndarray)) else set() for values in tag_table]
            with_low_metrics = []
            for i, blocked_ranks in zip(main_in_inclusive, common_with_low.indexes):
                observed = [bool(tag_sets[i] & tag_sets[j]) for j in blocked_ranks if tag_sets[i] and tag_sets[j]]
                if observed:
                    with_low_metrics.append(np.mean(observed))
            low_changes.append(dict(representation_id=rid, exact_pair_mean_change=sensitivity["mean"] - main_summary["mean"],
                                    zero_fraction_change=sensitivity["zero_similarity_fraction"] - main_summary["zero_similarity_fraction"],
                                    common_query_overlap_at_10=overlap.mean(), queries_with_changed_top10=int((overlap < 1).sum()),
                                    queries_with_admitted_low_energy_neighbors=int((mapped < 0).any(axis=1).sum()),
                                    shared_tag_precision_main=main_meta["shared_tag_precision"],
                                    shared_tag_precision_with_low=float(np.mean(with_low_metrics))))
            summ, hubs, degrees, details = record_neighborhood(rid, ranks, meta, edge_stream, position == 0)
            details.to_csv(query_stream, index=False, header=position == 0, float_format="%.8g")
            nn_summaries.extend(summ)
            all_hubs.extend(hubs)
            all_degrees.extend(degrees)
            for mode, queries, ranking in [("All candidates", np.arange(len(ids)), ranks), ("Cross-author", meta.cross_queries, cross)]:
                for k in K_VALUES:
                    metrics.append(dict(representation_id=rid, mode=mode, k=k, queries=len(queries),
                                        **macro_metrics(neighborhood_metrics(meta, queries, ranking.indexes[:, :k]))))
            tag_specific.extend(per_tag_retrieval(meta, rid, ranks.indexes, cross.indexes))
            agg, strat = negation_rows(rid, meta, traits, ranks)
            negations.extend(agg)
            negation_strata.extend(strat)
            if rid in inputs.vocabularies and "not" in inputs.vocabularies[rid]:
                result, examples = not_feature_contribution(rid, matrix[main_in_inclusive], inputs.vocabularies[rid], scores, meta)
                contributions.append(result)
                not_examples.extend(examples)

    csv(out / "similarity_summary.csv", similarities)
    csv(out / "PairwiseSimilarity" / "similarity_histograms.csv", histograms)
    csv(out / "neighborhood_summary.csv", nn_summaries)
    csv(out / "Neighborhoods" / "neighbor_hubs.csv", all_hubs)
    csv(out / "Neighborhoods" / "hubness_distribution.csv", all_degrees)
    csv(out / "Validation" / "low_energy_sensitivity.csv", low_changes)
    csv(out / "Validation" / "low_energy_query_changes.csv", pd.DataFrame(low_query_changes, columns=["representation_id",
                "query_canonical_id", "overlap_at_10", "entered_canonical_ids", "left_canonical_ids"]))
    np.savez_compressed(out / "Neighborhoods" / "cross_author_neighbors.npz", representation_ids=REP_IDS,
                        query_canonical_ids=ids[meta.cross_queries],
                        neighbor_canonical_ids=np.stack([ids[cross_ranks[rid].indexes] for rid in REP_IDS]),
                        scores=np.stack([cross_ranks[rid].scores for rid in REP_IDS]),
                        boundary_omissions=np.stack([cross_ranks[rid].boundary_omissions for rid in REP_IDS]))
    csv(out / "Neighborhoods" / "cross_author_candidate_counts.csv", dict(
        canonical_quote_id=ids[meta.cross_queries], eligible_candidates=[len(pool) for pool in meta.cross_candidates]))
    np.savez_compressed(out / "RepresentationAgreement" / "sampled_pair_cosines.npz", representation_ids=REP_IDS, scores=sample)
    agreement_tables(per_rep, sample, ids, out)
    qualitative_export(meta, traits, per_rep, out)
    csv(out / "metadata_similarity_summary.csv", pair_rows)
    csv(out / "MetadataAnalysis" / "author_theme_length_strata.csv", strata_rows)
    observed = pd.DataFrame(metrics)
    csv(out / "MetadataAnalysis" / "observed_neighborhood_coherence.csv", observed)
    csv(out / "MetadataAnalysis" / "per_tag_precision.csv", tag_specific)
    csv(out / "random_baseline_summary.csv", baseline_comparison(observed, random))
    csv(out / "MetadataAnalysis" / "metadata_coverage.csv", [dict(
        common_quotes=len(meta.quotes), quotes_with_tags=int(meta.tagged.sum()), screened_author_quotes=int((meta.authors >= 0).sum()),
        screened_quotes_with_tags=int(((meta.authors >= 0) & meta.tagged).sum()), cross_author_queries=len(meta.cross_queries),
        all_pairs=len(upper[0]), both_tagged_pairs=int(pair_metadata.tag_known.sum()),
        both_screened_author_pairs=int(pair_metadata.author_known.sum()),
        screened_and_tagged_pairs=int((pair_metadata.tag_known & pair_metadata.author_known).sum()))])

    csv(out / "LinguisticSensitivity" / "negation_length_theme_strata.csv", negation_strata)
    csv(out / "LinguisticSensitivity" / "not_feature_contribution.csv", contributions)
    csv(out / "LinguisticSensitivity" / "not_feature_examples.csv", not_examples)
    dialogue, dialogue_detail = paired_neighborhood_changes(meta, traits, per_rep, cross_ranks)
    csv(out / "LinguisticSensitivity" / "dialogue_query_changes.csv", dialogue_detail)
    names, name_examples, associations = name_rows(meta, per_rep, cross_ranks, QUALITATIVE_REPS)
    csv(out / "LinguisticSensitivity" / "fictional_name_neighborhood_examples.csv", name_examples)
    csv(out / "LinguisticSensitivity" / "fictional_name_author_association.csv", associations)
    chunk, chunk_queries, transitions = chunk_rows(meta, per_rep, set(inputs.chunking["canonical_quote_id"]),
                                                  [read_matrix(inputs.matrix_paths[rid])[main] for rid in ("R20", "R21")])
    csv(out / "LinguisticSensitivity" / "chunking_query_changes.csv", chunk_queries)
    csv(out / "LinguisticSensitivity" / "chunking_neighbor_transitions.csv", transitions)
    csv(out / "linguistic_sensitivity_summary.csv", [*negations, *dialogue, *names, *chunk])


def write_methodology(out: Path, inputs: Inputs, main: np.ndarray, inclusive: np.ndarray) -> None:
    (out / "methodology.md").write_text(
        "# English Quotes · Step 3 similarity and neighborhoods\n\n"
        "## Inputs and comparison corpora\n\n"
        f"The checksummed Step 2 manifest supplies 21 matrices and {len(inputs.corpus.index):,} canonical quotation IDs. "
        f"The main intersection has {len(main):,} quotes. The sensitivity corpus has {len(inclusive):,} quotes. "
        "The main analysis excludes any quote with a zero vector in any representation and any quote flagged for very low "
        "unnormalized LSA projection energy. The sensitivity run readmits the low-energy rows and recomputes all pairwise summaries. "
        "Local sensitivity keeps the main queries and allows the low-energy rows as candidates. The energy fraction divides the "
        "squared projected norm by the squared source TF-IDF norm. R01 and R02 use their saved L2 companions. "
        "Author and tag evidence comes from the prepared metadata. Screened author identities supply the author comparisons.\n\n"
        "## Similarity, ranking and agreement\n\n"
        "A dot product of unit vectors gives cosine similarity. Stored L2 norms are validated to an absolute tolerance of 2e-6. "
        "Scores are clipped to [-1, 1] and absolute values at or below 1e-7 are set to zero. One representation's scores are "
        "evaluated at a time. Pairwise statistics use each unordered non-self pair once. The p95 tail mean includes ties at the "
        "95th percentile. The saved similarity values consist of ranked edges, histogram bins, and sampled pairs.\n\n"
        "Exact retrieval ranks all permitted candidates by the computed score and breaks equal-score ties by canonical ID. "
        "Boundary ties count eligible equal-score candidates omitted beyond the cutoff. Positive similarity uses the zero "
        "tolerance above. Zero-filled slots can depend on the deterministic tie-break. Reciprocal rate is the share of directed "
        "top-k edges that are also present in reverse. Hubness is incoming top-k edge count. "
        "R21 is the main contextual curve. R20 is retained in the comparative tables and chunking experiment.\n\n"
        "Agreement uses intersection size divided by k. Positive-only overlap uses the same denominator with positive neighbors "
        "on both sides, and positive-neighbor Jaccard uses their observed union. Untied overlap is restricted to queries with "
        "neither boundary tied. Controlled comparisons include per-query values. Spearman uses the same uniformly sampled set of "
        f"up to {PAIR_SAMPLE_SIZE:,} unordered pairs without replacement, with average ranks for ties. IDs and sampled score arrays "
        "are exported. Pair correlations are descriptive because pairs share quotations.\n\n"
        "## Metadata and random reference\n\n"
        "An empty tag set yields missing Jaccard. Shared-tag precision and Jaccard exclude tagless queries and tagless candidates "
        "from their metric denominators. A query needs at least one evaluable retrieved neighbor. Same-author rate requires "
        "screened identities on both ends. The tables report eligible queries and edge coverage alongside macro per-query means. "
        "Ordinary candidates include every other common quote. Cross-author queries and candidates require tags and screened "
        "identities. The cross-author pool excludes everyone with the query's author key. The compressed cross-author archive "
        "stores canonical query and neighbor IDs and cosine scores in representation, query, rank order. The 12 most common individual tags "
        "also have separate precision estimates. These incomplete weak labels describe thematic overlap.\n\n"
        "The four pair groups require tags and screened author information at both ends. Natural summaries weight each pair "
        "equally. The sensitivity uses common pair-length strata formed from 1–10, 11–25, 26–50 and 51+ P0 tokens. Within a "
        "stratum it first averages each author pair, then gives those author pairs equal weight. Each supported length stratum "
        f"receives equal weight. The {BASELINE_DRAWS} random draws use seed {SEED}, the same eligible queries, and uniform sampling "
        "without replacement within each candidate pool. Draws supply nested k lists and use the same metadata denominators. "
        "Intervals describe random draw variability. Pair-weighted and balanced comparisons remain descriptive.\n\n"
        "## Targeted comparisons\n\n"
        "Negation categories come from complete P4 tokens and the Step 1 protected forms. The stratified table compares "
        "neighbors within query length, neighbor length and observed-tag-overlap strata. For sparse pairs that share `not`, "
        "its contribution is the product of the two L2-normalized coordinates. The upper-tail audit uses the larger of 0.15 "
        "and the shared-not p95. A contribution of at least half the total is classified as dominant. Examples list other "
        "shared features and their combined contribution. The measure captures lexical similarity.\n\n"
        "Dialogue cohorts are defined by a change from the P5 to P7 token sequence. The paired comparison reports changes "
        "in rank, screened-author rate and thematic coherence, including the cross-author pool. Character-name matches use "
        "the eight complete normalized forms from Step 1. The screened author inventory quantifies their possible "
        "confounding with author identity. For MiniLM, audited changed query vectors define the direct cohort. Rankings of "
        "unchanged query vectors quantify indirect effects from changed candidates. Transition ranks are reported within "
        "the top 20 and the transition table gives cosine scores on both sides.\n\n"
        "## Reproduction\n\n"
        "Run `python quote_similarity.py`. `--reuse` validates the Step 2 hashes, input identity, analysis code and settings, "
        "and output checksums before reusing completed results. The exact nearest-neighbor table is gzip-compressed. "
        "Histogram counts, sampled scores, agreement statistics and coverage tables support figures without repeating the "
        "similarity calculations.\n",
        encoding="utf-8",
    )


def write_findings(out: Path) -> None:
    sim = pd.read_csv(out / "similarity_summary.csv").query("corpus_scope == 'Main common corpus'").set_index("representation_id")
    nn = pd.read_csv(out / "neighborhood_summary.csv").query("k == 10").set_index("representation_id")
    pairs = pd.read_csv(out / "metadata_similarity_summary.csv")
    random = pd.read_csv(out / "random_baseline_summary.csv").query("k == 10 and metric == 'shared_tag_precision'")
    controls = pd.read_csv(out / "RepresentationAgreement" / "controlled_comparisons.csv").query("k == 10")
    uncertainty = pd.read_csv(out / "Validation" / "low_energy_sensitivity.csv")
    linguistics = pd.read_csv(out / "linguistic_sensitivity_summary.csv").query("k == 10")
    contribution = pd.read_csv(out / "LinguisticSensitivity" / "not_feature_contribution.csv").set_index("representation_id")
    negation = linguistics.query("analysis == 'Negation'").set_index(["representation_id", "group"])
    names = linguistics.query("analysis == 'Fictional names' and mode == 'All candidates'").set_index("representation_id")
    dialogue = linguistics.query("analysis == 'Dialogue' and mode == 'All candidates'").set_index("group")
    chunks = linguistics.query("analysis == 'MiniLM chunking'").set_index("group")
    lines = ["# English Quotes · Step 3 findings", "", "## Global and local structure", "",
             "| Representation | Pairwise mean | Pairwise median | Zero pairs | Mean top-10 cosine | Reciprocal edge share |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for rid in QUALITATIVE_REPS:
        g, local = sim.loc[rid], nn.loc[rid]
        lines.append(f"| {rid} | {g['mean']:.4f} | {g['median']:.4f} | {g['zero_similarity_fraction']:.1%} | "
                     f"{local['mean_topk_similarity']:.4f} | {local['reciprocal_edge_fraction']:.1%} |")
    lines.extend(["", f"Across representations, adding the two flagged low-energy rows changed the exact mean by at most "
                  f"{uncertainty['exact_pair_mean_change'].abs().max():.6f}. The lowest mean top-10 overlap for the shared queries "
                  f"was {uncertainty['common_query_overlap_at_10'].min():.4f}. At most "
                  f"{uncertainty['queries_with_changed_top10'].max():,} queries changed their top-10 membership in one representation. "
                  "Per-query differences and the original projection norms remain available in the validation tables.", "",
                  "## Controlled comparisons", "",
                  "| Comparison | Representation pair | Overlap@10 | Positive-only Overlap@10 | Pairwise Spearman |",
                  "| --- | --- | ---: | ---: | ---: |"])
    for row in controls.itertuples():
        lines.append(f"| {row.controlled_comparison} | {row.representation_a} / {row.representation_b} | {row.overlap_mean:.3f} | "
                     f"{row.positive_overlap_at_k_mean:.3f} | {row.sampled_pair_spearman:.3f} |")
    lines.extend(["", "## Thematic retrieval and author effects", "",
                  "| Representation | Ordinary tag precision / random | Cross-author tag precision / random | G3 − G2 natural | G3 − G2 balanced |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for rid in QUALITATIVE_REPS:
        m = random.loc[random["representation_id"].eq(rid)].set_index("mode")
        a = m.loc["All candidates"]
        c = m.loc["Cross-author"]
        g = pairs.loc[pairs["representation_id"].eq(rid) & pairs["comparison"].eq("Author and theme")].set_index("pair_group")
        pair_natural = g.loc[PAIR_GROUPS[2], "mean"] - g.loc[PAIR_GROUPS[1], "mean"]
        pair_balanced = g.loc[PAIR_GROUPS[2], "length_and_author_balanced_mean"] - g.loc[PAIR_GROUPS[1], "length_and_author_balanced_mean"]
        lines.append(f"| {rid} | {a['observed']:.1%} / {a['random_mean']:.1%} | {c['observed']:.1%} / {c['random_mean']:.1%} | "
                     f"{pair_natural:+.4f} | {pair_balanced:+.4f} |")
    lines.extend(["", "G3 compares different screened authors with shared tags. G2 compares the same screened author with no shared tags. "
                  "The balanced column gives equal weight to author pairs and common length strata. Weak thematic labels and author "
                  "coverage limit interpretation. Exact eligible counts, repeated random variability and per-tag results are exported.", "",
                  "## Linguistic checks", ""])
    for rid in ("R04", "R21"):
        a, b = negation.loc[(rid, "Contains not")], negation.loc[(rid, "No protected negation")]
        lines.append(f"- {rid} mean top-10 cosine was {a['mean_cosine']:.3f} for the {int(a['queries']):,} queries containing `not` "
                     f"and {b['mean_cosine']:.3f} for the {int(b['queries']):,} queries without a protected negation. "
                     "The length-and-theme strata table retains the candidate-length and shared-tag breakdown.")
    not_row = contribution.loc["R04"]
    lines.append(f"- In R04, `not` supplied at least half of the total cosine for {int(not_row['dominant_not_pairs']):,} of "
                 f"{int(not_row['high_similarity_pairs']):,} upper-tail shared-`not` pairs (threshold {not_row['high_similarity_threshold']:.3f}). "
                 "The example table decomposes each cosine into `not` and other shared features.")
    a, b = dialogue.loc["Affected"], dialogue.loc["Unaffected"]
    lines.append(f"- The dialogue trial affected {int(a['queries']):,} main-corpus queries. R04/R05 Overlap@10 was "
                 f"{a['mean_overlap_at_k']:.3f} for affected quotes and {b['mean_overlap_at_k']:.3f} for the other quotes. "
                 f"Affected quotes changed by {100 * a['delta_shared_tag_precision']:+.1f} percentage points in macro shared-tag precision.")
    lines.append(f"- Among {int(names.loc['R04', 'queries']):,} queries with a selected character name, R04's shared-name neighbor rate "
                 f"was {names.loc['R04', 'shared_name_neighbor_rate']:.1%} and R21's was {names.loc['R21', 'shared_name_neighbor_rate']:.1%}. "
                 "The association table records the concentration of these names within screened authors.")
    a, b = chunks.loc["Directly chunked"], chunks.loc["Unchanged query vector"]
    lines.append(f"- MiniLM Overlap@10 was {a['mean_overlap_at_k']:.3f} for directly chunked quotes. For unchanged query vectors, "
                 f"{int(b['changed_neighborhood_queries']):,} of {int(b['queries']):,} queries changed top-10 membership "
                 f"(mean overlap {b['mean_overlap_at_k']:.4f}).")
    lines.extend(["", "## Provisional shortlist for later visualization", ""])
    selected = [("R03", "Unfiltered unigram TF-IDF anchor for the stopword and n-gram comparisons."),
                ("R04", "Filtered unigram TF-IDF reference for the lexical and LSA contrasts."),
                ("R09", "Filtered bigrams with original adjacency, paired with R04 to isolate added features."),
                ("R11", "100-dimensional P5 LSA as a compact latent contrast to its R04 input."),
                ("R17", "Filtered GloVe mean as a static embedding contrast using the same P5 words."),
                ("R21", "Chunk-aware contextual vectors with coverage of complete long quotations.")]
    agreement = controls.set_index(["representation_a", "representation_b"])
    for rid, reason in selected:
        reference = random.loc[random["representation_id"].eq(rid) & random["mode"].eq("Cross-author")].iloc[0]
        metrics = f"Cross-author tag precision was {reference['observed']:.1%}, with a {reference['random_mean']:.1%} random reference."
        if rid == "R09":
            metrics += f" Overlap@10 with R04 was {agreement.loc[('R04', 'R09'), 'overlap_mean']:.3f}."
        lines.append(f"- **{rid}.** {reason} {metrics}")
    lines.extend(["", "These configurations are comparison anchors. The geometry, metadata coherence and qualitative examples "
                  "provide separate lines of evidence for the next review.", ""])
    (out / "findings.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step2-dir", type=Path, default=ROOT / "Representation" / "Step2")
    parser.add_argument("--prepared-dir", type=Path, default=ROOT / "DataPreparation")
    parser.add_argument("--preprocessing-dir", type=Path, default=ROOT / "Preprocessing")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "RepresentationAnalysis" / "Step3")
    parser.add_argument("--reuse", action="store_true", help="Reuse outputs with matching inputs, settings and file hashes.")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    for protected in (args.step2_dir.parent, args.prepared_dir, args.preprocessing_dir):
        if out.is_relative_to(protected.resolve()) or protected.resolve().is_relative_to(out):
            raise ValueError(f"Step 3 output and the protected input directory must be separate: {protected}")
    inputs = load_inputs(args.step2_dir, args.prepared_dir, args.preprocessing_dir)
    script_root = Path(__file__).resolve().parent
    scripts = {name: sha256_file(script_root / name) for name in ("quote_similarity.py", "quote_similarity_metadata.py",
               "quote_similarity_linguistic.py", "quote_similarity_figures.py")}
    settings = dict(seed=SEED, neighbor_ranks=list(K_VALUES), zero_tolerance=ZERO_TOLERANCE, norm_tolerance=NORM_TOLERANCE,
                    spearman_sample_target=PAIR_SAMPLE_SIZE, random_repetitions=BASELINE_DRAWS, code_sha256=scripts, **inputs.identity)
    receipt = out / "analysis_manifest.json"
    if args.reuse and receipt.is_file():
        saved = json.loads(receipt.read_text(encoding="utf-8"))
        if saved["settings"] == settings and all((out / file).is_file() and sha256_file(out / file) == digest
                                                 for file, digest in saved["outputs"].items()):
            print(f"Reused verified Step 3 analysis at {out}")
            return
    for directory in OUTPUT_DIRS:
        (out / directory).mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        main_rows, inclusive, energy = validate_matrices(inputs, out)
        analyze(inputs, main_rows, inclusive, out)
    write_methodology(out, inputs, main_rows, inclusive)
    write_findings(out)
    from quote_similarity_figures import save_similarity_figures

    save_similarity_figures(out)
    outputs = {path.relative_to(out).as_posix(): sha256_file(path) for path in sorted(out.rglob("*")) if path.is_file() and path != receipt}
    write_json(receipt, dict(settings=settings, original_quotes=len(inputs.corpus.index), main_common_quotes=len(main_rows),
                            common_quotes_with_low_energy=len(inclusive), low_energy_rows=len(energy), outputs=outputs))
    print(f"Saved Step 3 analysis for {len(main_rows):,} common queries to {out}", flush=True)


if __name__ == "__main__":
    main()
