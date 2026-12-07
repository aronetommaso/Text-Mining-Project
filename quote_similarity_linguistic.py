"""Targeted neighborhood checks using existing quote tokens, features, and vectors."""

from collections import Counter

import numpy as np
import pandas as pd

from quote_similarity_metadata import K_VALUES, LENGTH_LABELS, label_matrix, macro_metrics, neighborhood_metrics


def mean_available(values: np.ndarray) -> float:
    values = np.asarray(values)
    valid = np.isfinite(values)
    return float(values[valid].mean()) if valid.any() else np.nan


def negation_rows(rid, meta, traits, ranks) -> tuple[list[dict], list[dict]]:
    group_masks = [("Contains not", traits["has_not"]), ("Other protected negation", traits["negated"] & ~traits["has_not"]),
                   ("No protected negation", ~traits["negated"])]
    rows, strata = [], []
    for label, group in group_masks:
        queries = np.flatnonzero(group)
        for k in K_VALUES:
            neighbors = ranks.indexes[queries, :k]
            rows.append(dict(analysis="Negation", representation_id=rid, group=label, mode="All candidates", k=k,
                             queries=len(queries), mean_cosine=mean_available(ranks.scores[queries, :k]),
                             **macro_metrics(neighborhood_metrics(meta, queries, neighbors))))
        neighbors = ranks.indexes[queries, :10]
        similarity = ranks.scores[queries, :10]
        pair_tags = meta.jaccard[queries[:, None], neighbors]
        for left, bracket in enumerate(LENGTH_LABELS):
            for right, candidate_bracket in enumerate(LENGTH_LABELS):
                cell = (meta.lengths[queries, None] == left) & (meta.lengths[neighbors] == right)
                for tag_group, tag_mask in [("Shared tags", pair_tags > 0), ("No shared tags", pair_tags == 0)]:
                    combined = cell & tag_mask
                    if combined.any():
                        strata.append(dict(representation_id=rid, group=label, query_length=bracket,
                                           neighbor_length=candidate_bracket, theme=tag_group, k=10,
                                           pairs=int(combined.sum()), queries=int(combined.any(axis=1).sum()),
                                           mean_cosine=similarity[combined].mean()))
    return rows, strata


def not_feature_contribution(rid, matrix, vocabulary, scores, meta) -> tuple[dict, list[dict]]:
    column = vocabulary.index("not")
    weights = matrix[:, column].toarray().ravel()
    present = np.flatnonzero(weights > 0)
    a, b = np.triu_indices(len(present), 1)
    left, right = present[a], present[b]
    similarity = scores[left, right]
    positive = similarity > 0
    similarity, left, right = similarity[positive], left[positive], right[positive]
    contribution = weights[left] * weights[right]
    fraction = np.clip(contribution / similarity, 0, 1)
    cutoff = max(.15, float(np.quantile(similarity, .95))) if len(similarity) else np.nan
    top = similarity >= cutoff
    dominant = top & (fraction >= .50)
    summary = dict(representation_id=rid, quotes_with_not_feature=len(present), shared_not_positive_pairs=len(similarity),
                   high_similarity_threshold=cutoff, high_similarity_pairs=int(top.sum()),
                   dominant_not_pairs=int(dominant.sum()), mean_not_share_all=mean_available(fraction),
                   mean_not_share_high_similarity=mean_available(fraction[top]))
    candidates = np.flatnonzero(top)
    ids = meta.quotes["canonical_quote_id"].to_numpy()
    ordered = candidates[np.lexsort((ids[right[candidates]], ids[left[candidates]], -similarity[candidates],
                                     -fraction[candidates]))[:5]]
    examples = []
    for loc in ordered:
        i, j = left[loc], right[loc]
        terms = matrix[i].multiply(matrix[j]).tocsr()
        order = np.lexsort((terms.indices, -terms.data))
        other = [(vocabulary[terms.indices[p]], terms.data[p]) for p in order if terms.indices[p] != column]
        examples.append(dict(representation_id=rid, canonical_id_a=ids[i], canonical_id_b=ids[j],
                             text_a=meta.quotes["quote_text"].iat[i], text_b=meta.quotes["quote_text"].iat[j],
                             cosine_similarity=similarity[loc], not_contribution=contribution[loc],
                             not_share_of_cosine=fraction[loc], other_feature_contribution=float(terms.sum() - contribution[loc]),
                             strongest_other_features=" | ".join(f"{word} ({weight:.5f})" for word, weight in other[:5])))
    return summary, examples


def rank_changes(left, right, queries: np.ndarray, k: int) -> dict:
    a = left.indexes[:, :k]
    b = right.indexes[:, :k]
    shared = a[:, :, None] == b[:, None, :]
    count = shared.sum(axis=(1, 2))
    numbers = np.arange(k)
    difference = abs(numbers[:, None] - numbers[None, :])
    mean_rank_change = np.divide((shared * difference).sum(axis=(1, 2)), count,
                                 out=np.full(len(queries), np.nan), where=count > 0)
    return dict(overlap_at_k=count / k, top1_changed=a[:, 0] != b[:, 0], shared_neighbor_mean_abs_rank_change=mean_rank_change,
                mean_cosine_before=left.scores[:, :k].mean(axis=1), mean_cosine_after=right.scores[:, :k].mean(axis=1))


def change_table(meta, queries: np.ndarray, left, right, mode: str, k: int) -> pd.DataFrame:
    metrics_a = neighborhood_metrics(meta, queries, left.indexes[:, :k])
    metrics_b = neighborhood_metrics(meta, queries, right.indexes[:, :k])
    data = pd.DataFrame(dict(query_canonical_id=meta.quotes["canonical_quote_id"].to_numpy()[queries], mode=mode, k=k,
                             **rank_changes(left, right, queries, k)))
    for key in ("shared_tag_precision", "mean_tag_jaccard", "same_author_rate", "tag_edge_coverage", "author_edge_coverage"):
        data[f"{key}_before"] = metrics_a[key]
        data[f"{key}_after"] = metrics_b[key]
        data[f"delta_{key}"] = metrics_b[key] - metrics_a[key]
    return data


def change_summary(analysis: str, comparison: str, label: str, data: pd.DataFrame) -> dict:
    changes = {name: mean_available(data[name]) for name in data if name.startswith(("delta_", "mean_cosine_"))}
    return dict(analysis=analysis, comparison=comparison, group=label, mode=data["mode"].iat[0], k=data["k"].iat[0],
                queries=len(data), mean_overlap_at_k=mean_available(data["overlap_at_k"]),
                top1_changed_queries=int(data["top1_changed"].sum()), changed_neighborhood_queries=int(data["overlap_at_k"].lt(1).sum()),
                shared_neighbor_mean_abs_rank_change=mean_available(data["shared_neighbor_mean_abs_rank_change"]),
                tag_queries_paired=int(data["delta_shared_tag_precision"].notna().sum()), **changes)


def paired_neighborhood_changes(meta, traits, ranks: dict, cross: dict) -> tuple[list[dict], pd.DataFrame]:
    details, summaries = [], []
    for mode, queries, source in [("All candidates", np.arange(len(meta.quotes)), ranks), ("Cross-author", meta.cross_queries, cross)]:
        for k in K_VALUES:
            detail = change_table(meta, queries, source["R04"], source["R05"], mode, k)
            detail["affected"] = traits["dialogue_affected"][queries]
            detail["screened_author"] = meta.quotes["screened_author"].to_numpy()[queries]
            details.append(detail)
            slices = [("Affected", detail.loc[detail["affected"]]), ("Unaffected", detail.loc[~detail["affected"]])]
            for author in ("Cassandra Clare", "J.K. Rowling"):
                for affected, label in ((True, "affected"), (False, "unaffected")):
                    eligible = detail["screened_author"].eq(author) & detail["affected"].eq(affected)
                    slices.append((f"{author} · {label}", detail.loc[eligible]))
            summaries.extend(change_summary("Dialogue", "R04 vs R05", group, frame) for group, frame in slices if len(frame))
    return summaries, pd.concat(details, ignore_index=True)


def name_rows(meta, ranks: dict, cross: dict, focus: tuple) -> tuple[list[dict], list[dict], list[dict]]:
    membership, labels = label_matrix(meta.name_sets)
    shared = (membership @ membership.T).toarray() > 0
    name_queries = membership.getnnz(axis=1) > 0
    output, examples, association = [], [], []
    for label in labels:
        matching = np.flatnonzero([label in words for words in meta.name_sets])
        author_counts = Counter(meta.quotes["screened_author"].iloc[i] for i in matching if meta.authors[i] >= 0)
        total = sum(author_counts.values())
        for name, count in sorted(author_counts.items(), key=lambda row: (-row[1], row[0])):
            association.append(dict(name_token=label, quotes_with_token=len(matching), screened_author=name,
                                    screened_quotes_with_token=total, author_quotes_with_token=count,
                                    share_of_screened_token_quotes=count / total))
    for rid in ranks:
        for mode, queries, neighborhood in [("All candidates", np.arange(len(meta.quotes)), ranks[rid]),
                                             ("Cross-author", meta.cross_queries, cross[rid])]:
            select = name_queries[queries]
            actual_queries = queries[select]
            if not len(actual_queries):
                continue
            for k in K_VALUES:
                neighbors = neighborhood.indexes[select, :k]
                name_hits = shared[actual_queries[:, None], neighbors]
                output.append(dict(analysis="Fictional names", representation_id=rid, group="At least one selected name", mode=mode,
                                   k=k, queries=len(actual_queries), shared_name_neighbor_rate=name_hits.mean(),
                                   **macro_metrics(neighborhood_metrics(meta, actual_queries, neighbors))))
        if rid in focus:
            for label in labels:
                matches = np.flatnonzero([label in values for values in meta.name_sets])
                i = int(matches[0])
                for rank, j in enumerate(ranks[rid].indexes[i, :5], 1):
                    a, b = meta.quotes.iloc[[i, j]].itertuples(index=False)
                    examples.append(dict(name_token=label, representation_id=rid, query_canonical_id=a.canonical_quote_id,
                                         neighbor_canonical_id=b.canonical_quote_id, rank=rank,
                                         cosine_similarity=ranks[rid].scores[i, rank - 1], query_text=a.quote_text,
                                         neighbor_text=b.quote_text, query_author=a.author, neighbor_author=b.author,
                                         same_screened_author=meta.authors[i] >= 0 and meta.authors[i] == meta.authors[j],
                                         shared_name_tokens=" | ".join(sorted(meta.name_sets[i] & meta.name_sets[j]))))
    return output, examples, association


def chunk_rows(meta, ranks: dict, affected_ids: set, embeddings: list[np.ndarray]) -> tuple[list, pd.DataFrame, list]:
    ids = meta.quotes["canonical_quote_id"].to_numpy()
    affected = np.isin(ids, list(affected_ids))
    if set(ids[affected]) != affected_ids:
        raise ValueError("Some audited chunked quotes were excluded from the common corpus.")
    if not np.array_equal(embeddings[0][~affected], embeddings[1][~affected]):
        raise ValueError("The saved MiniLM vectors disagree outside the audited long-quote cohort.")
    left, right = ranks["R20"], ranks["R21"]
    details, summaries, transitions = [], [], []
    for k in K_VALUES:
        table = change_table(meta, np.arange(len(ids)), left, right, "All candidates", k)
        table["directly_chunked"] = affected
        table["chunked_neighbors_before"] = affected[left.indexes[:, :k]].sum(axis=1)
        table["chunked_neighbors_after"] = affected[right.indexes[:, :k]].sum(axis=1)
        details.append(table)
        for cohort, mask in [("Directly chunked", affected), ("Unchanged query vector", ~affected)]:
            sub = table.loc[mask]
            row = change_summary("MiniLM chunking", "R20 vs R21", cohort, sub)
            row["mean_chunked_neighbors_before"] = sub["chunked_neighbors_before"].mean()
            row["mean_chunked_neighbors_after"] = sub["chunked_neighbors_after"].mean()
            summaries.append(row)
    for i in np.flatnonzero(affected):
        positions = [{j: rank for rank, j in enumerate(side.indexes[i], 1)} for side in (left, right)]
        for j in sorted(set(positions[0]) | set(positions[1]), key=lambda index: int(ids[index])):
            ranks_at = [position.get(j) for position in positions]
            scores = [float(side.scores[i, rank - 1]) if rank else float(np.dot(matrix[i], matrix[j]))
                      for side, matrix, rank in zip((left, right), embeddings, ranks_at)]
            transitions.append(dict(query_canonical_id=ids[i], neighbor_canonical_id=ids[j], rank_truncated=ranks_at[0],
                                    rank_chunked=ranks_at[1], cosine_truncated=scores[0], cosine_chunked=scores[1],
                                    cosine_change=scores[1] - scores[0], status=("Stayed in top 20" if all(ranks_at) else
                                                                               "Entered top 20" if ranks_at[1] else "Left top 20")))
    return summaries, pd.concat(details, ignore_index=True), transitions
