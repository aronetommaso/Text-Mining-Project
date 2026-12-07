"""Interpret saved quote and author partitions using original-space evidence."""

from collections import Counter
import json

import numpy as np
import pandas as pd

from clustering_experiments import assignment, rank_results, table
from clustering_models import distance_spaces
from quote_representations import adjacent_bigrams
from quote_similarity import quote_fields


SEED = 42


def coherence(meta, labels):
    """Report only pairs with both annotations present for each metadata comparison."""
    by_cluster = []
    for group in np.unique(labels[labels >= 0]):
        ids = np.flatnonzero(labels == group)
        upper = np.triu_indices(len(ids), 1)
        left, right = ids[upper[0]], ids[upper[1]]
        jac = meta.jaccard[left, right]
        known = (meta.authors[left] >= 0) & (meta.authors[right] >= 0)
        cross = known & (meta.authors[left] != meta.authors[right])
        tags = np.isfinite(jac)
        by_cluster.append((jac[tags], jac[tags & cross], ~cross[known]))
    result = {}
    for index, name in enumerate(("tag", "cross_author_tag", "author")):
        values = [elements[index] for elements in by_cluster if len(elements[index])]
        count = sum(map(len, values))
        result[name + "_pairs"] = count
        result[name + "_shared_rate"] = sum(np.count_nonzero(v > 0) for v in values) / count if count else np.nan
        result[name + "_macro_rate"] = np.mean([np.mean(v > 0) for v in values]) if count else np.nan
        if index < 2:
            result[name + "_mean_jaccard"] = sum(v.sum(dtype=float) for v in values) / count if count else np.nan
    return result


def shuffled_partition(labels, rng):
    shuffled = labels.copy()
    assigned = labels >= 0
    shuffled[assigned] = rng.permutation(labels[assigned])
    return shuffled


def quote_documents(corpus):
    base = corpus.inputs.corpus
    words = [base.tokens["p5"][i] for i in corpus.rows]
    bigrams = [list(adjacent_bigrams(base.tokens["p4"][i], base.records[i]["p4_sentence_lengths"],
                                    base.records[i]["retained_p4_positions"]["p5"])) for i in corpus.rows]
    return words, bigrams


def summarize_counter(counter, limit=10):
    return " | ".join(f"{word} ({count:.3g})" for word, count in sorted(counter.items(), key=lambda item: (-item[1], item[0]))[:limit])


def cluster_terms(docs, groups):
    counts = {label: Counter(word for i in ids for word in docs[i]) for label, ids in groups.items()}
    class_frequency = Counter(term for block in counts.values() for term in block)
    weights = {}
    for label, counter in counts.items():
        total = sum(counter.values())
        weights[label] = {term: (value / total) * (1 + np.log((1 + len(groups)) / (1 + class_frequency[term])))
                          for term, value in counter.items()}
    return counts, weights


def medoid_order(d, positions, ids):
    block = d[np.ix_(positions, positions)]
    means = block.sum(axis=1) / max(1, len(positions) - 1)
    return positions[np.lexsort((ids[positions], means))], means


def entropy(counter):
    counts = np.asarray(list(counter.values()))
    if not len(counts):
        return np.nan
    p = counts / counts.sum()
    return float(-np.sum(p * np.log(p)))


def interpret_quotes(stage, corpus, choose):
    results = pd.read_csv(stage / "experiment_results.csv")
    ranked = rank_results(results)
    if ranked.empty:
        print("No valid quote partitions are available for interpretation.", flush=True)
        return
    ranked = ranked.loc[ranked.sweep_pass.ne("screen")]
    groups = ranked.groupby("representation")
    candidates = []
    for _, group in groups:
        usable = group.loc[~group.flagged]
        candidates.extend(pd.concat([group.head(1), usable.head(3)], ignore_index=True).drop_duplicates("experiment_id").to_dict("records"))
    meta = corpus.metadata
    summary, lift = [], {}
    for row in candidates:
        labels = assignment(stage, row)["labels"]
        observed = coherence(meta, labels)
        assigned = labels >= 0
        any_cluster = np.where(assigned, 0, -1)
        uniform = coherence(meta, any_cluster)["cross_author_tag_shared_rate"]
        lift[row["experiment_id"]] = observed["cross_author_tag_shared_rate"] - uniform
        summary.append(dict(experiment_id=row["experiment_id"], cross_author_uniform=uniform,
                            cross_author_tag_lift=lift[row["experiment_id"]], **observed))
    source, finalists = choose(results, tuple(results.representation.unique()), lift)
    if source.empty:
        return
    table(stage / "thematic_source_partitions.csv", source)
    table(stage / "detail_finalists.csv", finalists if len(finalists.columns) else source.iloc[:0])
    table(stage / "Evaluation" / "quote_metadata_screen.csv", summary)
    words, bigrams = quote_documents(corpus)
    all_tags = Counter(tag for tags in meta.tags for tag in tags)
    profiles, examples, annotation, terms, nulls, observations, intercluster = [], [], [], [], [], [], []
    density = pd.read_csv(corpus.step4["LocalDensity/quote_distances.csv"]).query("k == 10")
    for rid, selected in source.groupby("representation"):
        _, geometry = distance_spaces(corpus.matrix(rid))
        distance = geometry["cosine"]
        local = density.loc[density.representation_id.eq(rid)].set_index("canonical_quote_id").loc[corpus.ids]
        for row in selected.to_dict("records"):
            saved = assignment(stage, row)
            if not np.array_equal(saved["ids"], corpus.ids):
                raise ValueError("Failed quote assignment alignment.")
            labels, sil = saved["labels"], saved["silhouette"]
            distinct = np.unique(labels[labels >= 0])
            clusters = {label: np.flatnonzero(labels == label) for label in distinct}
            frequent, weighted = cluster_terms(words, clusters)
            rng = np.random.default_rng(SEED)
            observed = coherence(meta, labels)
            draws = [coherence(meta, shuffled_partition(labels, rng)) for _ in range(100)]
            for draw, value in enumerate(draws, 1):
                nulls.append(dict(experiment_id=row["experiment_id"], draw=draw, **value))
            observations.append(dict(experiment_id=row["experiment_id"], **observed))
            per_medoid = {}
            for label, ids in clusters.items():
                key = dict(experiment_id=row["experiment_id"], representation=rid, cluster=int(label))
                ordered, mean_d = medoid_order(distance, ids, corpus.ids)
                per_medoid[label] = ordered[0]
                tags = Counter(tag for i in ids for tag in meta.tags[i])
                known_author = meta.quotes.screened_author.iloc[ids].dropna()
                authors = Counter(known_author)
                names = Counter(name for i in ids for name in meta.name_sets[i])
                term_order = sorted(weighted[label], key=lambda term: (-weighted[label][term], term))
                tag_coverage = sum(bool(meta.tags[i]) for i in ids)
                ordered_examples = np.r_[ordered[:3], ordered[-min(2, max(0, len(ordered)-3)):]] if len(ordered) > 3 else ordered
                lengths = meta.quotes.word_tokens.iloc[ids]
                profile_label = " / ".join(term_order[:3]) if term_order else "Lexically sparse group"
                profiles.append(dict(**key, profile_label=profile_label, quotes=len(ids),
                                     mean_silhouette=np.mean(sil[ids]), negative_silhouette_fraction=np.mean(sil[ids] < 0),
                                     intra_cluster_cosine=1 - mean_d.mean() if len(ids) > 1 else np.nan,
                                     medoid_id=corpus.ids[ordered[0]], frequent_words=summarize_counter(frequent[label]),
                                     discriminative_words=summarize_counter(weighted[label]),
                                     frequent_bigrams=summarize_counter(Counter(token for i in ids for token in bigrams[i])),
                                     frequent_tags=summarize_counter(tags), named_characters=summarize_counter(names),
                                     screened_distinct_authors=len(authors), screened_author_coverage=len(known_author)/len(ids),
                                     dominant_authors=summarize_counter(authors), author_entropy=entropy(authors),
                                     largest_author_share=max(authors.values(), default=0) / len(known_author) if len(known_author) else np.nan,
                                     tag_coverage=tag_coverage/len(ids), word_tokens_median=lengths.median(),
                                     word_tokens_p10=lengths.quantile(.1), word_tokens_p90=lengths.quantile(.9),
                                     negation_share=corpus.traits["negated"][ids].mean(),
                                     character_share=np.mean([bool(meta.name_sets[i]) for i in ids]),
                                     median_original_tenth_neighbor_distance=local.kth_distance.iloc[ids].median()))
                for i, index in enumerate(ordered_examples):
                    examples.append(dict(**key, role="Representative" if i < 3 else "Peripheral", **quote_fields(meta, index)))
                for term in term_order[:18]:
                    terms.append(dict(**key, term=term, weight=weighted[label][term]))
                for tag, count in tags.items():
                    annotation.append(dict(**key, annotation_type="Tag", annotation=tag, count=count,
                                           share=count/tag_coverage, enrichment=(count/tag_coverage)/(all_tags[tag]/meta.tagged.sum())))
                for author, count in authors.items():
                    annotation.append(dict(**key, annotation_type="Author", annotation=author, count=count,
                                           share=count/len(known_author), enrichment=np.nan))
            for a, ia in per_medoid.items():
                for b, ib in per_medoid.items():
                    intercluster.append(dict(experiment_id=row["experiment_id"], cluster_a=a, cluster_b=b,
                                             medoid_cosine=1-distance[ia, ib]))
    table(stage / "cluster_profiles.csv", profiles)
    for name, records in (("quote_examples", examples), ("cluster_annotations", annotation), ("discriminative_terms", terms),
                          ("matched_random_partitions", nulls), ("observed_metadata_coherence", observations),
                          ("intercluster_similarity", intercluster)):
        table(stage / "Interpretation" / f"{name}.csv", records)
    maps = pd.read_csv(corpus.step4["projection_coordinates.csv"]).query("method == 'UMAP' and trial == 'Baseline'")
    table(stage / "Interpretation" / "quote_umap.csv", maps)
    describe_quote_clusters(stage)


def describe_quote_clusters(stage):
    profiles = pd.read_csv(stage / "cluster_profiles.csv")
    examples = pd.read_csv(stage / "Interpretation" / "quote_examples.csv")
    chosen = pd.read_csv(stage / "detail_finalists.csv")
    lines = ["# Quote cluster profiles", "", "Term signatures summarize clusters for inspection. "
             "Labels need agreement among the original quotations, discriminative language, and thematic annotations."]
    for row in chosen.itertuples():
        lines.extend(["", f"## {row.representation} · {row.algorithm} · {row.experiment_id}", "",
                      f"Cosine silhouette {row.primary_silhouette:.3f}. Coverage {row.coverage:.1%}."])
        subset = profiles.loc[profiles.experiment_id.eq(row.experiment_id)]
        for p in subset.itertuples():
            quote = examples.loc[examples.experiment_id.eq(row.experiment_id) & examples.cluster.eq(p.cluster)]
            lines.extend(["", f"### Group {p.cluster} · {p.profile_label}", "",
                          f"{p.quotes} quotes. Leading tags include {p.frequent_tags}. "
                          f"Screened author concentration is {p.largest_author_share:.1%} at its maximum.",
                          "", f"> {str(quote.iloc[0].text).replace(chr(10), ' ')}"])
            if p.mean_silhouette <= .05 or p.negative_silhouette_fraction > .35:
                lines.append("\nThis group has mixed geometric membership. Inspect the peripheral examples before assigning a theme.")
    (stage / "Interpretation" / "qualitative_quote_profiles.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def author_profiles(stage, corpus, authors, choices, profiles):
    documents, _ = quote_documents(corpus)
    meta = corpus.metadata
    word_counts = [Counter(term for i in positions for term in documents[i]) for positions in authors.members]
    tag_counts = [Counter(tag for i in positions for tag in meta.tags[i]) for positions in authors.members]
    name_counts = [Counter(name for i in positions for name in meta.name_sets[i]) for positions in authors.members]
    rows, members, themes = [], [], []
    for representation, choices_by_rep in choices.groupby("representation"):
        matrix, index, info = profiles[representation]
        valid = index.profile_valid.to_numpy(dtype=bool)
        _, distances = distance_spaces(matrix[valid], "source_experiment" in info)
        metric = "hellinger" if "hellinger" in distances else "cosine"
        frame = pd.Index(authors.ids)
        valid_ids = pd.Index(authors.ids[valid])
        source_cols = None
        if metric == "hellinger":
            source_cols = pd.read_csv(stage / "Representations" / f"{representation}_columns.csv")
        quote_matrix = corpus.matrix(info["quote_representation"])
        for choice in choices_by_rep.to_dict("records"):
            saved = assignment(stage, choice)
            ids, labels, silhouettes = saved["ids"], saved["labels"], saved["silhouette"]
            positions = frame.get_indexer(ids)
            lookup = valid_ids.get_indexer(ids)
            if (positions < 0).any() or (lookup < 0).any():
                raise ValueError("Author clustering assignments fail canonical alignment.")
            d = distances[metric][np.ix_(lookup, lookup)]
            groups_present = np.unique(labels[labels >= 0])
            term_frequency = Counter(
                term for label in groups_present
                for term in set().union(*(word_counts[i].keys() for i in positions[labels == label]))
            )
            for label in groups_present:
                loc = np.flatnonzero(labels == label)
                groups = positions[loc]
                ordered, dist = medoid_order(d, loc, ids)
                medoid = positions[ordered[0]]
                word_weight, tag_weight, name_weight = Counter(), Counter(), Counter()
                tag_entropy = []
                samples = []
                for i in groups:
                    idx = authors.members[i]
                    author_words, author_tags, author_names = word_counts[i], tag_counts[i], name_counts[i]
                    tag_entropy.append(entropy(author_tags))
                    for target, counter in ((word_weight, author_words), (tag_weight, author_tags), (name_weight, author_names)):
                        total = sum(counter.values())
                        target.update({k: v / (total * len(groups)) for k, v in counter.items()})
                    members.append(dict(experiment_id=choice["experiment_id"], cluster=int(label),
                                        author_id=authors.ids[i], author=authors.index.author.iloc[i], quotes=len(idx),
                                        names=summarize_counter(author_names)))
                    samples.append(len(idx))
                sample_ids = authors.members[medoid]
                products = quote_matrix[sample_ids] @ quote_matrix[sample_ids].T
                if hasattr(products, "toarray"):
                    products = products.toarray()
                quote_order = sample_ids[np.lexsort((corpus.ids[sample_ids], -products.sum(axis=1)))]
                summary = dict(experiment_id=choice["experiment_id"], representation=representation, threshold=choice["threshold"],
                               cluster=int(label), authors=len(groups), associated_quotes=sum(samples),
                               author_support_min=min(samples), author_support_median=np.median(samples), author_support_max=max(samples),
                               medoid_author=authors.index.author.iloc[medoid],
                               member_authors=" | ".join(authors.index.author.iloc[groups]),
                               mean_pair_distance=dist.mean() if len(loc) > 1 else np.nan, distance_metric=metric,
                               mean_silhouette=np.mean(silhouettes[loc]), tag_profile=summarize_counter(tag_weight),
                               lexical_profile=summarize_counter(word_weight), character_profile=summarize_counter(name_weight),
                               discriminative_terms=summarize_counter(
                                   {term: weight * (1 + np.log((1 + len(groups_present)) / (1 + term_frequency[term])))
                                    for term, weight in word_weight.items()}),
                               mean_author_tag_entropy=np.nanmean(tag_entropy) if np.isfinite(tag_entropy).any() else np.nan,
                               representative_quote=meta.quotes.quote_text.iloc[quote_order[0]])
                if source_cols is not None:
                    mean = matrix[groups].mean(axis=0)
                    summary["mean_profile_coverage"] = index.coverage.iloc[groups].mean()
                    summary["mean_author_thematic_entropy"] = index.thematic_entropy.iloc[groups].mean()
                    summary["characteristic_themes"] = summarize_counter(dict(zip(source_cols.profile_label, mean)))
                    themes.extend(dict(experiment_id=choice["experiment_id"], cluster=int(label),
                                       theme_column=j, theme=tag, share=mean[j], author_std=matrix[groups, j].std())
                                  for j, tag in enumerate(source_cols.profile_label))
                rows.append(summary)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["within_cluster_cosine"] = np.where(frame.distance_metric.eq("cosine"), 1-frame.mean_pair_distance, np.nan)
    table(stage / "cluster_profiles.csv", frame)
    table(stage / "Interpretation" / "author_members.csv", members)
    table(stage / "Interpretation" / "theme_profiles.csv", themes)
