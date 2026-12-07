"""Generate the final analytical tables from the verified quote and author partitions."""

from collections import Counter
import json

import numpy as np
import pandas as pd

from author_representations import thematic_profiles
from clustering_comparison import agreement, draw_author_quotes, mean_overlap, refit, tags_by_author, top_five
from clustering_experiments import assignment, digest, save_arrays, source_receipt, table
from clustering_interpretation import cluster_terms, entropy, medoid_order, quote_documents, shuffled_partition
from clustering_models import distance_spaces
from quote_representations import sha256_file
from quote_similarity import ROOT, quote_fields

from clustering_final import FINAL, RATIONALE, aligned


NAMES = {
    "R03": "Unfiltered TF-IDF", "R04": "Filtered TF-IDF", "R09": "Filtered TF-IDF + bigrams",
    "R11": "LSA (100 dimensions)", "R17": "Mean GloVe embeddings", "R21": "Sentence-BERT",
}
# Reviewed against the saved official medoids, terms, tags and author frequencies.
LABELS = (
    ("Things and choices", "Mixed", "Low", "Quotes about possessions and choices share the broad word things and span several subjects."),
    ("Ways of thinking", "Lexical", "Moderate", "Think recurs in motivational statements and playful advice about thought."),
    ("Keeping going", "Mixed", "Low", "The medoid emphasizes perseverance, while fictional travel and dialogue supply contrasting examples."),
    ("Heart and feeling", "Thematic", "Moderate", "Heart imagery connects expressions of love, feeling and emotional richness."),
    ("Words and expression", "Thematic", "Moderate", "The medoid discusses writing and expression, supported by writing and words tags."),
    ("Truth and deception", "Thematic", "Moderate", "Truth and comforting lies recur in the leading examples, with a broader humorous tail."),
    ("Fictional dialogue", "Narrative or character-driven", "High", "Dialogue cues and named characters recur, with a strong Cassandra Clare attribution component."),
    ("People and social judgment", "Lexical", "Moderate", "People occurs in statements about morality, social conduct and personal dislike."),
    ("Good, bad and wordplay", "Lexical", "Low", "Recurring evaluative words and playful senses of good span multiple subjects."),
    ("Living in the world", "Mixed", "Low", "World and life link varied statements about identity, places and expectations."),
    ("Everyday reflections", "Lexical", "Low", "Every and day recur across otherwise broad reflections and advice."),
    ("Sometimes and uncertainty", "Lexical", "Moderate", "The repeated sometimes construction links statements about uncertainty, change and risk."),
    ("Always and never statements", "Lexical", "Low", "Absolute and contrasting constructions occur across loyalty, humor and encouragement."),
    ("Mixed advice and negation", "Mixed", "Low", "Advice, dialogue and aphorisms share negation and modal verbs across many tags."),
    ("Love and relationships", "Thematic", "High", "The love tag and relationship vocabulary are frequent, with love declarations and judgment in central examples."),
    ("Never and prohibitions", "Lexical", "Moderate", "Never recurs in humorous statements, prohibitions and maxims."),
    ("One and another", "Mixed", "Low", "Narrative lists and moral aphorisms share indefinite or contrastive vocabulary."),
    ("Different ways forward", "Lexical", "Moderate", "Way links personal choices with advice about paths and responses to risk."),
    ("Likes and comparisons", "Lexical", "Moderate", "Like occurs both as an expression of preference and a cue for comparison."),
    ("Wants and intentions", "Lexical", "Moderate", "Want and negated intentions recur in statements about choices and emotional control."),
    ("Limits, fears and futures", "Mixed", "Low", "Negative constructions connect a broad set of observations about uncertainty and fear."),
    ("Without and conditions", "Lexical", "Moderate", "Without links ethical lists with statements of conditions or requirements."),
    ("Stars and seeing", "Thematic", "Moderate", "Stars and visual imagery occur in central quotes, alongside broader imagery and reflection."),
    ("Collective and moral reflections", "Unclear", "Low", "Collective wording appears in unlike statements about adversity, family and belief."),
    ("Men and women", "Thematic", "High", "Terms and tags refer explicitly to men and women, often in humorous generalizations."),
    ("Human nature and conduct", "Thematic", "Moderate", "Central examples discuss human nature, education and conduct, with a varied periphery."),
    ("Time and assorted reflections", "Mixed", "Low", "Time occurs in representative quotes but residual character tokens complicate lexical interpretation."),
    ("Happiness and choices", "Thematic", "High", "Happiness is frequent in both tags and central quotes about choices, peace and coping."),
    ("Life and personal change", "Thematic", "Moderate", "Life, change and agency are supported by the leading tags and central quotations."),
    ("Books and reading", "Thematic", "High", "Books and reading dominate both distinctive vocabulary and screened tags."),
)
DIALOGUE = {"said", "say", "says", "asked", "ask", "replied", "reply", "whispered", "whisper", "told", "tell"}


def restricted_neighbors(distance, rows, ids):
    block = distance[np.ix_(rows, rows)].copy()
    np.fill_diagonal(block, np.inf)
    order = np.argsort(ids[rows], kind="stable")
    ranked = order[np.argsort(block[:, order], axis=1, kind="stable")[:, :min(5, len(rows) - 1)]]
    return rows[ranked]


def label_table():
    return pd.DataFrame([dict(cluster=i, label=label, category=category, confidence=confidence, qualitative_evidence=reason)
                         for i, (label, category, confidence, reason) in enumerate(LABELS)])


def annotated_counts(groups, annotations, kind):
    marginal = Counter(value for row in annotations for value in row)
    n = len(annotations)
    rows = []
    for label, selection in groups.items():
        local = Counter(value for ix in selection for value in annotations[ix])
        for item, count in local.items():
            fraction, overall = count / len(selection), marginal[item] / n
            rows.append(dict(cluster=label, kind=kind, annotation=item, count=count, share=fraction, global_count=marginal[item],
                             global_share=overall, enrichment=fraction / overall,
                             fraction_of_annotation_in_cluster=count / marginal[item]))
    return rows


def terms_for_quotes(groups, docs, bigrams, filtered_matrix, vocabulary):
    counts, weights = cluster_terms(docs, groups)
    all_words = Counter(term for words in docs for term in words)
    n_terms = sum(all_words.values())
    rows, phrases = [], []
    for label, ids in groups.items():
        local = counts[label]
        total = sum(local.values())
        mean_tfidf = np.asarray(filtered_matrix[ids].mean(axis=0)).ravel()
        terms = set(local) | {vocabulary[i] for i in np.flatnonzero(mean_tfidf)}
        lookup = {name: mean_tfidf[i] for i, name in enumerate(vocabulary)}
        for term in sorted(terms):
            frequency = local[term] / total if total else 0
            rest = (all_words[term] - local[term]) / max(n_terms - total, 1)
            rows.append(dict(cluster=label, term=term, count=local[term], frequency=frequency, corpus_remainder_frequency=rest,
                             discriminative_lift=frequency-rest, class_tfidf=weights[label].get(term, 0), mean_tfidf=lookup.get(term, 0)))
        counter = Counter(term for i in ids for term in bigrams[i])
        denominator = sum(counter.values())
        phrases.extend(dict(cluster=label, phrase=term, count=count, frequency=count/denominator)
                       for term, count in sorted(counter.items()))
    return rows, phrases


def quote_pair_rates(meta, ids):
    a, b = np.triu_indices(len(ids), 1)
    left, right = ids[a], ids[b]
    jac = meta.jaccard[left, right]
    both = (meta.authors[left] >= 0) & (meta.authors[right] >= 0)
    eligible = np.isfinite(jac)
    cross = eligible & both & (meta.authors[left] != meta.authors[right])
    scores = {}
    for key, keep in (("tag", eligible), ("cross_author_tag", cross)):
        values = jac[keep]
        scores[key+"_pairs"] = len(values)
        scores[key+"_rate"] = float(np.mean(values > 0)) if len(values) else np.nan
        scores[key+"_jaccard"] = float(values.mean()) if len(values) else np.nan
    return scores


def quote_analysis(corpus, model, docs, bigrams):
    _, distances = distance_spaces(model.features)
    d = distances["cosine"]
    groups = {int(label): np.flatnonzero(model.labels == label) for label in np.unique(model.labels)}
    meta = corpus.metadata
    lengths = meta.quotes.word_tokens.to_numpy()
    authors = [{a} if pd.notna(a) else set() for a in meta.quotes.screened_author]
    annotations = [*annotated_counts(groups, meta.tags, "Tag"), *annotated_counts(groups, authors, "Screened author")]
    terms, phrases = terms_for_quotes(groups, docs, bigrams, corpus.matrix("R04"), corpus.inputs.vocabularies["R04"])
    profiles, examples = [], []
    for label, rows in groups.items():
        ordered, means = medoid_order(d, rows, model.ids)
        by_mean = dict(zip(rows, means))
        medoid = int(ordered[0])
        prevalence = Counter(a for i in rows for a in authors[i])
        tags = Counter(tag for i in rows for tag in meta.tags[i])
        known = sum(prevalence.values())
        profiles.append(dict(cluster=label, quotes=len(rows), quote_share=len(rows)/len(model.ids),
                             distinct_authors=len(prevalence), mean_word_tokens=lengths[rows].mean(),
                             median_word_tokens=np.median(lengths[rows]), mean_silhouette=model.silhouettes[rows].mean(),
                             median_silhouette=np.median(model.silhouettes[rows]),
                             negative_share=np.mean(model.silhouettes[rows] < 0), medoid_id=model.ids[medoid],
                             screened_author_coverage=known/len(rows), distinct_tags=len(tags),
                             tagged_quote_share=np.mean([bool(meta.tags[i]) for i in rows]), tag_entropy=entropy(tags),
                             top_tag_share=max(tags.values(),default=0)/len(rows), author_entropy=entropy(prevalence),
                             largest_author_share=max(prevalence.values(), default=0)/known if known else np.nan,
                             character_share=np.mean([bool(meta.name_sets[i]) for i in rows]),
                             dialogue_share=np.mean([bool(DIALOGUE.intersection(docs[i])) for i in rows]),
                             negation_share=corpus.traits["negated"][rows].mean(), **quote_pair_rates(meta, rows)))
        chosen = []
        seen = set(authors[medoid])
        for i in ordered[1:21]:
            if authors[i] and not authors[i].issubset(seen) and len(chosen) < 5:
                chosen.append(i)
                seen.update(authors[i])
        chosen.extend(i for i in ordered[1:] if i not in chosen and len(chosen) < 5)
        chosen = sorted(chosen, key=lambda i: (by_mean[i], model.ids[i]))
        peripheral = [i for i in ordered[::-1] if i != medoid and i not in chosen][:3]
        already = {medoid, *chosen, *peripheral}
        negative = [i for i in rows[np.lexsort((model.ids[rows], model.silhouettes[rows]))]
                    if model.silhouettes[i] < 0 and i not in already][:3]
        for role, selection in (("Medoid", [medoid]), ("Representative", chosen),
                                ("Peripheral", peripheral), ("Negative silhouette", negative)):
            examples.extend(dict(cluster=label, role=role, example_rank=rank, **quote_fields(meta, i),
                                 silhouette=model.silhouettes[i], cosine_distance_to_medoid=d[i, medoid],
                                 mean_cluster_distance=by_mean[i])
                            for rank,i in enumerate(selection,1))
    rng = np.random.default_rng(42)
    null = []
    for draw in range(1,101):
        signs = shuffled_partition(model.labels, rng)
        null.extend(dict(draw=draw, cluster=label, **quote_pair_rates(meta, np.flatnonzero(signs == label)))
                    for label in groups)
    labels = label_table()
    table(model.path / "cluster_labels.csv", labels)
    table(model.path / "cluster_statistics.csv", pd.DataFrame(profiles).merge(labels))
    table(model.path / "discriminative_terms.csv", terms)
    table(model.path / "bigrams.csv", phrases)
    table(model.path / "metadata_enrichment.csv", annotations)
    table(model.path / "quotation_examples.csv", examples)
    table(model.path / "matched_random_coherence.csv", null)
    table(model.path / "assignments.csv", dict(canonical_quote_id=model.ids, cluster=model.labels, silhouette=model.silhouettes))
    table(model.path / "screened_author_overlay.csv", dict(canonical_quote_id=model.ids,
                                                           screened_author=meta.quotes.screened_author))


def frequencies(rows, tokens):
    c = Counter(term for i in rows for term in tokens[i])
    total = sum(c.values())
    return {term: value / total for term, value in c.items()}


def average_profiles(profiles, indices):
    counter = Counter()
    for i in indices:
        counter.update(profiles[i])
    return {key: value/len(indices) for key,value in sorted(counter.items())}


def author_tables(corpus, authors, model, docs, bigrams, theme_labels, quote_model):
    thematic = model.approach == "C"
    metric = "hellinger" if thematic else "cosine"
    _, distances = distance_spaces(model.features, thematic)
    d = distances[metric]
    ids = model.ids
    index = authors.index.set_index("author_id").loc[ids]
    lookup = pd.Index(authors.ids).get_indexer(ids)
    members = [authors.members[i] for i in lookup]
    groups = {int(label): np.flatnonzero(model.labels == label) for label in np.unique(model.labels)}
    all_rows = np.arange(len(ids))
    meta = corpus.metadata
    author_terms = [frequencies(rows, docs) for rows in members]
    author_grams = [frequencies(rows, bigrams) for rows in members]
    author_tags = [{tag: value/len(rows) for tag,value in Counter(tag for i in rows for tag in meta.tags[i]).items()}
                   for rows in members]
    author_names = [{name: value/len(rows) for name,value in Counter(name for i in rows for name in meta.name_sets[i]).items()}
                    for rows in members]
    background = average_profiles(author_tags, all_rows)
    terms_by_group = {g: average_profiles(author_terms, rows) for g,rows in groups.items()}
    class_freq = Counter(term for profile in terms_by_group.values() for term in profile)
    supports = index.quote_count.to_numpy()
    names = index.author.to_numpy()
    lengths = meta.quotes.word_tokens.to_numpy()
    quotes_space = corpus.matrix("R11" if thematic else "R21")
    themes, profiles, terms, tags, phrases, quotes, summaries, author_rows = [],[],[],[],[],[],[],[]
    for label, selected in groups.items():
        order, means = medoid_order(d, selected, ids)
        by_mean = dict(zip(selected, means))
        top = int(order[0])
        pooled = average_profiles(author_tags, selected)
        signals = average_profiles(author_names, selected)
        summaries.append(dict(cluster=label, authors=len(selected), quotes=int(supports[selected].sum()), medoid=names[top],
                              medoid_author_id=ids[top], coverage=1, mean_silhouette=model.silhouettes[selected].mean(),
                              median_silhouette=np.median(model.silhouettes[selected]),
                              negative_share=np.mean(model.silhouettes[selected]<0), mean_within_distance=means.mean(),
                              mean_word_tokens=np.mean([lengths[members[i]].mean() for i in selected]),
                              dialogue_share=np.mean([np.mean([bool(DIALOGUE.intersection(docs[j])) for j in members[i]])
                                                      for i in selected]),
                              character_share=np.mean([np.mean([bool(meta.name_sets[j]) for j in members[i]]) for i in selected]),
                             mean_theme_entropy=np.mean([entropy(dict(enumerate(model.features[i][model.features[i]>0])))
                                                         for i in selected])
                              if thematic else np.nan,
                              leading_character_names=" | ".join(sorted(signals,key=signals.get,reverse=True)[:5])))
        phrase_profiles = average_profiles(author_grams, selected)
        remainder = average_profiles(author_grams, np.flatnonzero(model.labels != label))
        phrases.extend(dict(cluster=label, phrase=term, author_balanced_frequency=value,
                            rest_frequency=remainder.get(term,0), lift=value-remainder.get(term,0))
                       for term,value in phrase_profiles.items())
        terms.extend(dict(cluster=label, term=term, author_balanced_frequency=value,
                          class_tfidf=value*(1+np.log((1+len(groups))/(1+class_freq[term]))))
                     for term,value in terms_by_group[label].items())
        support_counts = Counter(tag for i in selected for tag in author_tags[i])
        tags.extend(dict(cluster=label, tag=term, author_balanced_share=value, population_share=background[term],
                         supported_authors=support_counts[term], enrichment=value/background[term])
                    for term,value in pooled.items())
        for i in selected:
            rank = int(np.flatnonzero(order==i)[0])+1
            author_rows.append(dict(author_id=ids[i], author=names[i], cluster=label, quote_count=supports[i],
                                    silhouette=model.silhouettes[i], mean_cluster_distance=by_mean[i],
                                    distance_to_medoid=d[i,top], centrality_rank=rank))
        if thematic:
            center = model.features[selected].mean(axis=0)
            average = model.features.mean(axis=0)
            for theme, value in enumerate(center):
                themes.append(dict(cluster=label, source_cluster=theme, theme=theme_labels[theme], share=value,
                                   global_share=average[theme], lift=value-average[theme],
                                   enrichment=value/average[theme], author_std=model.features[selected,theme].std()))
        for i in list(order[:min(3,len(order))]) + (list(order[-1:]) if len(order)>3 else []):
            selection = members[i]
            if thematic:
                focus = int(model.features[i].argmax())
                selection = selection[quote_model.labels[selection]==focus]
            x = quotes_space[selection]
            cosine = np.clip(x @ x.T,-1,1)
            q = selection[np.lexsort((corpus.ids[selection], -cosine.sum(axis=1)))[0]]
            quotes.append(dict(cluster=label, author_id=ids[i], representative_author=names[i],
                               role="Medoid author" if i==top else "Peripheral author" if i==order[-1] else "Central author",
                               **quote_fields(meta,q)))
    nns = restricted_neighbors(d, all_rows, ids)
    near = [dict(author_id=ids[i], author=names[i], neighbor_id=ids[j], neighbor=names[j], rank=k,
                 distance=d[i,j], metric=metric) for i in all_rows for k,j in enumerate(nns[i],1)]
    for label, data in (("membership",author_rows),("cluster_statistics",summaries),("terms",terms),("bigrams",phrases),
                        ("tag_enrichment",tags),("quotation_examples",quotes),("nearest_authors",near)):
        table(model.path / f"{label}.csv",data)
    table(model.path / "cluster_distances.csv",
          [dict(cluster_a=a,cluster_b=b,mean_distance=d[np.ix_(left,right)].sum()/
                (len(left)*(len(right)-(a==b))) if len(left)*(len(right)-(a==b)) else np.nan)
           for a,left in groups.items() for b,right in groups.items()])
    matrix = pd.DataFrame(d,columns=ids).assign(author_id=ids)
    table(model.path / "author_distances.csv",matrix[["author_id",*ids.tolist()]])
    if thematic:
        for i, row in enumerate(model.features):
            for j, value in enumerate(row):
                profiles.append(dict(author_id=ids[i],author=names[i],author_cluster=model.labels[i],source_cluster=j,
                                     theme=theme_labels[j],share=value,quotes=round(value*supports[i])))
        table(model.path / "author_theme_matrix.csv",profiles)
        table(model.path / "cluster_theme_matrix.csv",themes)
        _, inverse, counts = np.unique(model.features, axis=0, return_inverse=True, return_counts=True)
        for i in all_rows:
            author_rows[i] = dict(author_id=ids[i], author=names[i],quote_count=supports[i],
                                  nonzero_components=np.count_nonzero(model.features[i]),
                                  thematic_entropy=entropy(dict(enumerate(model.features[i][model.features[i]>0]))),
                                  identical_profiles=counts[inverse[i]]-1,zero_distance_authors=np.count_nonzero(d[i]<=1e-12)-1)
        table(model.path / "profile_quality.csv",author_rows)
        table(model.path / "profile_quality_summary.csv",
              [dict(authors=len(ids),unique_profiles=len(counts),duplicate_groups=np.count_nonzero(counts>1),
                    authors_with_identical_profiles=counts[counts>1].sum(),
                    identical_pairs=int(np.sum(counts*(counts-1)//2)),zero_distance_pairs=int(np.triu(d<=1e-12,1).sum()),
                    mean_nonzero_components=np.count_nonzero(model.features,axis=1).mean())])
        tag_profiles, _, tag_coverage = tags_by_author(corpus,authors)
        take = np.flatnonzero(tag_coverage[lookup]>0)
        tag_d = distance_spaces(tag_profiles[lookup[take]],thematic=True)[1]["hellinger"]
        matched = d[np.ix_(take,take)]
        i,j = np.triu_indices(len(take),1)
        from scipy.stats import spearmanr
        table(model.path / "screened_tag_agreement.csv", [dict(authors=len(take),pairs=len(i),
                    distance_spearman=spearmanr(matched[i,j],tag_d[i,j]).statistic,
                    overlap_at_5=mean_overlap(top_five(matched),top_five(tag_d)))])
    return d, nns, names


def jaccard_members(before, after):
    """Compare membership sets, excluding self and leaving empty unions undefined."""
    old = before[:,None] == before
    new = after[:,None] == after
    np.fill_diagonal(old,False)
    np.fill_diagonal(new,False)
    union = np.count_nonzero(old | new,axis=1)
    return np.divide(np.count_nonzero(old & new,axis=1),union,out=np.full(len(old),np.nan),where=union>0)


def stability(evidence, corpus, authors, models):
    original = evidence.csv("Clustering/stability_summary.csv")
    ids = [m.row["experiment_id"] for m in models.values()]
    base = original.loc[original.experiment_id.isin(ids)].copy()
    b,c = models["B"],models["C"]
    comparison = FINAL / "Interpretation" / "Comparison" / "Tables"
    experiment = c.row["experiment_id"]
    pop = pd.Index(authors.ids).get_indexer(c.ids)
    positions = [authors.members[i] for i in pop]
    profiles = evidence.csv("Clustering/Robustness/bootstrap_author_profiles.csv")
    old_c = profiles.loc[profiles.representation.eq(c.row["representation"])].copy()
    old_b = profiles.loc[profiles.experiment_id.eq(b.row["experiment_id"])].copy()
    table(comparison / "bootstrap_profile_evidence.csv",pd.concat([old_b,old_c],ignore_index=True))

    rng = np.random.default_rng(42)
    refits, author_fit, labels = [], [], []
    for draw in range(1,21):
        _, matrix, _, keep, _, _ = thematic_profiles(models["A"].labels,draw_author_quotes(positions,rng))
        if not keep.all():
            raise ValueError("A full-coverage thematic bootstrap unexpectedly lost authors.")
        expected = old_c.loc[old_c.draw.eq(draw)].set_index("author_id").loc[c.ids,"deviation"]
        deviation = np.linalg.norm(np.sqrt(c.features)-np.sqrt(matrix),axis=1)/np.sqrt(2)
        if not np.allclose(expected,deviation,atol=1e-10,rtol=0):
            raise ValueError("The thematic bootstrap draw differs from retained profile evidence.")
        x,d = distance_spaces(matrix,True)
        y, metrics = refit(c.row,x,d,"hellinger",42)
        if y is None:
            refits.append(dict(draw=draw,experiment_id=experiment,**metrics))
            continue
        result, *_ = agreement(c.ids,c.labels,c.ids,y)
        labels.append(y)
        refits.append(dict(draw=draw,experiment_id=experiment,**metrics,**result))
        author_fit.extend(dict(draw=draw,author_id=author,co_membership_jaccard=value)
                          for author,value in zip(c.ids,jaccard_members(c.labels,y)))
    table(comparison/"thematic_bootstrap_refits.csv",refits)
    table(comparison/"thematic_bootstrap_author_stability.csv",author_fit)
    save_arrays(comparison/"thematic_bootstrap_labels.npz",ids=c.ids,labels=np.asarray(labels))
    draws = pd.DataFrame(refits)
    judge = dict(experiment_id=experiment,representation=c.row["representation"],approach="C",algorithm=c.row["algorithm"],
                 perturbation="Author bootstrap",trials=len(draws),mean_ari=draws.ari.mean(),mean_ami=draws.ami.mean(),
                 silhouette_mean=draws.primary_silhouette.mean(),coverage_mean=draws.assigned_coverage.mean())
    thresholds = []
    existing = evidence.csv("Clustering/Robustness/refit_results.csv")
    c_rows = evidence.csv(f"Clustering/{c.source_stage}/experiment_results.csv")
    for n in (10,20):
        row = c_rows.loc[c_rows.representation.eq(c.row["representation"]) & c_rows.threshold.eq(n) &
                         c_rows.algorithm.eq("K-Means") & c_rows.requested_k.eq(12)].iloc[0].to_dict()
        target = assignment(ROOT/"Clustering"/c.source_stage,row)
        result, *_ = agreement(c.ids,c.labels,target["ids"],target["labels"])
        thresholds.append(dict(approach="Thematic authors",threshold=n,constraint="Fixed 12 groups",
                               silhouette=row["primary_silhouette"],clusters=row["clusters"],
                               singleton_clusters=row["singleton_clusters"],experiment_id=row["experiment_id"],**result))
        b_row = existing.loc[existing.experiment_id.eq(b.row["experiment_id"]) &
                             existing.perturbation.eq(f"Fixed threshold {n}")].iloc[0]
        thresholds.append(dict(approach="Direct authors",threshold=n,constraint="Fixed 3 groups",silhouette=b_row.primary_silhouette,
                               clusters=b_row.clusters,singleton_clusters=b_row.singleton_clusters,experiment_id=b_row.experiment_id,
                               common_observations=b_row.common_observations,ari=b_row.ari,ami=b_row.ami))
    table(comparison / "fixed_thresholds.csv",thresholds)
    table(FINAL/"Selection"/"stability.csv", pd.concat([base,pd.DataFrame([judge])],ignore_index=True))
    return pd.DataFrame(author_fit).groupby("author_id").co_membership_jaccard.mean()


def compare_authors(corpus, authors, models, direct, thematic, author_stability):
    b,c = models["B"],models["C"]
    aligned(b.ids,c.ids,"The selected author cohorts differ.")
    db,nb,names = direct
    dc,nc,_ = thematic
    root = FINAL/"Interpretation"/"Comparison"/"Tables"
    result, *_ = agreement(b.ids,b.labels,c.ids,c.labels)
    table(root/"agreement.csv",[dict(direct_experiment=b.row["experiment_id"],thematic_experiment=c.row["experiment_id"],
                                    overlap_at_5=mean_overlap(nb,nc),**result)])
    contingency = pd.crosstab(pd.Series(b.labels,name="direct_cluster"),pd.Series(c.labels,name="thematic_cluster"))
    table(root/"contingency.csv",contingency.reset_index())
    author_info = authors.index.set_index("author_id").loc[b.ids]
    selected_pairs = []
    for i,j in zip(*np.triu_indices(len(b.ids),1)):
        same_b, same_c = b.labels[i]==b.labels[j], c.labels[i]==c.labels[j]
        b_near = j in nb[i] or i in nb[j]
        c_near = j in nc[i] or i in nc[j]
        selected_pairs.append(dict(author_id_a=b.ids[i],author_id_b=b.ids[j],author_a=names[i],author_b=names[j],
                                   quote_support_a=author_info.quote_count.iloc[i],quote_support_b=author_info.quote_count.iloc[j],
                                   direct_cosine=float(db[i,j]),thematic_hellinger=float(dc[i,j]),
                                   same_direct_cluster=bool(same_b),same_thematic_cluster=bool(same_c),
                                   direct_top_five=bool(b_near),thematic_top_five=bool(c_near)))
    pairs = pd.DataFrame(selected_pairs)
    table(root/"author_pairs.csv",pairs)
    cases, used = [], set()
    eligible = pairs.loc[pairs.quote_support_a.ge(10)&pairs.quote_support_b.ge(10)].copy()
    conditions = [
        ("Agreement",eligible.same_direct_cluster&eligible.same_thematic_cluster,"both"),
        ("Agreement",eligible.same_direct_cluster&eligible.same_thematic_cluster,"both"),
        ("Direct only",eligible.same_direct_cluster&~eligible.same_thematic_cluster,"direct"),
        ("Thematic only",~eligible.same_direct_cluster&eligible.same_thematic_cluster,"thematic"),
    ]
    for kind, condition, metric in conditions:
        data = eligible.loc[condition].copy()
        data["rank_score"] = (data.direct_cosine+data.thematic_hellinger if metric=="both" else
                              data.direct_cosine-data.thematic_hellinger if metric=="direct" else
                              data.thematic_hellinger-data.direct_cosine)
        data = data.loc[~data.author_id_a.isin(used)&~data.author_id_b.isin(used)].sort_values(["rank_score","author_id_a","author_id_b"])
        if not data.empty:
            row = data.iloc[0].drop(labels="rank_score").to_dict()
            cases.append(dict(case=kind,**row))
            used.update([row["author_id_a"],row["author_id_b"]])
    for key, value in author_stability.sort_values().items():
        if key in used or author_info.at[key,"quote_count"]<5:
            continue
        i = pd.Index(c.ids).get_loc(key)
        j = nc[i,0]
        lo,hi = sorted([key,c.ids[j]])
        row = pairs.loc[pairs.author_id_a.eq(lo)&pairs.author_id_b.eq(hi)].iloc[0].to_dict()
        cases.append(dict(case="Bootstrap instability",**row,unstable_author=names[i],mean_comembership_jaccard=value))
        break
    table(root/"named_cases.csv",cases)
    if len(cases) != 5:
        raise ValueError("The final case study catalog requires five distinct comparisons.")
    quote_matrix = models["A"].features
    member_index = dict(zip(authors.ids,authors.members))
    examples = []
    for number, case in enumerate(cases,1):
        for author in (case["author_id_a"],case["author_id_b"]):
            position = pd.Index(c.ids).get_loc(author)
            themes = np.argsort(-c.features[position],kind="stable")[:3]
            focus = themes[0]
            members = member_index[author]
            group = members[models["A"].labels[members]==focus]
            vectors = quote_matrix[group]
            closest = np.lexsort((corpus.ids[group], -(vectors @ vectors.T).sum(axis=1)))[0]
            examples.append(dict(case_number=number,author_id=author,author=author_info.at[author,"author"],
                                 leading_themes=" | ".join(f"{LABELS[t][0]} ({c.features[position,t]:.1%})"
                                                           for t in themes if c.features[position,t]>0),
                                 **quote_fields(corpus.metadata, group[closest])))
    table(root/"named_case_quotes.csv",examples)


def story_inputs(evidence, corpus, authors, models, docs):
    root = FINAL/"Selection"/"StoryData"
    table(root/"author_counts.csv",authors.index)
    table(root/"author_thresholds.csv",evidence.csv("Clustering/author_threshold_summary.csv"))
    table(root/"lengths.csv",corpus.metadata.quotes[["canonical_quote_id","word_tokens"]])
    c = Counter(t for terms in corpus.metadata.tags for t in terms)
    table(root/"tag_counts.csv",[dict(tag=k,quotes=v) for k,v in c.most_common()])
    prep = evidence.csv("Preprocessing/preprocessing_summary.csv")
    table(root/"preprocessing.csv",prep)
    counts = []
    for stage, variants in (("Before stopword filtering",[corpus.inputs.corpus.tokens["p4"][i] for i in corpus.rows]),
                            ("After stopword filtering",docs)):
        counts.extend(dict(stage=stage,term=term,count=count) for term,count in Counter(t for row in variants for t in row).most_common(10))
    table(root/"stopwords.csv",counts)
    for name,file in (("histograms","PairwiseSimilarity/similarity_histograms.csv"),
                      ("similarity","similarity_summary.csv"),("retrieval","random_baseline_summary.csv")):
        frame=evidence.csv(f"RepresentationAnalysis/Step3/{file}")
        table(root/f"{name}.csv",frame.loc[frame.representation_id.isin(NAMES)])
    projection = pd.read_csv(corpus.step4["projection_coordinates.csv"])
    projection = projection.loc[projection.method.eq("UMAP")&projection.trial.eq("Baseline")]
    tags = ["love","books","death"]
    lookup = pd.DataFrame({"canonical_quote_id":corpus.ids}|{tag:[tag in v for v in corpus.metadata.tags] for tag in tags}|
                          {"character":[bool(v) for v in corpus.metadata.name_sets]})
    table(root/"quote_coordinates.csv",projection.merge(lookup,on="canonical_quote_id",validate="many_to_one"))
    for code,model in models.items():
        stage=f"Clustering/{model.source_stage}"
        results=evidence.csv(f"{stage}/experiment_results.csv")
        if code=="C":
            results=results.loc[results.representation.eq(model.row["representation"])]
        table(root/f"{code}_results.csv",results)
        if code!="A":
            coords=evidence.csv(f"{stage}/Interpretation/author_coordinates.csv",dtype={"author_id":str})
            table(root/f"{code}_coordinates.csv",coords.loc[coords.representation.eq(model.row["representation"])])


def analyze(evidence, corpus, authors, models):
    docs,bigrams=quote_documents(corpus)
    a,b,c=models.values()
    quote_analysis(corpus,a,docs,bigrams)
    print("Profiled all 30 quote clusters.",flush=True)
    names={i:name for i,(name,*_) in enumerate(LABELS)}
    d=author_tables(corpus,authors,b,docs,bigrams,names,a)
    t=author_tables(corpus,authors,c,docs,bigrams,names,a)
    author_stability=stability(evidence,corpus,authors,models)
    compare_authors(corpus,authors,models,d,t,author_stability)
    story_inputs(evidence,corpus,authors,models,docs)
    records=[]
    for key,model in models.items():
        r=model.row
        counts=np.unique(model.labels,return_counts=True)[1].tolist()
        complementary="jensen_shannon" if key=="C" else "euclidean"
        records.append(dict(approach=key,representation_code=r["representation"],representation_name=model.title,
                            algorithm=r["algorithm"],experiment_id=r["experiment_id"],hyperparameters=r["hyperparameters"],
                            fit_metric=r["fit_metric"],seed=int(r["seed"]),threshold=(0 if key=="A" else 5),
                            observations=len(model.ids),assigned=int((model.labels>=0).sum()),coverage=r["coverage"],
                            clusters=len(counts),cluster_sizes=json.dumps(counts),primary_metric="hellinger" if key=="C" else "cosine",
                            primary_silhouette=r["primary_silhouette"],complementary_metric=complementary,
                            complementary_silhouette=r[complementary+"_silhouette"],negative_share=r["negative_silhouette_share"],
                            largest_cluster_share=r["largest_share"],singletons=int(r["singleton_clusters"]),
                            assignment_sha256=r["assignment_sha256"],input_fingerprint=r["input_fingerprint"],
                            assignment_path=f"Clustering/{model.source_stage}/{r['assignment_path']}",rationale=RATIONALE[key]))
    table(FINAL/"Selection"/"final_selection.csv",records)
    real=evidence.csv("Clustering/QuoteLevel/Interpretation/observed_metadata_coherence.csv")
    null=evidence.csv("Clustering/QuoteLevel/Interpretation/matched_random_partitions.csv")
    table(FINAL/"Selection"/"quote_global_coherence.csv",real.loc[real.experiment_id.eq(a.row["experiment_id"])])
    table(FINAL/"Selection"/"quote_global_random_baseline.csv",null.loc[null.experiment_id.eq(a.row["experiment_id"])])
