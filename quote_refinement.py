"""Prepare the quote corpora and analyze their vocabulary and thematic tags."""

from collections import Counter
import itertools
from pathlib import Path
import re

import ftfy
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfTransformer
from wordcloud import WordCloud

from author import ENCODING_MARKERS, EDITORIAL_TAG, PROFILE_THRESHOLDS, WORD_PATTERN, normalize_tags, quote_key, save_figure


TAG_MAP = {"inspirational": "inspiration", "inspirational-quotes": "inspiration", "life-quotes": "life"}
NEGATIONS = {"no", "not", "never", "nor", "none", "nothing", "neither", "nobody", "nowhere", "without"}
CONTENT_STOPWORDS = ENGLISH_STOP_WORDS - NEGATIONS
SENTENCE_BREAK = re.compile(r"[.!?]+(?=\s|[\"”’)]|$)|[\r\n]+")
CONSISTENT_COLORS = ("#2D5191", "#137D79", "#B35328", "#8062A0")


def repair_encoding(value: str) -> str:
    # Repair reversible mojibake while the unmodified input remains available in quotes_raw.
    return ftfy.fix_encoding(value) if ENCODING_MARKERS.search(value) else value


def prepare_quotes(df: pd.DataFrame, output: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output.mkdir(parents=True, exist_ok=True)
    raw = df.reset_index(drop=True).copy()
    raw.insert(0, "quote_id", raw.index + 1)
    raw.to_json(output / "quotes_raw.jsonl", orient="records", lines=True, force_ascii=False)
    prepared = raw[["quote_id"]].copy()
    original = raw["quote"].astype("string").fillna("")
    original_author = raw["author"].astype("string").fillna("")
    repaired_quotes = original.map(repair_encoding)
    repaired_authors = original_author.map(repair_encoding)
    prepared["quote_text"] = repaired_quotes.str.strip().str.normalize("NFC")
    prepared["author"] = repaired_authors.str.rstrip(" ,").str.split().str.join(" ")
    prepared["author_key"] = prepared["author"].str.normalize("NFC").str.casefold()
    prepared["quote_key"] = prepared["quote_text"].map(quote_key)
    tags = raw["tags"].map(normalize_tags)
    prepared["tags_original"] = raw["tags"]
    prepared["tags_normalized"] = tags.map(lambda values: sorted({TAG_MAP.get(tag, tag) for tag in values
                                                                  if not EDITORIAL_TAG.search(tag)}))
    prepared["misattribution_flag"] = tags.map(lambda values: any("misattribut" in tag for tag in values))
    prepared["paraphrase_flag"] = tags.map(lambda values: any(tag.startswith("paraphras") for tag in values))
    prepared["source_tag_flag"] = tags.map(lambda values: any(
        EDITORIAL_TAG.search(tag) and "misattribut" not in tag and not tag.startswith("paraphras") for tag in values
    ))
    prepared["quote_encoding_repaired"] = repaired_quotes.ne(original)
    prepared["author_encoding_repaired"] = repaired_authors.ne(original_author)
    prepared["unresolved_quote_encoding"] = prepared["quote_text"].str.contains(ENCODING_MARKERS)
    prepared["unresolved_author_encoding"] = prepared["author"].str.contains(ENCODING_MARKERS)
    has_words = prepared["quote_text"].str.contains(WORD_PATTERN)
    prepared["usable_quote"] = has_words & ~prepared["unresolved_quote_encoding"]

    valid = prepared.loc[prepared["usable_quote"]].copy()
    attributions = valid.loc[valid["author_key"].ne("")].groupby("quote_key")["author_key"].nunique()
    valid["conflicting_authors"] = valid["quote_key"].map(attributions).gt(1)
    prepared["conflicting_authors"] = prepared["quote_id"].isin(valid.loc[valid["conflicting_authors"], "quote_id"])
    valid["canonical_quote_id"] = valid.groupby("quote_key")["quote_id"].transform("min")
    prepared["canonical_quote_id"] = prepared["quote_id"].map(valid.set_index("quote_id")["canonical_quote_id"]).astype("Int64")
    group_tags = valid.groupby("canonical_quote_id")["tags_normalized"].agg(
        lambda lists: sorted(set(itertools.chain.from_iterable(lists)))
    )
    clean = valid.drop_duplicates("canonical_quote_id").copy()
    clean["tags_normalized"] = clean["canonical_quote_id"].map(group_tags)
    clean.to_json(output / "quotes_clean.jsonl", orient="records", lines=True, force_ascii=False)

    named = valid["author_key"].ne("") & ~valid["unresolved_author_encoding"]
    usable_attribution = named & ~valid["conflicting_authors"] & ~valid["misattribution_flag"]
    all_counts = valid.loc[named].groupby("author_key")["quote_key"].nunique()
    with_paraphrases = valid.loc[usable_attribution].groupby("author_key")["quote_key"].nunique()
    candidates = valid.loc[usable_attribution & ~valid["paraphrase_flag"]].drop_duplicates(["author_key", "quote_key"])
    counts = candidates.groupby("author_key")["quote_key"].size()
    authors = candidates.assign(author_quote_count=candidates["author_key"].map(counts))
    authors = authors.loc[authors["author_quote_count"].ge(5)].copy()
    authors.to_json(output / "quotes_authors.jsonl", orient="records", lines=True, force_ascii=False)
    coverage = pd.DataFrame({"minimum_quotes": PROFILE_THRESHOLDS,
                             "labeled_authors": [all_counts.ge(n).sum() for n in PROFILE_THRESHOLDS],
                             "including_flagged_paraphrases": [with_paraphrases.ge(n).sum() for n in PROFILE_THRESHOLDS],
                             "primary_authors": [counts.ge(n).sum() for n in PROFILE_THRESHOLDS]})
    coverage.to_csv(output / "prepared_author_coverage.csv", index=False)
    prepared.drop(columns=["quote_text", "quote_key", "tags_original", "tags_normalized"]).to_csv(
        output / "quote_preparation_audit.csv", index=False
    )
    pd.Series(TAG_MAP, name="normalized_tag").to_csv(output / "tag_mapping.csv", index_label="original_tag")
    return clean, authors, coverage


def normalized_word(token: str) -> str:
    return token.casefold().replace("’", "'")


def preprocessing_tokens(texts: pd.Series) -> dict[str, list[list[str]]]:
    from nltk import pos_tag_sents
    from nltk.stem import WordNetLemmatizer

    minimal = texts.map(WORD_PATTERN.findall).tolist()
    lowercase = [[normalized_word(word) for word in words] for words in minimal]
    content = [[word for word in words if word not in CONTENT_STOPWORDS] for words in lowercase]
    lemmatizer = WordNetLemmatizer()
    wordnet_pos = {"J": "a", "N": "n", "R": "r", "V": "v"}
    lemmatized = []
    for sentence in pos_tag_sents(lowercase):
        lemmatized.append([lemmatizer.lemmatize(word, wordnet_pos[tag[0]]) if tag[0] in wordnet_pos else word
                           for word, tag in sentence if word not in CONTENT_STOPWORDS])
    return {"P0 Minimal": minimal, "P1 Lowercase": lowercase, "P2 Content": content, "P3 Lemmatized": lemmatized}


def vocabulary_and_sparsity(pipelines: dict, output: Path) -> None:
    rows = []
    for name, token_lists in pipelines.items():
        counts = [Counter(document) for document in token_lists]
        matrix = DictVectorizer(dtype=np.float32).fit_transform(counts)
        totals = np.asarray(matrix.sum(axis=0)).ravel()
        rows.append((name, matrix.shape[1], int(totals.sum()), totals.sum() / len(counts),
                     sum(not document for document in counts), int((totals == 1).sum()),
                     matrix.nnz / len(counts), matrix.nnz / max(1, np.prod(matrix.shape))))
    stats = pd.DataFrame(rows, columns=["pipeline", "vocabulary_size", "total_tokens", "mean_tokens_per_quote",
                                      "empty_quotes", "hapax_legomena", "mean_nonzero_features", "density"])
    stats["sparsity"] = 1 - stats["density"]
    stats.to_csv(output / "quote_preprocessing_statistics.csv", index=False, float_format="%.7f")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), layout="constrained")
    for ax, measure, title in zip(axes, ("vocabulary_size", "mean_nonzero_features", "density"),
                                  ("Vocabulary size", "Mean nonzero features per quote", "Unigram matrix density")):
        ax.bar(stats["pipeline"].str[:2], stats[measure], color=CONSISTENT_COLORS)
        ax.set(title=title, xlabel="Preprocessing pipeline")
    axes[2].yaxis.set_major_formatter(lambda value, _: f"{100 * value:.2f}%")
    save_figure(fig, output, "09_vocabulary_and_sparsity")


def ngram_analysis(texts: pd.Series, output: Path) -> None:
    counters = {(variant, n): Counter() for variant in ("All words", "Content words") for n in (1, 2)}
    for quote in texts:
        for sentence in SENTENCE_BREAK.split(quote):
            words = [normalized_word(token) for token in WORD_PATTERN.findall(sentence)]
            for n in (1, 2):
                terms = list(zip(*(words[offset:] for offset in range(n))))
                counters["All words", n].update(" ".join(term) for term in terms)
                counters["Content words", n].update(" ".join(term) for term in terms
                                                     if CONTENT_STOPWORDS.isdisjoint(term))
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
    rows = []
    for ax, ((variant, n), counter) in zip(axes.ravel(), counters.items()):
        top = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
        rows.extend((variant, n, term, count) for term, count in top)
        top = top[:12][::-1]
        ax.barh([term for term, _ in top], [count for _, count in top], color=CONSISTENT_COLORS[n - 1])
        ax.set(title=f"{variant} · {'Unigrams' if n == 1 else 'Bigrams'}", xlabel="Occurrences")
    pd.DataFrame(rows, columns=["variant", "ngram_size", "term", "count"]).to_csv(output / "quote_ngrams.csv", index=False)
    save_figure(fig, output, "08_top_unigrams_and_bigrams")


def rank_and_growth(documents: list[list[str]], output: Path) -> None:
    rng = np.random.default_rng(42)
    frequencies = np.asarray(sorted(Counter(itertools.chain.from_iterable(documents)).values(), reverse=True))
    ranks = np.arange(1, len(frequencies) + 1)
    total = int(frequencies.sum())
    steps = np.unique(np.geomspace(1, total, min(220, total)).astype(int))
    growth = []
    for _ in range(20):
        words = itertools.chain.from_iterable(documents[i] for i in rng.permutation(len(documents)))
        seen = set()
        track = []
        cursor = 0
        for n, word in enumerate(words, 1):
            seen.add(word)
            if n == steps[cursor]:
                track.append(len(seen))
                cursor += 1
                if cursor == len(steps):
                    break
        growth.append(track)
    mean = np.mean(growth, axis=0)
    low, high = np.quantile(growth, [0.1, 0.9], axis=0)
    fitting = steps >= 100
    fit = np.polyfit(np.log(steps[fitting]), np.log(mean[fitting]), 1) if fitting.sum() >= 2 else None
    pd.DataFrame({"rank": ranks, "frequency": frequencies}).to_csv(output / "zipf_rank_frequency.csv", index=False)
    pd.DataFrame({"tokens": steps, "mean_types": mean, "p10_types": low, "p90_types": high}).to_csv(
        output / "heaps_vocabulary_growth.csv", index=False, float_format="%.3f"
    )
    fig, (ax, second) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    ax.loglog(ranks, frequencies, color=CONSISTENT_COLORS[0])
    ax.set(title="Zipf rank–frequency curve", xlabel="Word rank", ylabel="Occurrences")
    second.loglog(steps, mean, color=CONSISTENT_COLORS[1], label="Mean of 20 document orders")
    second.fill_between(steps, low, high, color=CONSISTENT_COLORS[1], alpha=0.2, label="10th–90th percentiles")
    if fit is not None:
        beta, intercept = fit
        second.plot(steps[fitting], np.exp(intercept) * steps[fitting] ** beta, "--", color="#18283C",
                    label=f"Heaps exponent = {beta:.2f} (100+ tokens)")
    second.set(title="Heaps vocabulary growth", xlabel="Word tokens observed", ylabel="Distinct word types")
    second.legend(frameon=False, fontsize=8)
    save_figure(fig, output, "10_zipf_and_heaps")


def tag_jaccard(tags: pd.Series, output: Path) -> None:
    by_tag = tags.explode().dropna().rename("tag").reset_index()
    indicator = pd.crosstab(by_tag.iloc[:, 0], by_tag["tag"]).gt(0).astype(int)
    top = indicator.sum().sort_values(ascending=False).head(15).index
    indicator = indicator[top]
    counts = indicator.T @ indicator
    marginals = np.diag(counts)
    union = marginals[:, None] + marginals - counts.to_numpy()
    similarity = pd.DataFrame(counts.to_numpy() / union, index=top, columns=top)
    counts.to_csv(output / "normalized_tag_cooccurrences.csv")
    similarity.to_csv(output / "normalized_tag_jaccard.csv", float_format="%.5f")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.6), layout="constrained")
    for ax, frame, title, legend in zip(axes, (counts, similarity), ("Co-occurrence counts", "Jaccard similarity"),
                                        ("Quotes with both tags", "Share of union")):
        if len(top):
            values = frame.to_numpy(dtype=float, copy=True)
            np.fill_diagonal(values, np.nan)
            max_value = max(0.05, float(np.nan_to_num(values).max()))
            image = ax.imshow(values, cmap="Blues", vmin=0, vmax=max_value)
            ax.set_xticks(range(len(top)), top, rotation=50, ha="right")
            ax.set_yticks(range(len(top)), top)
            fig.colorbar(image, ax=ax, label=legend, shrink=0.8)
        ax.set_title(title)
    fig.suptitle("Associations among normalized tags")
    save_figure(fig, output, "11_normalized_tag_jaccard")


def word_clouds(documents: list[list[str]], authors: pd.DataFrame, output: Path) -> None:
    counts = [Counter(document) for document in documents]
    vectorizer = DictVectorizer(dtype=np.float32)
    matrix = vectorizer.fit_transform(counts)
    terms = vectorizer.get_feature_names_out()
    tfidf = TfidfTransformer().fit_transform(matrix)
    frequency = dict(zip(terms, np.asarray(matrix.sum(axis=0)).ravel()))
    weights = dict(zip(terms, np.asarray(tfidf.mean(axis=0)).ravel()))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
    for ax, values, title in zip(axes, (frequency, weights), ("Corpus word frequency", "Mean TF-IDF per quote")):
        if values:
            cloud = WordCloud(width=1000, height=630, background_color="white", colormap="viridis", random_state=42)
            ax.imshow(cloud.generate_from_frequencies(values), interpolation="bilinear")
        ax.set_title(title)
        ax.set_axis_off()
    save_figure(fig, output, "12_quote_word_clouds")

    top = authors["author_key"].value_counts().head(4)
    if top.empty:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, (key, size) in zip(axes.ravel(), top.items()):
        group = authors.loc[authors["author_key"].eq(key)]
        tokens = [normalized_word(word) for quote in group["quote_text"] for word in WORD_PATTERN.findall(quote)]
        frequency = Counter(word for word in tokens if word not in CONTENT_STOPWORDS)
        if frequency:
            cloud = WordCloud(width=900, height=520, background_color="white", colormap="viridis", random_state=42)
            ax.imshow(cloud.generate_from_frequencies(frequency), interpolation="bilinear")
        ax.set_title(f"{group['author'].mode().iloc[0]} (n={size})")
    save_figure(fig, output, "13_selected_author_word_clouds")


def refine_quotes(df: pd.DataFrame, eda: Path, prepared_dir: Path) -> tuple[pd.DataFrame, dict]:
    clean, authors, coverage = prepare_quotes(df, prepared_dir)
    if clean.empty:
        raise ValueError("No usable quotes remain after preparation.")
    tokens = preprocessing_tokens(clean["quote_text"])
    ngram_analysis(clean["quote_text"], eda)
    vocabulary_and_sparsity(tokens, eda)
    rank_and_growth(tokens["P1 Lowercase"], eda)
    tag_jaccard(clean["tags_normalized"], eda)
    word_clouds(tokens["P2 Content"], authors, eda)
    chosen = coverage.set_index("minimum_quotes")["primary_authors"]
    (eda / "refinement_notes.md").write_text(
        "# Quote EDA refinement\n\n"
        f"The preparation starts from {len(df):,} source rows. `quotes_clean.jsonl` contains {len(clean):,} "
        "distinct usable quotes across all authors. Reversible mojibake is repaired on flagged fields "
        "with ftfy. Rows with unresolved quote encoding or no word tokens are retained in the raw export and audit. "
        "The clean export uses the first quote per normalized key and combines screened tags from matching rows.\n\n"
        f"`quotes_authors.jsonl` contains {len(authors):,} quotes across {chosen.loc[5]:,} authors with five or more "
        f"usable distinct quotes. Thresholds of ten and twenty give {chosen.loc[10]:,} and {chosen.loc[20]:,} authors. "
        "Profiles exclude flagged misattributions, unresolved author encoding, conflicting attributions, and "
        "paraphrases. The coverage table also shows the effect of including paraphrases. Source-only tags "
        "are omitted from thematic metadata and the quote remains eligible. Original rows and tags are preserved.\n\n"
        "Jaccard divides the number of quotes shared by a tag pair by the number with either tag. "
        "The explicit mapping merges three closely related forms of inspiration and maps life-quotes to life. "
        "Tags serve as metadata for later interpretation.\n\n"
        "P0 preserves case. P1 folds case. P2 removes English stopwords while keeping common negations. "
        "P3 adds POS-aware WordNet lemmatization. All four pipelines share the same Unicode word rules. "
        "Content bigrams require two consecutive retained tokens from the same approximate sentence. "
        "The TF-IDF cloud uses mean L2-normalized TF-IDF across quotes. Zipf and Heaps use lowercased "
        "tokens with stopwords. The Heaps curve summarizes 20 seeded shuffles of document order.\n",
        encoding="utf-8",
    )
    return clean, tokens
