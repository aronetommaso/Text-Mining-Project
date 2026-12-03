"""Compare lexical preprocessing on the prepared English Quotes corpora."""

import argparse
from collections import Counter, defaultdict
from itertools import chain
import json
from pathlib import Path

import numpy as np
import pandas as pd
from nltk import pos_tag_sents
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, SnowballStemmer, WordNetLemmatizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfTransformer
from wordcloud import WordCloud

from author import BLUE, TEAL, WORD_PATTERN, save_figure
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
from nltk_resources import require_nltk_resources
from quote_refinement import NEGATIONS, SENTENCE_BREAK, normalized_word, preprocessing_tokens


ROOT = Path(__file__).resolve().parent
AUTHOR_OUTPUT = ROOT / "output" / "Authors"
QUOTE_ID = "canonical_quote_id"
SELECTED_AUTHORS = ("Cassandra Clare", "J.K. Rowling", "Oscar Wilde", "John Green")
PROTECTED_THEMES = {"life", "love", "death", "people", "world"}
PROTECTED_NEGATIONS = NEGATIONS | {"cannot", "ain't", "barely", "hardly", "scarcely", "rarely", "seldom"}
PROTECTED_WORDS = PROTECTED_NEGATIONS | PROTECTED_THEMES
APOSTROPHES = str.maketrans({"‘": "'", "’": "'", "ʼ": "'", "＇": "'"})
EXPLICIT_EXPANSIONS = {
    "can't": ("can", "not"), "cannot": ("can", "not"), "won't": ("will", "not"),
    "shan't": ("shall", "not"), "let's": ("let", "us"), "y'all": ("you", "all"),
}
AUXILIARY_SUFFIXES = {"'m": "am", "'re": "are", "'ve": "have", "'ll": "will"}
NEGATIVE_BASES = {"am", "are", "could", "dare", "did", "do", "does", "had", "has", "have", "is", "might",
                  "must", "need", "ought", "should", "was", "were", "would"}
PROPER_TAGS = {"NNP", "NNPS"}
WORDNET_POS = {"J": "a", "N": "n", "R": "r", "V": "v"}
DOMAIN_TRIAL = {
    "said": "Past-tense speech verb frequently used to attribute dialogue.",
    "say": "Speech verb that can mark dialogue or express a substantive claim.",
    "asked": "Past-tense question attribution that can also describe substantive requests.",
    "told": "Past-tense speech attribution that can also convey instructed action.",
    "replied": "Past-tense response verb commonly used in dialogue attribution.",
}
OTHER_DIALOGUE_TERMS = {"says", "saying", "ask", "asking", "tell", "tells", "telling", "reply", "whispered", "muttered"}
FICTIONAL_NAME_FORMS = ("Clary", "Jace", "Harry", "Hermione", "Dumbledore", "Gandalf", "Katniss", "Tessa")
EXAMPLE_IDS = {
    1011: "Short quotation", 1051: "Short quotation and negative contraction", 20: "Cannot and explicit negation",
    74: "Multiple negative contractions", 99: "Dialogue and fictional names", 101: "Spoken first-person contractions",
    160: "Fictional names and dialogue", 32: "Named character in direct address", 350: "Philosophical quotation",
    649: "Philosophical quotation and morphology", 1879: "Long literary passage", 2419: "Longest quotation by baseline tokens",
}
PIPELINE_LABELS = {
    "p0": "P0 Minimal (legacy)", "p1": "P1 Lowercase (legacy)", "p2": "P2 Content (legacy)",
    "p3": "P3 Lemmatized (legacy)", "p4": "P4 Contraction normalization", "p5": "P5 NLTK stopwords",
    "p6": "P6 scikit-learn stopwords", "p7": "P7 NLTK + custom trial",
    "p8": "P8 Porter stemming", "p9": "P9 Snowball stemming", "p10": "P10 POS-aware WordNet",
}
ORANGE = "#B4532A"
PURPLE = "#76569A"


def load_prepared(prepared: Path, row_index: Path) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Use canonical IDs to align both prepared corpora with the existing matrix order."""
    clean = pd.read_json(prepared / "quotes_clean.jsonl", lines=True)
    authors = pd.read_json(prepared / "quotes_authors.jsonl", lines=True)
    if clean.empty or clean[QUOTE_ID].isna().any() or not clean[QUOTE_ID].is_unique:
        raise ValueError("The cleaned corpus needs a unique canonical ID for each quote.")
    if authors[QUOTE_ID].isna().any() or not set(authors[QUOTE_ID]).issubset(clean[QUOTE_ID]):
        raise ValueError("The screened author corpus contains canonical IDs absent from the cleaned corpus.")

    source = "The row order follows `quotes_clean.jsonl` because no existing representation index was present."
    if row_index.is_file():
        index = pd.read_csv(row_index)
        if not index[QUOTE_ID].is_unique or set(index[QUOTE_ID]) != set(clean[QUOTE_ID]):
            raise ValueError(f"Canonical IDs in {row_index} do not match the cleaned corpus.")
        clean = clean.set_index(QUOTE_ID, drop=False).loc[index[QUOTE_ID]].reset_index(drop=True)
        if "quote_id" in index and not clean["quote_id"].eq(index["quote_id"]).all():
            raise ValueError(f"Quote IDs in {row_index} do not match the cleaned corpus.")
        source = f"The row order matches the existing representation index `{row_index.name}` by canonical ID."
    return clean, authors, source


def load_domain_stopwords(path: Path | None) -> dict[str, str]:
    if path is None:
        return DOMAIN_TRIAL.copy()
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"term", "reason"}.issubset(table.columns):
        raise ValueError("The custom stopword CSV needs term and reason columns.")
    terms = table["term"].str.strip().map(normalized_word)
    reasons = table["reason"].str.strip()
    invalid = ~terms.map(lambda term: bool(WORD_PATTERN.fullmatch(term))) | reasons.eq("") | terms.duplicated()
    if invalid.any():
        raise ValueError("Provide one unique lexical token and a reason per custom stopword.")
    protected = set(terms).intersection(PROTECTED_WORDS) | {term for term in terms if term.endswith("n't")}
    if protected:
        raise ValueError(f"Protected words cannot be added to the custom trial ({', '.join(sorted(protected))}).")
    return dict(zip(terms, reasons))


def contraction_parts(word: str) -> tuple[str, ...]:
    """Expand high-confidence cases, leaving ambiguous suffixes in their original token."""
    if word in EXPLICIT_EXPANSIONS:
        return EXPLICIT_EXPANSIONS[word]
    if word.endswith("n't") and word[:-3] in NEGATIVE_BASES:
        return word[:-3], "not"
    base, apostrophe, suffix = word.rpartition("'")
    if base and apostrophe + suffix in AUXILIARY_SUFFIXES:
        return (*contraction_parts(base), AUXILIARY_SUFFIXES[apostrophe + suffix])
    return (word,)


def normalize_quote_sentences(texts: pd.Series) -> tuple[list[list[list[str]]], pd.DataFrame]:
    """Apply case-preserving expansions for POS tagging and count observed surface forms."""
    documents = []
    frequency, document_frequency = Counter(), Counter()
    for text in texts:
        sentences = []
        observed = set()
        for segment in SENTENCE_BREAK.split(text):
            expanded = []
            for surface in WORD_PATTERN.findall(segment.translate(APOSTROPHES)):
                word = surface.casefold()
                parts = contraction_parts(word)
                if "'" in word or word == "cannot":
                    frequency[word] += 1
                    observed.add(word)
                if parts == (word,):
                    expanded.append(surface)
                elif surface.isupper():
                    expanded.extend(part.upper() for part in parts)
                else:
                    first = parts[0].capitalize() if surface[0].isupper() else parts[0]
                    expanded.extend((first, *parts[1:]))
            if expanded:
                sentences.append(expanded)
        document_frequency.update(observed)
        documents.append(sentences)

    rows = []
    for term, count in sorted(frequency.items(), key=lambda item: (-item[1], item[0])):
        parts = contraction_parts(term)
        if parts != (term,):
            action = "Expanded"
        elif term.endswith(("'s", "'d", "n't")):
            action = "Ambiguous form retained"
        else:
            action = "Other apostrophe form retained"
        rows.append((term, " ".join(parts), action, count, document_frequency[term]))
    table = pd.DataFrame(rows, columns=["original_form", "normalized_form", "action", "term_frequency", "document_frequency"])
    return documents, table


def lexical_variants(texts: pd.Series, nltk_stopwords: set[str], sklearn_stopwords: set[str], custom: set[str]):
    legacy = preprocessing_tokens(texts)
    variants = {f"p{i}": documents for i, documents in enumerate(legacy.values())}
    sentences, contractions = normalize_quote_sentences(texts)
    tagged_sentences = iter(pos_tag_sents(list(chain.from_iterable(sentences))))
    tagged = [list(chain.from_iterable(next(tagged_sentences) for _ in doc)) for doc in sentences]
    variants["p4"] = [[normalized_word(word) for word in chain.from_iterable(doc)] for doc in sentences]
    filter_sets = {"p5": nltk_stopwords, "p6": sklearn_stopwords, "p7": nltk_stopwords | custom}
    positions = {key: [[i for i, word in enumerate(doc) if word not in excluded] for doc in variants["p4"]]
                 for key, excluded in filter_sets.items()}
    for key, kept in positions.items():
        variants[key] = [[doc[i] for i in indexes] for doc, indexes in zip(variants["p4"], kept)]

    porter, snowball, wordnet = PorterStemmer(), SnowballStemmer("english"), WordNetLemmatizer()
    morphology = Counter()
    for key in ("p8", "p9", "p10"):
        variants[key] = []
    for words, tags, kept in zip(variants["p4"], tagged, positions["p5"]):
        porter_words, snowball_words, lemmas = [], [], []
        for i in kept:
            word, tag = words[i], tags[i][1]
            stem_porter = stem_snowball = lemma = word
            if word.isalpha() and tag not in PROPER_TAGS and word not in PROTECTED_NEGATIONS:
                stem_porter = porter.stem(word)
                stem_snowball = snowball.stem(word)
                if tag[0] in WORDNET_POS:
                    lemma = wordnet.lemmatize(word, WORDNET_POS[tag[0]])
            porter_words.append(stem_porter)
            snowball_words.append(stem_snowball)
            lemmas.append(lemma)
            if (stem_porter, stem_snowball, lemma) != (word, word, word):
                morphology[word, tag, stem_porter, stem_snowball, lemma] += 1
        for key, tokens in zip(("p8", "p9", "p10"), (porter_words, snowball_words, lemmas)):
            variants[key].append(tokens)
    lengths = [[len(sentence) for sentence in doc] for doc in sentences]
    return variants, tagged, positions, lengths, contractions, morphology


def ranked(counter: Counter) -> list[tuple[str, int]]:
    return sorted(counter.items(), key=lambda item: (-item[1], item[0]))


def summarize_variants(variants: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Counter]]:
    counts = {key: Counter(chain.from_iterable(documents)) for key, documents in variants.items()}
    lengths = pd.DataFrame({key: list(map(len, documents)) for key, documents in variants.items()})
    base_vocab = len(counts["p0"])
    baseline_total = int(lengths["p0"].sum())
    contraction_total = int(lengths["p4"].sum())
    rows = []
    for key, frequencies in counts.items():
        size = lengths[key]
        rows.append({
            "variant_id": key, "variant": PIPELINE_LABELS[key], "quotes": len(size), "total_tokens": int(size.sum()),
            "vocabulary_size": len(frequencies), "vocabulary_reduction_pct_vs_p0": 100 * (1 - len(frequencies) / base_vocab),
            "token_retention_pct_vs_p0": 100 * size.sum() / baseline_total,
            "token_retention_pct_vs_p4": 100 * size.sum() / contraction_total,
            "mean_tokens_per_quote": size.mean(), "median_tokens_per_quote": size.median(),
            "empty_quotes": int(size.eq(0).sum()), "hapax_legomena": sum(count == 1 for count in frequencies.values()),
            "top_terms": "; ".join(f"{word} ({count})" for word, count in ranked(frequencies)[:10]),
        })
    return pd.DataFrame(rows).set_index("variant_id"), lengths, counts


def author_groups(clean: pd.DataFrame, authors: pd.DataFrame) -> dict[str, tuple[str, list[int]]]:
    row_by_id = pd.Series(np.arange(len(clean)), index=clean[QUOTE_ID])
    groups = {}
    for key, group in authors.groupby("author_key", sort=True):
        groups[key] = group["author"].mode().iat[0], row_by_id.loc[group[QUOTE_ID].drop_duplicates()].tolist()
    return groups


def term_audit(documents: list[list[str]], groups: dict, output: Path) -> pd.DataFrame:
    counts = Counter(chain.from_iterable(documents))
    document_freq = Counter(chain.from_iterable(set(doc) for doc in documents))
    author_count, by_top_author, within_screened = Counter(), Counter(), Counter()
    rows = []
    for key, (name, positions) in groups.items():
        sample = [documents[i] for i in positions]
        frequency = Counter(chain.from_iterable(sample))
        local_df = Counter(chain.from_iterable(set(doc) for doc in sample))
        author_count.update(frequency.keys())
        within_screened.update(frequency)
        total = sum(frequency.values())
        for term, count in sorted(frequency.items()):
            rows.append((term, key, name, len(sample), total, count, local_df[term],
                         local_df[term] / len(sample), 1000 * count / total))
            by_top_author[term] = max(by_top_author[term], count)
    pd.DataFrame(rows, columns=["term", "author_key", "author", "author_quotes", "author_tokens", "term_frequency",
                               "document_frequency", "relative_document_frequency", "occurrences_per_1000_tokens"]).to_csv(
        output / "author_term_distribution.csv", index=False, float_format="%.7f"
    )
    return pd.DataFrame([
        (term, count, document_freq[term], document_freq[term] / len(documents), author_count[term],
         author_count[term] / max(1, len(groups)), within_screened[term],
         by_top_author[term] / within_screened[term] if within_screened[term] else np.nan)
        for term, count in ranked(counts)
    ], columns=["term", "term_frequency", "document_frequency", "relative_document_frequency", "screened_authors_with_term",
                "screened_author_fraction", "term_frequency_in_screened_quotes", "largest_screened_author_share"]).set_index("term")


def stopword_audit(terms: pd.DataFrame, nltk_raw: set[str], nltk_effective: set[str], sklearn_effective: set[str],
                   custom: dict[str, str], output: Path) -> pd.DataFrame:
    listed = sorted(nltk_raw | ENGLISH_STOP_WORDS | PROTECTED_WORDS)
    membership = pd.DataFrame(index=pd.Index(listed, name="term"))
    membership["in_nltk"] = membership.index.isin(nltk_raw)
    membership["in_sklearn"] = membership.index.isin(ENGLISH_STOP_WORDS)
    membership["removed_by_nltk_variant"] = membership.index.isin(nltk_effective)
    membership["removed_by_sklearn_variant"] = membership.index.isin(sklearn_effective)
    membership["protected_negation"] = membership.index.isin(PROTECTED_NEGATIONS)
    membership["protected_theme"] = membership.index.isin(PROTECTED_THEMES)
    frequency_columns = ["term_frequency", "document_frequency"]
    membership = membership.join(terms[frequency_columns])
    membership[frequency_columns] = membership[frequency_columns].fillna(0).astype(int)
    membership.to_csv(output / "stopword_comparison.csv")

    broad = terms.loc[terms["relative_document_frequency"].ge(.01) & terms["screened_author_fraction"].ge(.20)]
    broad = broad.loc[~broad.index.isin(nltk_effective | sklearn_effective | PROTECTED_WORDS)]
    candidates = set(broad.index) | set(custom) | set(DOMAIN_TRIAL) | OTHER_DIALOGUE_TERMS | PROTECTED_THEMES
    rows = []
    for term in sorted(candidates):
        if term in custom:
            status, reason = "Custom trial", custom[term]
        elif term in PROTECTED_THEMES:
            status, reason = "Protected theme", "Frequent substantive theme retained in the new variants."
        elif term in DOMAIN_TRIAL:
            status, reason = "Dialogue candidate", DOMAIN_TRIAL[term]
        elif term in OTHER_DIALOGUE_TERMS:
            status, reason = "Dialogue candidate", "Related speech or dialogue form for manual review."
        else:
            status, reason = "Broadly distributed term", "Occurs in at least 1% of quotes and 20% of screened authors."
        rows.append((term, status, reason, term in custom and term not in nltk_effective))
    table = pd.DataFrame(rows, columns=["term", "status", "reason", "added_to_p7_filter"]).set_index("term").join(terms)
    table = table.sort_values(["status", "document_frequency", "term"], ascending=[True, False, True])
    frequency_columns = ["term_frequency", "document_frequency", "screened_authors_with_term", "term_frequency_in_screened_quotes"]
    table[frequency_columns] = table[frequency_columns].fillna(0).astype(int)
    table.to_csv(output / "candidate_stopwords.csv", float_format="%.7f")
    return table


def proper_name_audit(clean: pd.DataFrame, tagged: list[list[tuple[str, str]]], groups: dict, output: Path) -> pd.DataFrame:
    proper_counts, proper_df = Counter(), Counter()
    proper_surfaces = defaultdict(Counter)
    for words in tagged:
        names = set()
        for surface, tag in words:
            word = normalized_word(surface)
            if tag in PROPER_TAGS:
                names.add(word)
                proper_counts[word] += 1
                proper_surfaces[word][surface] += 1
        proper_df.update(names)
    rows = [(term, ranked(proper_surfaces[term])[0][0], count, proper_df[term]) for term, count in ranked(proper_counts)]
    pd.DataFrame(rows, columns=["term", "most_frequent_proper_surface", "estimated_proper_noun_mentions",
                                "quotes_with_proper_noun_tag"]).to_csv(output / "proper_noun_statistics.csv", index=False)

    names = []
    for surface in FICTIONAL_NAME_FORMS:
        occurrences = [sum(word == surface for word, _ in doc) for doc in tagged]
        quote_positions = [i for i, count in enumerate(occurrences) if count]
        screened_mentions = Counter({name: sum(occurrences[i] for i in rows) for name, rows in groups.values()})
        most_frequent = ranked(+screened_mentions)
        names.append({
            "surface_form": surface, "case_sensitive_mentions": sum(occurrences), "quotes_with_form": len(quote_positions),
            "estimated_proper_noun_mentions": proper_surfaces[normalized_word(surface)][surface],
            "screened_authors_with_form": len(most_frequent),
            "most_frequent_screened_author": most_frequent[0][0] if most_frequent else "",
            "largest_screened_author_share": most_frequent[0][1] / sum(screened_mentions.values()) if most_frequent else np.nan,
            "example_canonical_quote_ids": " ".join(str(clean[QUOTE_ID].iat[i]) for i in quote_positions[:5]),
        })
    examples = pd.DataFrame(names)
    examples.to_csv(output / "fictional_name_examples.csv", index=False, float_format="%.5f")
    return examples


def export_tokens(clean: pd.DataFrame, variants: dict, positions: dict, sentences: list, output: Path) -> None:
    rows = clean[["quote_id", QUOTE_ID]].copy()
    rows.insert(0, "representation_row", np.arange(len(clean)))
    rows.to_csv(output / "preprocessing_row_index.csv", index=False)
    with (output / "preprocessing_variants.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for i, row in enumerate(rows.to_dict(orient="records")):
            row["tokens"] = {key: documents[i] for key, documents in variants.items()}
            row["p4_sentence_lengths"] = sentences[i]
            row["retained_p4_positions"] = {key: docs[i] for key, docs in positions.items()}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    examples = clean[["quote_id", QUOTE_ID, "author", "quote_text"]].copy()
    examples["selection_reason"] = examples[QUOTE_ID].map(EXAMPLE_IDS)
    examples = examples.loc[examples["selection_reason"].notna()].copy()
    example_order = {quote_id: i for i, quote_id in enumerate(EXAMPLE_IDS)}
    examples = examples.sort_values(QUOTE_ID, key=lambda ids: ids.map(example_order))
    for key, docs in variants.items():
        examples[key] = [" ".join(docs[i]) for i in examples.index]
    examples.to_csv(output / "preprocessing_examples.csv", index=False)


def plot_variant_summaries(summary: pd.DataFrame, lengths: pd.DataFrame, counts: dict, terms: pd.DataFrame,
                           variants: dict, output: Path) -> dict[str, int]:
    labels = summary.index.str.upper()
    colors = ["#738398"] * 4 + [BLUE] + [TEAL] * 2 + [ORANGE] + [PURPLE] * 3
    measures = (
        ("vocabulary_size", "Vocabulary size by variant", "Distinct terms", "01_vocabulary_size"),
        ("token_retention_pct_vs_p0", "Token retention by variant", "Tokens relative to P0", "02_token_retention"),
        ("empty_quotes", "Empty quotes by variant", "Number of quotes without tokens", "06_empty_quotes"),
    )
    for measure, title, ylabel, file in measures:
        fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
        bars = ax.bar(labels, summary[measure], color=colors)
        if measure == "token_retention_pct_vs_p0":
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            ax.axhline(100, color="#8593A4", linewidth=1, linestyle="--")
            ax.bar_label(bars, fmt="%.1f%%", padding=4)
        else:
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
            ax.bar_label(bars, labels=[f"{n:,}" for n in summary[measure]], padding=4)
        ax.set(title=title, ylabel=ylabel, xlabel="Preprocessing variant", ylim=(0, max(1, summary[measure].max()) * 1.18))
        save_figure(fig, output, file)

    keys = ("p0", "p4", "p5", "p6", "p7")
    fig, ax = plt.subplots(figsize=(10, 4.7), layout="constrained")
    box = ax.boxplot([lengths[key] for key in keys], patch_artist=True, showfliers=True, orientation="horizontal",
                     medianprops={"color": "#18283C", "linewidth": 1.6}, flierprops={"markersize": 2.4, "alpha": .4})
    for patch, color in zip(box["boxes"], ("#738398", BLUE, TEAL, PURPLE, ORANGE)):
        patch.set(facecolor=color, alpha=.56)
    ax.set_yticks(range(1, len(keys) + 1), [PIPELINE_LABELS[key] for key in keys])
    ax.invert_yaxis()
    ax.set(xscale="symlog", title="Quote lengths before and after lexical filtering",
           xlabel="Tokens per quote (symmetric log scale)")
    ax.set_xlim(left=0)
    save_figure(fig, output, "03_quote_lengths")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.3), layout="constrained")
    for ax, key, color in zip(axes.ravel(), keys[1:], (BLUE, TEAL, PURPLE, ORANGE)):
        strongest = ranked(counts[key])[:10][::-1]
        ax.barh([word for word, _ in strongest], [n for _, n in strongest], color=color)
        ax.set(title=PIPELINE_LABELS[key], xlabel="Occurrences")
    save_figure(fig, output, "04_top_terms_before_and_after_stopwords")

    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    ax.scatter(terms["document_frequency"], terms["term_frequency"], s=12, color=BLUE, alpha=.20, linewidths=0)
    for term, offset in {"not": (6, 6), "said": (7, -13), "love": (5, 6), "life": (-15, 8),
                         "world": (-29, 6), "replied": (6, 6)}.items():
        if term in terms.index:
            row = terms.loc[term]
            point = (row["document_frequency"], row["term_frequency"])
            ax.scatter(*point, color=ORANGE, s=22)
            ax.annotate(term, point, xytext=offset, textcoords="offset points")
    ax.set(xscale="log", yscale="log", title="Term frequency and document frequency (P4)",
           xlabel="Quotes containing the term", ylabel="Total term occurrences")
    save_figure(fig, output, "05_term_vs_document_frequency")

    morphology_keys = ("p5", "p8", "p9", "p10")
    changed = {key: sum(a != b for base, transformed in zip(variants["p5"], variants[key])
                        for a, b in zip(base, transformed)) for key in morphology_keys}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    short_labels = ("None (P5)", "Porter (P8)", "Snowball (P9)", "WordNet (P10)")
    bars = axes[0].bar(short_labels, summary.loc[list(morphology_keys), "vocabulary_size"], color=[TEAL, PURPLE, BLUE, ORANGE])
    axes[0].bar_label(bars, padding=4)
    axes[0].set(title="Vocabulary after morphology", ylabel="Distinct terms",
                ylim=(0, max(1, summary.loc["p5", "vocabulary_size"] * 1.15)))
    fractions = [changed[key] / max(1, summary.loc["p5", "total_tokens"]) for key in morphology_keys]
    bars = axes[1].bar(short_labels, fractions, color=[TEAL, PURPLE, BLUE, ORANGE])
    axes[1].bar_label(bars, labels=[f"{fraction:.1%}" for fraction in fractions], padding=4)
    axes[1].set(title="Tokens changed relative to P5", ylabel="Share of retained tokens", ylim=(0, max(.02, max(fractions)) * 1.18))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    save_figure(fig, output, "07_stemming_vs_lemmatization")
    return changed


def draw_cloud(ax, weights: dict, title: str) -> None:
    if weights:
        cloud = WordCloud(width=800, height=430, max_words=45, background_color="white", colormap="viridis",
                          random_state=42, prefer_horizontal=.9, margin=4)
        ax.imshow(cloud.generate_from_frequencies(weights), interpolation="bilinear")
    else:
        ax.text(.5, .5, "No retained words", ha="center", va="center", transform=ax.transAxes)
    ax.set_title(title, fontsize=11)
    ax.set_axis_off()


def cloud_comparison(variants: dict, groups: dict, output: Path) -> list[tuple[str, int]]:
    global_keys = ("p4", "p5", "p7")
    author_keys = ("p2", "p5", "p7")
    selected = [(name, groups.get(name.casefold(), (name, []))[1]) for name in SELECTED_AUTHORS]
    cohorts = {"Corpus": list(range(len(variants["p4"]))), **dict(selected)}
    weights = {}
    for key in dict.fromkeys(global_keys + author_keys):
        counts = [Counter(doc) for doc in variants[key]]
        vectorizer = DictVectorizer(dtype=np.float32)
        matrix = vectorizer.fit_transform(counts)
        labels = vectorizer.get_feature_names_out()
        tfidf = TfidfTransformer().fit_transform(matrix) if len(labels) else matrix
        for cohort, indices in cohorts.items():
            frequency = Counter()
            for i in indices:
                frequency.update(counts[i])
            scores = np.asarray(tfidf[indices].mean(axis=0)).ravel() if indices and len(labels) else np.array([])
            weighted = {label: float(score) for label, score in zip(labels, scores) if score > 0}
            weights[cohort, key] = frequency, weighted

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 5.7), layout="constrained")
    for col, key in enumerate(global_keys):
        for row, metric in enumerate(("Frequency", "Mean TF-IDF")):
            draw_cloud(axes[row, col], weights["Corpus", key][row], f"{PIPELINE_LABELS[key]} · {metric}")
    save_figure(fig, output, "08_global_wordcloud_comparison")

    for method, metric in enumerate(("Frequency", "Mean TF-IDF")):
        fig, axes = plt.subplots(4, 3, figsize=(13.5, 10.6), layout="constrained")
        fig.suptitle(f"Author word clouds · {metric}", fontsize=15)
        for row, (name, indices) in enumerate(selected):
            for col, key in enumerate(author_keys):
                draw_cloud(axes[row, col], weights[name, key][method],
                           f"{name} (n={len(indices)}) · {key.upper()}")
        file = "09_author_wordclouds_frequency" if method == 0 else "10_author_wordclouds_tfidf"
        save_figure(fig, output, file)
    return [(name, len(indices)) for name, indices in selected]


def write_methodology(output: Path, alignment: str, summary: pd.DataFrame, contractions: pd.DataFrame,
                      candidates: pd.DataFrame, name_examples: pd.DataFrame, group_count: int,
                      author_sizes: list[tuple[str, int]], changed: dict[str, int], nltk_raw: set[str]) -> None:
    description = (
        "Original word tokenizer with case retained",
        "Legacy case folding and apostrophe normalization",
        "Legacy scikit-learn stopword filtering with its original negation exclusions",
        "Legacy filtering and WordNet with POS tags assigned to the lowercased quote",
        "Case-preserving contraction expansion followed by case folding",
        "P4 with the protected NLTK English stopword filter",
        "P4 with the protected scikit-learn English stopword filter",
        "P5 with the configured trial stopwords",
        "P5 with Porter stemming",
        "P5 with Snowball English stemming",
        "P5 with sentence-level, case-aware POS tags and WordNet",
    )
    variants = ["| Variant | Operation | Tokens | Vocabulary | Empty quotes |", "| --- | --- | ---: | ---: | ---: |"]
    for (key, row), details in zip(summary.iterrows(), description):
        variants.append(f"| {PIPELINE_LABELS[key]} | {details} | {int(row['total_tokens']):,} | "
                        f"{int(row['vocabulary_size']):,} | {int(row['empty_quotes']):,} |")
    variant_table = "\n".join(variants)
    author_mentions = ", ".join(f"{name} ({size})" for name, size in author_sizes)
    expanded = contractions.loc[contractions["action"].eq("Expanded")]
    morphology = ", ".join(f"{label} {changed[key] / max(1, summary.loc['p5', 'total_tokens']):.1%}"
                           for key, label in (("p8", "Porter"), ("p9", "Snowball"), ("p10", "WordNet")))
    custom = candidates.loc[candidates["status"].eq("Custom trial"), "reason"]
    trial_terms = ", ".join(f"`{term}`" for term in custom.index) or "none"
    names = name_examples.loc[name_examples["case_sensitive_mentions"].gt(0)].nlargest(3, "case_sensitive_mentions")
    name_counts = ", ".join(f"{row.surface_form} ({row.case_sensitive_mentions})" for row in names.itertuples())
    (output / "methodology.md").write_text(
        "# English Quotes text preprocessing\n\n"
        "## Inputs and comparison design\n\n"
        f"This audit uses {int(summary.loc['p0', 'quotes']):,} quotes from `quotes_clean.jsonl` and the "
        f"{group_count:,} screened author groups in `quotes_authors.jsonl`. The prepared text already incorporates "
        "encoding repair and Unicode NFC. Author identity is used to summarize term distributions and select "
        "author word clouds. Lexical transformations use quote text independently of authors and tags. "
        f"{alignment}\n\n"
        f"{variant_table}\n\n"
        "Percentages in the summary compare against either the original P0 token count or the P4 count after "
        "contraction expansion. Expansion can give retention above 100% relative to P0. Empty quotes are counted "
        "in each variant and kept in the exported row order. The JSONL records contain the zero-based representation "
        "row and canonical ID. P4 sentence lengths and positions kept by P5, P6, and P7 preserve lexical adjacency. "
        "P8–P10 use the P5 positions. The minimally cleaned text remains the source for contextual embeddings.\n\n"
        "## Contractions and stopwords\n\n"
        "The existing word tokenizer keeps internal apostrophes. P4 canonicalizes apostrophe variants and "
        "expands clearly interpretable forms such as `can't`, `won't`, and `I've`. `Cannot` becomes `can not`. "
        "Forms ending in `'s` can be possessives or abbreviations of *is* or *has*. Forms ending in `'d` can "
        "mean *had* or *would*. Those cases and `ain't` are retained at the contraction stage. Leading "
        "apostrophes are outside the inherited tokenizer's word boundary. Stopword filters act separately after "
        "contraction expansion and can remove a listed form such as `it's`. "
        f"The audit expanded {int(expanded['term_frequency'].sum()):,} occurrences of {len(expanded):,} distinct forms.\n\n"
        f"NLTK supplies {len(nltk_raw)} English stopwords. scikit-learn supplies {len(ENGLISH_STOP_WORDS)}. "
        f"The raw lists share {len(nltk_raw & ENGLISH_STOP_WORDS)} entries. Both new filters protect explicit "
        "negation, negative contractions left intact, and the five designated theme terms. "
        f"P7 evaluates the configurable additions {trial_terms}. The candidate table records a reason per entry. "
        f"Relative to P5, the configured trial removed {int(summary.loc['p5', 'total_tokens'] - summary.loc['p7', 'total_tokens']):,} "
        "tokens. Additional dialogue-related forms and widely distributed terms are listed for manual review. "
        "Author counts refer to the screened subset. Per-author quote frequencies and rates per 1,000 P4 tokens "
        "help distinguish broadly used words from terms concentrated in a few authors. "
        "`author_dialogue_trial.csv` reports how many quotes and tokens the extra filter affects in each screened author group.\n\n"
        "## Morphology and proper names\n\n"
        "The new variants assign Penn Treebank POS tags to case-preserving tokens before case folding. "
        "Sentence boundaries use the existing punctuation and line-break heuristic. Some quotations have "
        "compressed formatting or abbreviations, which can affect splitting and POS tags. Porter, Snowball, "
        "and WordNet each start from the same NLTK-filtered tokens and protect tagged proper nouns, known "
        "negators, and tokens containing punctuation or digits. WordNet maps noun, verb, adjective, and adverb "
        f"tags to their corresponding WordNet POS. Shares of P5 tokens changed were {morphology}. "
        f"The most frequent selected case-sensitive name forms include {name_counts or 'no matches in this input'}. "
        "The name audit combines automatic NNP/NNPS tags with a fixed set of case-sensitive name forms and "
        "links to example quote IDs. A match can have multiple readings. An optional masking experiment could "
        "compare the unchanged texts with a version using reviewed entity spans. A model-based NER dependency "
        "would require a separate implementation decision.\n\n"
        "## Figures and interpretation\n\n"
        f"Author clouds reuse the screened subsets for {author_mentions}. Frequency weights count tokens. "
        "TF-IDF cloud weights average L2-normalized per-quote scores using IDF fitted to the entire corpus "
        "for each displayed variant. TF-IDF here is used for word-cloud weighting. Vocabulary reduction, "
        "word-cloud appearance, and counts of changed terms describe preprocessing effects. Semantic usefulness "
        "requires later comparison on quote neighborhoods.\n",
        encoding="utf-8",
    )


def run_preprocessing(prepared: Path, output: Path, custom_path: Path | None = None) -> None:
    """Use prepared JSONL inputs and export the aligned Step 1 audit to a separate directory."""
    require_nltk_resources(include_wordnet=True)
    try:
        nltk_raw = {normalized_word(word) for word in stopwords.words("english")}
    except LookupError:
        raise SystemExit("Install the NLTK English stopword list with `python -m nltk.downloader -d .nltk_data stopwords`.") from None

    clean, authors, alignment = load_prepared(prepared, prepared.parent / "Representation" / "row_index.csv")
    custom = load_domain_stopwords(custom_path)
    nltk_effective = nltk_raw - PROTECTED_WORDS - {word for word in nltk_raw if word.endswith("n't")}
    sklearn_effective = ENGLISH_STOP_WORDS - PROTECTED_WORDS - {word for word in ENGLISH_STOP_WORDS if word.endswith("n't")}
    variants, tagged, positions, sentences, contractions, morphology = lexical_variants(
        clean["quote_text"], nltk_effective, sklearn_effective, set(custom)
    )
    charts = output / "figures"
    charts.mkdir(parents=True, exist_ok=True)
    summary, lengths, counts = summarize_variants(variants)
    summary.to_csv(output / "preprocessing_summary.csv", float_format="%.5f")
    contractions.to_csv(output / "contraction_statistics.csv", index=False)
    groups = author_groups(clean, authors)
    trial_rows = []
    for key, (name, indexes) in groups.items():
        author_lengths = lengths.loc[indexes, ["p5", "p7"]]
        removed = author_lengths["p5"] - author_lengths["p7"]
        trial_rows.append((key, name, len(indexes), int(removed.gt(0).sum()), int(removed.sum()),
                           int(author_lengths["p5"].sum())))
    pd.DataFrame(trial_rows, columns=["author_key", "author", "quotes", "quotes_affected_by_trial", "trial_tokens_removed",
                                     "nltk_filtered_tokens"]).to_csv(output / "author_dialogue_trial.csv", index=False)
    terms = term_audit(variants["p4"], groups, output)
    terms.to_csv(output / "term_statistics.csv", float_format="%.7f")
    candidates = stopword_audit(terms, nltk_raw, nltk_effective, sklearn_effective, custom, output)
    names = proper_name_audit(clean, tagged, groups, output)
    pd.DataFrame([(*key, n) for key, n in sorted(morphology.items(), key=lambda item: (-item[1], item[0]))],
                 columns=["original_term", "pos_tag", "porter", "snowball", "wordnet_lemma", "term_frequency"]).to_csv(
        output / "morphology_changes.csv", index=False
    )
    empty_rows = [(key, clean[QUOTE_ID].iat[i]) for key in variants for i in np.flatnonzero(lengths[key].eq(0))]
    pd.DataFrame(empty_rows, columns=["variant_id", QUOTE_ID]).to_csv(output / "empty_quotes.csv", index=False)
    export_tokens(clean, variants, positions, sentences, output)
    style = {"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
             "font.size": 10, "axes.labelcolor": "#243347", "text.color": "#18283C"}
    with plt.rc_context(style):
        changed = plot_variant_summaries(summary, lengths, counts, terms, variants, charts)
        author_sizes = cloud_comparison(variants, groups, charts)
    write_methodology(output, alignment, summary, contractions, candidates, names, len(groups), author_sizes, changed, nltk_raw)
    print(summary[["total_tokens", "vocabulary_size", "median_tokens_per_quote", "empty_quotes"]].to_string())
    print(f"\nSaved English Quotes preprocessing to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=AUTHOR_OUTPUT / "DataPreparation",
                        help="Directory containing quotes_clean.jsonl and quotes_authors.jsonl.")
    parser.add_argument("--output-dir", type=Path, default=AUTHOR_OUTPUT / "Preprocessing")
    parser.add_argument("--domain-stopwords", type=Path, help="Replace the default trial list with a CSV of term and reason.")
    args = parser.parse_args()
    run_preprocessing(args.prepared_dir, args.output_dir, args.domain_stopwords)


if __name__ == "__main__":
    main()
