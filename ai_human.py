"""Explore corpus balance, potential leakage, and writing features in AI vs Human Text."""

import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import re
import unicodedata

from dotenv import load_dotenv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "output" / "AIhuman" / "EDA"
DATASET = "alitaqishah/ai-vs-human-text-classification-dataset-2026"
LABELS = ("Human", "AI")
COLORS = {"Human": "#2D5191", "AI": "#B35328", "Gemini 2.0": "#B35328", "GPT-4o": "#137D79"}
MODEL_NAMES = {"human": "Human", "gpt-4o": "GPT-4o", "gemini-2.0": "Gemini 2.0"}
WORD_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
SENTENCE_BOUNDARY = re.compile(r"[.!?]+(?=[\s\"'’”)]|$)|[\r\n]+")
PRONOUNS = frozenset("i me my mine myself you your yours yourself yourselves he him his himself she her hers "
                     "herself it its itself we us our ours ourselves they them their theirs themselves "
                     "who whom whose which that someone somebody anyone anybody everyone everybody "
                     "nobody nothing something anything everything".split())
POS_PREFIXES = {"noun_share": "NN", "verb_share": "VB", "adjective_share": "JJ", "adverb_share": "RB"}
MATTR_WINDOW = 25
MATTR_WINDOWS = (10, 15, 20, MATTR_WINDOW)
FUNCTION_TAGS = {"determiner_share": {"DT", "PDT", "WDT"}, "preposition_subordinator_share": {"IN"},
                 "coordinating_conjunction_share": {"CC"}, "modal_share": {"MD"}}
AUXILIARY_FORMS = set("am is are was were be been being have has had having do does did done doing".split())


def dataset_path(csv_path: Path | None = None, download_dataset: bool = False) -> Path:
    if csv_path is not None:
        return csv_path
    if download_dataset:
        import kagglehub

        folder = Path(kagglehub.dataset_download(f"{DATASET}/versions/1"))
        csv_files = sorted(folder.rglob("*.csv"))
        if len(csv_files) != 1:
            raise ValueError(f"Expected one Kaggle CSV, found {len(csv_files)} in {folder}.")
        return csv_files[0]
    load_dotenv(ROOT / ".env")
    raw_path = os.getenv("DATASET_PATH")
    if not raw_path:
        raise ValueError("Pass --csv, set DATASET_PATH in the project .env, or use --download.")
    return ROOT / Path(raw_path).expanduser()


def loading_data(download_dataset: bool = False) -> pd.DataFrame:
    """Load the original Kaggle columns for the existing representation pipeline."""
    return pd.read_csv(dataset_path(download_dataset=download_dataset))


def text_key(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def text_column(df: pd.DataFrame, name: str) -> pd.Series:
    if name not in df:
        return pd.Series("", index=df.index, dtype="string")
    return df[name].astype("string").fillna("").str.strip()


def audit_rows(df: pd.DataFrame, metadata: pd.DataFrame, keys: pd.Series, output: Path) -> pd.Series:
    """Trace exact and normalized repeats to the original data rows."""
    valid = keys.ne("")
    repeats = valid & keys.duplicated(keep=False)
    label_counts = metadata.loc[valid].groupby("text_group")["origin"].nunique()
    duplicates = metadata.loc[repeats].copy()
    duplicates["rows_in_group"] = duplicates.groupby("text_group")["dataset_row"].transform("size")
    duplicates["origin_conflict"] = duplicates["text_group"].map(label_counts).gt(1)
    duplicates.sort_values(["text_group", "dataset_row"]).to_csv(output / "duplicate_text_rows.csv", index=False)
    pd.DataFrame({"dtype": df.dtypes.astype(str), "null_values": df.isna().sum(),
                  "blank_strings": [df[col].astype("string").str.strip().eq("").sum() for col in df],
                  "distinct_non_null": df.nunique()}).to_csv(output / "dataset_schema.csv", index_label="column")
    ids = metadata["text_id"]
    known_models = metadata["source_model"].ne("") & metadata["origin"].isin(LABELS)
    model_label_conflict = metadata["source_model"].str.casefold().eq("human").ne(metadata["origin"].eq("Human"))
    return pd.Series({
        "rows": len(df), "columns": df.shape[1], "null_cells": int(df.isna().sum().sum()),
        "blank_or_missing_text": int((~valid).sum()), "unknown_origin_rows": int((~metadata["origin"].isin(LABELS)).sum()),
        "duplicate_text_id_rows_beyond_first": int(ids[ids.ne("")].duplicated().sum()),
        "exact_duplicate_text_rows_beyond_first": int(df.loc[valid, "text_content"].duplicated().sum()),
        "normalized_duplicate_text_rows_beyond_first": int(keys[valid].duplicated().sum()),
        "distinct_normalized_texts": int(keys[valid].nunique()), "duplicate_text_groups": int(keys[repeats].nunique()),
        "groups_with_multiple_origin_values": int(label_counts.gt(1).sum()),
        "known_source_model_and_origin_conflicts": int((known_models & model_label_conflict).sum()),
    })


def find_near_duplicates(keys: pd.Series, metadata: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Compare distinct normalized texts with character 3–5 gram TF-IDF cosine similarity."""
    columns = ["left_text_group", "right_text_group", "cosine_similarity", "left_origins", "right_origins"]
    # The shortest usable character n-gram contains three characters.
    valid = keys.str.len().ge(3)
    groups = metadata.loc[valid].groupby("text_group", sort=False)
    texts = keys.loc[valid & ~keys.duplicated()]
    if len(texts) < 2:
        return pd.DataFrame(columns=columns)
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False, dtype=np.float32)
    vectors = vectorizer.fit_transform(texts)
    group_ids = metadata.loc[texts.index, "text_group"].to_numpy()
    origins = groups["origin"].agg(lambda group: " | ".join(sorted(set(group))))
    pairs = []
    # Compare in batches to keep memory proportional to the number of distinct texts.
    for start in range(0, len(texts), 128):
        scores = (vectors[start:start + 128] @ vectors.T).toarray()
        left, right = np.where(scores >= threshold)
        future = left + start < right
        for row, column in zip(left[future], right[future]):
            left_id, right_id = group_ids[row + start], group_ids[column]
            pairs.append((left_id, right_id, min(float(scores[row, column]), 1),
                          origins[left_id], origins[right_id]))
    return pd.DataFrame(pairs, columns=columns).sort_values(
        ["cosine_similarity", "left_text_group", "right_text_group"], ascending=[False, True, True]
    )


def measure_texts(texts: pd.Series, skip_pos: bool) -> tuple[pd.DataFrame, pd.Series, str]:
    """Compute style features from the text and retain tokenized sentences for lexical EDA."""
    sentences = texts.map(lambda text: [tokens for s in SENTENCE_BOUNDARY.split(text)
                                        if (tokens := WORD_PATTERN.findall(s))])
    tokens = sentences.map(lambda parts: [word for part in parts for word in part])
    tokens = tokens[tokens.map(bool)]
    rows = []
    for index, words in tokens.items():
        text = texts[index]
        folded = [word.casefold().replace("’", "'") for word in words]
        n = len(words)
        nonspace = sum(not char.isspace() for char in text)
        rows.append({
            "word_tokens": n, "characters": len(text), "sentence_count": len(sentences[index]),
            "average_sentence_length": n / len(sentences[index]), "average_word_length": sum(map(len, words)) / n,
            "type_token_ratio": len(set(folded)) / n,
            "punctuation_share": sum(unicodedata.category(char).startswith("P") for char in text) / nonspace,
            "digit_share": sum(char.isdigit() for char in text) / nonspace,
            "uppercase_share": sum(char.isupper() for char in text) / nonspace,
            "stopword_share": sum(word in ENGLISH_STOP_WORDS for word in folded) / n,
            "pronoun_share": sum(word.split("'", 1)[0] in PRONOUNS for word in folded) / n,
        })
        for size in MATTR_WINDOWS:
            windows = [len(set(folded[start:start + size])) / size for start in range(n - size + 1)]
            rows[-1][f"mattr_{size}"] = np.mean(windows) if windows else np.nan
    if not rows:
        raise ValueError("No document contains word tokens.")
    features = pd.DataFrame(rows, index=tokens.index)
    if skip_pos:
        return features, sentences, "POS tagging was skipped with `--skip-pos`."
    try:
        from nltk_resources import configure_nltk_data

        configure_nltk_data()
        from nltk import pos_tag_sents

        tagged = pos_tag_sents(tokens.tolist())
    except (ImportError, LookupError, FileNotFoundError):
        return features, sentences, (
            "POS tagging was unavailable. Install `nltk` and run "
            "`python -m nltk.downloader -d .nltk_data averaged_perceptron_tagger_eng` from the project directory."
        )
    for column, prefix in POS_PREFIXES.items():
        features[column] = [sum(tag.startswith(prefix) for _, tag in doc) / len(doc) for doc in tagged]
    for column, tags in FUNCTION_TAGS.items():
        features[column] = [sum(tag in tags for _, tag in doc) / len(doc) for doc in tagged]
    features["auxiliary_candidate_share"] = [
        sum(tag.startswith("VB") and token.casefold() in AUXILIARY_FORMS for token, tag in doc) / len(doc)
        for doc in tagged
    ]
    return features, sentences, (
        "POS shares use the NLTK English perceptron tagger. Determiners use DT/PDT/WDT, "
        "prepositions and subordinators use IN, coordinating conjunctions use CC, and modals use MD. "
        "Verb-tagged forms of be, have, and do are counted as auxiliary candidates, including lexical uses."
    )


def descriptive_table(frame: pd.DataFrame, groups: list[str], features: list[str]) -> pd.DataFrame:
    scores = frame.melt(id_vars=groups, value_vars=features, var_name="feature", value_name="value")
    return scores.groupby(groups + ["feature"])["value"].agg(["count", "mean", "median", "std", "min", "max"])


def save_figure(fig, output: Path, name: str) -> None:
    fig.savefig(output / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def count_bars(ax, counts: pd.Series, title: str) -> None:
    ax.set(title=title, ylabel="Number of rows")
    if counts.empty:
        ax.text(0.5, 0.5, "No metadata available", ha="center", transform=ax.transAxes)
        return
    bars = ax.bar(counts.index, counts, color=[COLORS.get(name, "#60758E") for name in counts.index])
    ax.bar_label(bars, padding=4, fmt="%g")
    ax.set_ylim(0, max(counts.max() * 1.16, 1))


def plot_corpus(metadata: pd.DataFrame, output: Path) -> None:
    distinct = metadata.loc[metadata["text_group"].notna()]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    comparison = pd.concat({"Original rows": metadata["origin"].value_counts(),
                            "Distinct texts": distinct.groupby("origin")["text_group"].nunique()}, axis=1).fillna(0)
    comparison.plot.bar(ax=left, color=["#2D5191", "#137D79"], rot=0)
    for bars in left.containers:
        left.bar_label(bars, padding=3, fmt="%g")
    left.margins(y=0.18)
    left.set(title="Class balance before and after deduplication", xlabel="Labeled origin", ylabel="Count")
    left.legend(frameon=False)
    domains = metadata["domain"].replace("", "Unknown").str.capitalize()
    count_bars(right, domains.value_counts(), "Documents by genre")
    save_figure(fig, output, "01_class_and_genre_distribution")

    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    ai_sources = metadata.loc[metadata["origin"].eq("AI")].copy()
    ai_sources["model_display"] = ai_sources["model_display"].replace("", "Unknown")
    if len(ai_sources):
        summary = ai_sources.groupby("model_display")["text_group"].agg(["size", "nunique"])
        summary.columns = ["Original rows", "Distinct texts"]
        summary.plot.bar(ax=ax, color=["#2D5191", "#137D79"], rot=0)
        for bars in ax.containers:
            ax.bar_label(bars, padding=3, fmt="%g")
        ax.margins(y=0.18)
        ax.legend(frameon=False)
    ax.set(title="AI-labeled documents by recorded source model", xlabel="Recorded source model", ylabel="Count")
    save_figure(fig, output, "02_generator_distribution")

    counts = pd.crosstab(metadata["origin"], domains).reindex(LABELS, fill_value=0)
    shares = counts.div(counts.sum(axis=0).replace(0, np.nan), axis=1)
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    image = ax.imshow(shares.to_numpy(dtype=float), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(counts.columns)), counts.columns)
    ax.set_yticks(range(len(counts.index)), counts.index)
    for i, origin in enumerate(counts.index):
        for j, domain in enumerate(counts.columns):
            share = shares.loc[origin, domain]
            annotation = f"{counts.loc[origin, domain]:,}\n({share:.1%})" if pd.notna(share) else "No labeled rows"
            ax.text(j, i, annotation, ha="center", va="center", color="white" if share > 0.58 else "#18283C")
    ax.set(title="Labeled origin by genre", xlabel="Genre", ylabel="Origin")
    fig.colorbar(image, ax=ax, label="Share within genre (Human or AI)", format=PercentFormatter(1))
    save_figure(fig, output, "03_origin_by_genre")


def class_boxplot(ax, data: pd.DataFrame, feature: str, title: str, ylabel: str, share: bool = False) -> None:
    groups = [(label, data.loc[data["origin"].eq(label), feature].dropna()) for label in LABELS]
    groups = [(label, values) for label, values in groups if not values.empty]
    ax.set(title=title, ylabel=ylabel)
    if share:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    if not groups:
        ax.text(0.5, 0.5, "No eligible texts", ha="center", transform=ax.transAxes)
        return
    plots = ax.boxplot([values for _, values in groups], patch_artist=True, showfliers=True,
                       medianprops={"color": "#18283C", "linewidth": 1.5}, flierprops={"markersize": 3})
    for patch, (label, _) in zip(plots["boxes"], groups):
        patch.set(facecolor=COLORS[label], alpha=0.55)
    ax.set_xticks(range(1, len(groups) + 1), [f"{label}\n(n={len(values):,})" for label, values in groups])


def plot_lengths(by_origin: pd.DataFrame, by_model: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    class_boxplot(axes[0], by_origin, "word_tokens", "Document length by origin", "Word tokens per document")
    class_boxplot(axes[1], by_origin, "average_sentence_length", "Sentence length by origin", "Mean word tokens per sentence")
    save_figure(fig, output, "04_document_and_sentence_lengths")

    fig, ax = plt.subplots(figsize=(8, 4.7), layout="constrained")
    model_groups = list(by_model.groupby("model_display")["word_tokens"])
    model_groups.sort(key=lambda item: (item[0] != "Human", item[0]))
    for position, (name, values) in enumerate(model_groups, 1):
        color = COLORS.get(name, "#60758E")
        if values.nunique() > 1:
            violin = ax.violinplot(values, positions=[position], widths=0.7, showmedians=True)
            violin["bodies"][0].set(facecolor=color, edgecolor=color, alpha=0.45)
            for line in ("cmins", "cmaxes", "cbars", "cmedians"):
                violin[line].set_color(color)
        else:
            ax.scatter(position, values.iloc[0], color=color)
    ax.set_xticks(range(1, len(model_groups) + 1), [f"{name}\n(n={len(values):,})" for name, values in model_groups])
    ax.set(title="Document length by recorded source model", ylabel="Word tokens per document")
    if not model_groups:
        ax.text(0.5, 0.5, "No source model metadata available", ha="center", transform=ax.transAxes)
    save_figure(fig, output, "05_document_lengths_by_generator")


def plot_lexical(by_origin: pd.DataFrame, sentences: pd.Series, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), layout="constrained")
    summaries = []
    for column, label in enumerate(LABELS):
        unigrams, bigrams = Counter(), Counter()
        for parts in sentences.loc[by_origin.index[by_origin["origin"].eq(label)]]:
            for part in parts:
                words = [word.casefold().replace("’", "'") for word in part]
                unigrams.update(word for word in words if word not in ENGLISH_STOP_WORDS)
                bigrams.update(f"{a} {b}" for a, b in zip(words, words[1:])
                               if a not in ENGLISH_STOP_WORDS and b not in ENGLISH_STOP_WORDS)
        for row, (kind, frequencies) in enumerate((("unigrams", unigrams), ("bigrams", bigrams))):
            ax = axes[row, column]
            total = sum(frequencies.values())
            top = sorted(frequencies.items(), key=lambda item: (-item[1], item[0]))[:10]
            ax.barh([term for term, _ in reversed(top)], [1000 * n / total for _, n in reversed(top)], color=COLORS[label])
            ax.set(title=f"Top {kind} in {label} texts", xlabel=f"Occurrences per 1,000 retained {kind}")
            if not top:
                ax.text(0.5, 0.5, "No eligible terms", ha="center", transform=ax.transAxes)
            summaries.extend((label, kind, term, n, 1000 * n / total) for term, n in top)
    pd.DataFrame(summaries, columns=["origin", "ngram_type", "ngram", "count", "per_1000"]).to_csv(
        output / "top_ngrams_by_origin.csv", index=False, float_format="%.4f"
    )
    save_figure(fig, output, "06_top_words_and_bigrams")


def plot_style(by_origin: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), layout="constrained")
    class_boxplot(axes[0, 0], by_origin, "type_token_ratio", "Type-token ratio", "Unique word share", share=True)
    class_boxplot(axes[0, 1], by_origin, "mattr_25", "Moving-average type-token ratio", "MATTR (25-word window)", share=True)
    class_boxplot(axes[1, 0], by_origin, "punctuation_share", "Punctuation frequency", "Share of non-space characters", share=True)
    class_boxplot(axes[1, 1], by_origin, "average_word_length", "Average word length", "Characters per word token")
    save_figure(fig, output, "07_lexical_diversity_and_punctuation")

    fig, (pos, stopwords, pronouns) = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained",
                                                  gridspec_kw={"width_ratios": (1.5, 1, 1)})
    pos.set(title="Part-of-speech shares by origin", ylabel="Mean share of word tokens")
    if set(POS_PREFIXES).issubset(by_origin):
        averages = by_origin.groupby("origin")[list(POS_PREFIXES)].mean().reindex(LABELS)
        positions = np.arange(len(POS_PREFIXES))
        for offset, label in zip((-0.18, 0.18), LABELS):
            pos.bar(positions + offset, averages.loc[label], width=0.35, color=COLORS[label], label=label)
        pos.set_xticks(positions, ("Nouns", "Verbs", "Adjectives", "Adverbs"), rotation=20)
        pos.yaxis.set_major_formatter(PercentFormatter(1))
        pos.legend(frameon=False)
    else:
        pos.text(0.5, 0.5, "POS tagging unavailable or skipped", ha="center", transform=pos.transAxes)
    class_boxplot(stopwords, by_origin, "stopword_share", "Stopword frequency", "Share of word tokens", share=True)
    class_boxplot(pronouns, by_origin, "pronoun_share", "Pronoun frequency", "Share of word tokens", share=True)
    save_figure(fig, output, "08_parts_of_speech_and_function_words")


def run_eda(df: pd.DataFrame, output: Path, source: str, threshold: float, skip_pos: bool = False):
    missing = {"text_content", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing Kaggle columns: {', '.join(sorted(missing))}")
    output.mkdir(parents=True, exist_ok=True)
    df = df.reset_index(drop=True)
    texts = text_column(df, "text_content")
    keys = texts.map(text_key)
    labels = text_column(df, "label")
    metadata = pd.DataFrame({"dataset_row": df.index + 1, "origin_label": labels,
                             "origin": labels.str.casefold().map({"human": "Human", "ai": "AI"}).fillna("Unknown")})
    for column in ("text_id", "source_model", "domain", "topic_hint", "generation_method"):
        metadata[column] = text_column(df, column)
    model_keys = metadata["source_model"].str.casefold()
    metadata["model_display"] = model_keys.map(MODEL_NAMES).fillna(metadata["source_model"])
    group_codes = pd.factorize(keys.mask(keys.eq("")))[0]
    metadata["text_group"] = pd.Series(group_codes + 1, dtype="Int64").mask(group_codes == -1)

    quality = audit_rows(df, metadata, keys, output)
    near_duplicates = find_near_duplicates(keys, metadata, threshold)
    near_duplicates.to_csv(output / "near_duplicate_pairs.csv", index=False, float_format="%.5f")
    quality["candidate_near_duplicate_pairs"] = len(near_duplicates)
    cross_origin = near_duplicates["left_origins"].isin(LABELS) & near_duplicates["right_origins"].isin(LABELS)
    quality["near_duplicate_pairs_with_opposite_unambiguous_origins"] = int(
        (cross_origin & near_duplicates["left_origins"].ne(near_duplicates["right_origins"])).sum()
    )
    features, sentences, pos_notes = measure_texts(texts, skip_pos)
    quality["nonempty_texts_without_word_tokens"] = int(keys.ne("").sum() - len(features))
    quality["texts_with_mattr_window"] = int(features["mattr_25"].count())
    documents = metadata.join(features, how="inner")
    documents.to_csv(output / "document_features.csv", index=False, float_format="%.6f")

    labeled = documents.loc[documents["origin"].isin(LABELS)]
    by_origin = labeled.drop_duplicates(["origin", "text_group"])
    by_model = labeled.loc[labeled["model_display"].ne("")].drop_duplicates(["model_display", "text_group"])
    by_model_domain = labeled.loc[labeled["model_display"].ne("") & labeled["domain"].ne("")].drop_duplicates(
        ["model_display", "domain", "text_group"]
    )
    descriptive_table(by_origin, ["origin"], features.columns.tolist()).to_csv(
        output / "descriptive_statistics_by_origin.csv", float_format="%.4f"
    )
    descriptive_table(by_model_domain, ["model_display", "domain"], features.columns.tolist()).to_csv(
        output / "descriptive_statistics_by_model_and_genre.csv", float_format="%.4f"
    )
    quality.rename("count").to_csv(output / "data_quality_summary.csv", index_label="metric")
    for column in ("domain", "topic_hint", "source_model", "generation_method"):
        pd.crosstab(metadata["origin"], metadata[column].replace("", "Unknown")).to_csv(output / f"origin_by_{column}.csv")
    unique_domains = metadata.loc[keys.ne("")].drop_duplicates(["origin", "domain", "text_group"])
    pd.crosstab(unique_domains["origin"], unique_domains["domain"].replace("", "Unknown")).to_csv(
        output / "distinct_texts_by_origin_and_domain.csv"
    )
    pd.crosstab(metadata["model_display"].replace("", "Unknown"), metadata["domain"].replace("", "Unknown")).to_csv(
        output / "source_model_by_domain.csv"
    )

    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                         "font.size": 10, "axes.labelcolor": "#243347", "text.color": "#18283C"}):
        plot_corpus(metadata, output)
        plot_lengths(by_origin, by_model, output)
        plot_lexical(by_origin, sentences, output)
        plot_style(by_origin, output)

    simulations = metadata["generation_method"].str.casefold().eq("style_simulation") & metadata["origin"].eq("AI")
    templates = metadata["generation_method"].str.contains("template", case=False) & metadata["origin"].eq("Human")
    origins = metadata["origin"].value_counts()
    unique_origins = metadata.loc[keys.ne("")].groupby("origin")["text_group"].nunique()
    distinct = int(quality["distinct_normalized_texts"])
    (output / "eda_notes.md").write_text(
        f"# AI vs Human Text EDA\n\nThe input was {source}\n\n"
        f"The corpus has {len(df):,} rows ({origins.get('Human', 0):,} Human, {origins.get('AI', 0):,} AI) "
        f"and {distinct:,} distinct non-blank normalized texts. There are {unique_origins.get('Human', 0):,} "
        f"distinct texts within the Human label and {unique_origins.get('AI', 0):,} within the AI label. "
        "Class and model count plots show both original rows and distinct texts. Text feature plots give each normalized text "
        "one vote within each plotted group. When multiple "
        "rows share a key, the first row in that group supplies the text features. Source data are preserved.\n\n"
        "Normalization for duplicate detection applies Unicode NFC, case folding and whitespace collapse. "
        "The duplicate-row table links repeated texts to one-based data row positions. `text_group` is a "
        "run-local ID for a normalized text. The near-duplicate table compares distinct groups by character "
        f"3–5 gram TF-IDF cosine similarity at a threshold of {threshold:g}. It found {len(near_duplicates):,} "
        "candidate pairs. Review the flagged pairs and keep accepted links and exact duplicates together "
        "when creating train, validation, and test groups. Fit all predictive features on the training data.\n\n"
        "Tokenization keeps Unicode letters and numbers with internal apostrophes. Sentence boundaries "
        "are approximated by terminal punctuation and line breaks, which can split abbreviations. "
        "MATTR averages lexical diversity over 10, 15, 20, and 25-token windows and is missing for shorter texts. "
        "Character shares use non-whitespace characters. Stopword shares use scikit-learn's English list. "
        "Pronoun shares use a fixed English list with contraction prefixes. The lexical plots count words "
        "and adjacent bigrams within sentences after excluding terms that contain stopwords. "
        f"{pos_notes}\n\n"
        f"The `generation_method` field marks {simulations.sum():,} AI rows as `style_simulation` "
        f"and {templates.sum():,} Human rows with a template-based method. These labels support comparisons "
        "of the recorded corpus groups. Claims about actual generator outputs or independently authored "
        "human text require verified provenance. Use the origin-by-genre and source-model-by-genre tables "
        "to check group balance before comparing detectability. `source_model`, `generation_method`, "
        "`text_id`, and `topic_hint` are audit metadata for a text-only detector.\n",
        encoding="utf-8",
    )
    print(quality.to_string())
    print(pos_notes)
    print(f"\nSaved AI vs Human EDA to {output}")
    return documents, sentences, near_duplicates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group()
    paths.add_argument("--csv", type=Path, help="Path to the Kaggle CSV. Defaults to DATASET_PATH.")
    paths.add_argument("--download", action="store_true", help="Download Kaggle dataset version 1 using kagglehub.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Where to save the EDA outputs.")
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.90, help="Minimum cosine similarity (default: 0.90).")
    parser.add_argument("--skip-pos", action="store_true", help="Skip optional NLTK part-of-speech tagging.")
    args = parser.parse_args()
    if not 0 < args.near_duplicate_threshold <= 1:
        parser.error("--near-duplicate-threshold must be in (0, 1].")
    path = dataset_path(args.csv, args.download)
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    source = f"[Kaggle {DATASET}](https://www.kaggle.com/datasets/{DATASET}), `{path.name}` (SHA-256 `{checksum}`)."
    run_eda(pd.read_csv(path), args.output_dir, source, args.near_duplicate_threshold, args.skip_pos)


if __name__ == "__main__":
    main()
