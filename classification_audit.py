"""Analyze duplication, metadata, stylometry, and lexical associations by genre."""

from collections import Counter
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfTransformer
from wordcloud import WordCloud

from ai_human import COLORS, LABELS, MATTR_WINDOWS, class_boxplot, descriptive_table, save_figure


def duplicate_and_genre_charts(documents: pd.DataFrame, eda: Path) -> None:
    valid = documents.dropna(subset="text_group")
    records = []
    for field in ("origin", "model_display"):
        for name, rows in valid.groupby(field):
            if name and not (field == "model_display" and name == "Human"):
                distinct = rows["text_group"].nunique()
                records.append((field, name, len(rows), distinct, len(rows) - distinct, 1 - distinct / len(rows)))
    rates = pd.DataFrame(records, columns=["grouping", "group", "original_rows", "distinct_texts", "repeated_rows",
                                          "repeat_share"])
    rates.to_csv(eda / "duplicate_rates.csv", index=False, float_format="%.6f")
    multiplicity = valid["text_group"].value_counts().value_counts().sort_index().rename("distinct_texts")
    multiplicity.to_csv(eda / "duplicate_multiplicity.csv", index_label="original_rows_per_text")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    left.bar(multiplicity.index, multiplicity, color=COLORS["Human"])
    left.set(title="Multiplicity of normalized texts", xlabel="Original rows per text", ylabel="Distinct texts", yscale="log")
    right.bar(rates["group"], rates["repeat_share"], color=[COLORS.get(x, "#60758E") for x in rates["group"]])
    right.set(title="Share of excess repeated rows", ylabel="Share within group",
              ylim=(0, min(1.0, max(0.75, rates["repeat_share"].max() + 0.1))))
    right.yaxis.set_major_formatter(PercentFormatter(1))
    save_figure(fig, eda, "09_duplicate_multiplicity_and_rates")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for ax, field, title in zip(axes, ("origin", "model_display"), ("Origin by genre", "Recorded source model by genre")):
        distinct = valid.drop_duplicates([field, "domain", "text_group"])
        counts = pd.crosstab(distinct[field].replace("", "Unknown"), distinct["domain"].replace("", "Unknown"))
        counts.to_csv(eda / f"deduplicated_{field}_by_genre.csv")
        shares = counts.div(counts.sum(), axis=1)
        image = ax.imshow(shares, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(counts.columns)), counts.columns.str.capitalize())
        ax.set_yticks(range(len(counts.index)), counts.index)
        for col in range(len(counts.columns)):
            for row in range(len(counts.index)):
                share = shares.iloc[row, col]
                ax.text(col, row, f"{counts.iloc[row, col]}\n({share:.1%})", ha="center", va="center",
                        color="white" if share > 0.58 else "#18283C")
        ax.set(title=title, xlabel="Genre")
    fig.colorbar(image, ax=list(axes), label="Share of distinct texts within genre", format=PercentFormatter(1))
    save_figure(fig, eda, "10_deduplicated_genre_composition")

    provenance = valid.groupby(["origin", "source_model", "generation_method"], dropna=False)["text_group"].agg(
        original_rows="size", distinct_texts="nunique"
    )
    provenance.to_csv(eda / "provenance_audit.csv")


def stylometry_by_genre(documents: pd.DataFrame, eda: Path) -> None:
    feature_columns = documents.select_dtypes(include="number").columns.difference(["dataset_row", "text_group"]).tolist()
    labeled = documents.loc[documents["origin"].isin(LABELS)]
    overall = labeled.drop_duplicates(["origin", "text_group"])
    by_genre = labeled.drop_duplicates(["origin", "domain", "text_group"])
    descriptive_table(by_genre, ["domain", "origin"], feature_columns).to_csv(
        eda / "stylometric_features_by_genre_and_origin.csv", float_format="%.5f"
    )
    genres = list(by_genre.groupby("domain"))
    fig, axes = plt.subplots(1, len(genres), figsize=(4.2 * len(genres), 4.5), squeeze=False, layout="constrained")
    for ax, (genre, group) in zip(axes.ravel(), genres):
        class_boxplot(ax, group, "word_tokens", genre.capitalize() or "Unknown genre", "Word tokens per document")
        ax.set_ylim(overall["word_tokens"].min() - 1, overall["word_tokens"].max() + 1)
    fig.suptitle("Document length by origin and genre")
    save_figure(fig, eda, "12_document_length_by_genre")

    mattr_columns = [f"mattr_{size}" for size in MATTR_WINDOWS]
    mattr = overall[["origin", *mattr_columns]].melt("origin", var_name="window", value_name="mattr")
    mattr["window"] = mattr["window"].str.removeprefix("mattr_").astype(int)
    sensitivity = mattr.groupby(["origin", "window"])["mattr"].agg(total="size", available="count", median="median",
                                                                 q25=lambda x: x.quantile(.25), q75=lambda x: x.quantile(.75))
    sensitivity["coverage"] = sensitivity["available"] / sensitivity["total"]
    sensitivity.to_csv(eda / "mattr_window_sensitivity.csv", float_format="%.5f")
    fig, (coverage, distributions) = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    for i, (origin, stats) in enumerate(sensitivity.groupby(level="origin")):
        sizes = stats.index.get_level_values("window")
        coverage.plot(sizes, stats["coverage"], marker=("o", "s")[i], color=COLORS[origin], label=origin)
        offset = (-0.9, 0.9)[i]
        values = [mattr.loc[mattr["origin"].eq(origin) & mattr["window"].eq(n), "mattr"].dropna() for n in sizes]
        result = distributions.boxplot(values, positions=sizes + offset, widths=1.5, manage_ticks=False,
                                       patch_artist=True, medianprops={"color": "#18283C"}, showfliers=False)
        for patch in result["boxes"]:
            patch.set(facecolor=COLORS[origin], alpha=0.55)
    coverage.set(title="MATTR coverage by window size", ylabel="Share of eligible distinct texts", ylim=(0, 1.07))
    coverage.yaxis.set_major_formatter(PercentFormatter(1))
    coverage.legend(frameon=False)
    distributions.set(title="MATTR distributions by window size", ylabel="Moving-average type-token ratio")
    distributions.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in (coverage, distributions):
        ax.set(xlabel="Window size in word tokens", xticks=MATTR_WINDOWS)
    save_figure(fig, eda, "13_mattr_sensitivity")

    correlations = overall[feature_columns].corr(method="spearman")
    correlations.to_csv(eda / "stylometric_spearman_correlations.csv", float_format="%.5f")
    fig, ax = plt.subplots(figsize=(11, 10), layout="constrained")
    values = np.ma.masked_invalid(correlations.to_numpy(dtype=float))
    image = ax.imshow(values, cmap="RdBu", vmin=-1, vmax=1)
    names = correlations.index.str.replace("_", " ")
    ax.set_xticks(range(len(names)), names, rotation=55, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_title("Spearman correlations between stylometric features", pad=12)
    fig.colorbar(image, ax=ax, label="Spearman ρ", shrink=.78)
    save_figure(fig, eda, "14_stylometric_correlations")

    delta = []
    for genre, sample in [("All genres", overall), *genres]:
        for feature in feature_columns:
            ai = sample.loc[sample["origin"].eq("AI"), feature].dropna()
            human = sample.loc[sample["origin"].eq("Human"), feature].dropna()
            effect = 2 * mannwhitneyu(ai, human).statistic / (len(ai) * len(human)) - 1 if len(ai) and len(human) else np.nan
            delta.append((genre, feature, len(ai), len(human), effect))
    pd.DataFrame(delta, columns=["genre", "feature", "ai_n", "human_n", "cliffs_delta_ai_minus_human"]).to_csv(
        eda / "stylometric_effect_sizes.csv", index=False, float_format="%.5f"
    )


def lexical_features(sentences: list[list[str]], content: bool) -> list[str]:
    terms = []
    for sentence in sentences:
        words = [word.casefold().replace("’", "'") for word in sentence]
        terms.extend(word for word in words if not content or word not in ENGLISH_STOP_WORDS)
        terms.extend(f"{left} {right}" for left, right in zip(words, words[1:])
                     if not content or ENGLISH_STOP_WORDS.isdisjoint((left, right)))
    return terms


def term_associations(samples: pd.DataFrame, sentences: pd.Series, content: bool) -> pd.DataFrame:
    counter = CountVectorizer(analyzer=lambda doc: lexical_features(doc, content), min_df=2)
    term_counts = counter.fit_transform(sentences.loc[samples.index])
    words = counter.get_feature_names_out()
    presence = term_counts.astype(bool)
    ai = samples["origin"].eq("AI").to_numpy()
    a, b = np.asarray(presence[ai].sum(axis=0)).ravel(), np.asarray(presence[~ai].sum(axis=0)).ravel()
    c, d = int(ai.sum()) - a, int((~ai).sum()) - b
    total = len(ai)
    cells = np.vstack([a, b, c, d])
    expected = np.vstack([(a + b) * ai.sum(), (a + b) * (~ai).sum(),
                          (c + d) * ai.sum(), (c + d) * (~ai).sum()]) / total
    chi_square = np.sum(np.divide((cells - expected) ** 2, expected,
                                 where=expected > 0, out=np.zeros_like(expected)), axis=0)
    relative = np.divide(cells, expected, where=(cells > 0) & (expected > 0), out=np.ones_like(expected))
    information = np.sum(cells / total * np.log(relative), axis=0)
    tfidf = TfidfTransformer().fit_transform(term_counts)
    return pd.DataFrame({"term": words, "ngram_size": [1 + term.count(" ") for term in words],
                         "document_frequency": a + b, "ai_document_frequency": a, "human_document_frequency": b,
                         "ai_occurrences": np.asarray(term_counts[ai].sum(axis=0)).ravel(),
                         "human_occurrences": np.asarray(term_counts[~ai].sum(axis=0)).ravel(),
                         "ai_avg_tfidf": np.asarray(tfidf[ai].mean(axis=0)).ravel(),
                         "human_avg_tfidf": np.asarray(tfidf[~ai].mean(axis=0)).ravel(),
                         "log_odds_ai_minus_human": np.log((a + .5) / (c + .5)) - np.log((b + .5) / (d + .5)),
                         "mutual_information_nats": information, "chi_square_2x2": chi_square})


def lexical_audit(documents: pd.DataFrame, sentences: pd.Series, eda: Path) -> None:
    labeled = documents.loc[documents["origin"].isin(LABELS)]
    all_genres = labeled.drop_duplicates(["origin", "text_group"])
    by_genre = labeled.drop_duplicates(["origin", "domain", "text_group"])
    results = []
    top_unigrams = []
    for domain, subset in [("All genres", all_genres), *by_genre.groupby("domain")]:
        if subset["origin"].nunique() < 2:
            continue
        for content in (True, False):
            variant = "Content" if content else "All words"
            try:
                terms = term_associations(subset, sentences, content)
            except ValueError as exc:
                if "vocabulary" in str(exc) or "no terms remain" in str(exc).lower():
                    continue
                raise
            results.append(terms.assign(genre=domain, variant=variant))
            unigrams = terms.loc[terms["ngram_size"].eq(1)]
            for origin in LABELS:
                column = f"{origin.lower()}_occurrences"
                top = unigrams.sort_values([column, "term"], ascending=[False, True]).head(15)
                top_unigrams.extend((domain, variant, origin, term, count) for term, count in
                                     zip(top["term"], top[column]) if count)
    if not results:
        return
    summary = pd.concat(results, ignore_index=True)
    summary.to_csv(eda / "term_associations.csv", index=False, float_format="%.7f")
    pd.DataFrame(top_unigrams, columns=["genre", "variant", "origin", "term", "count"]).to_csv(
        eda / "top_unigrams_by_genre_and_origin.csv", index=False
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), layout="constrained")
    for row, variant in enumerate(("Content", "All words")):
        terms = summary.loc[summary["genre"].eq("All genres") & summary["variant"].eq(variant)
                            & summary["document_frequency"].ge(10)]
        for col, origin in enumerate(("AI", "Human")):
            ax = axes[row, col]
            score = "log_odds_ai_minus_human"
            direction = 1 if origin == "AI" else -1
            ranked = terms.assign(strength=terms[score] * direction)
            ranked = ranked.loc[ranked["strength"].gt(0)].nlargest(10, "strength").iloc[::-1]
            ax.barh(ranked["term"], ranked["strength"], color=COLORS[origin])
            ax.set(title=f"{variant} · {origin}-associated terms", xlabel="Smoothed log-odds advantage")
    fig.suptitle("Term associations for distinct texts (at least 10 documents)")
    save_figure(fig, eda, "15_term_log_odds")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for ax, origin in zip(axes, LABELS):
        counts = Counter(word for subset in sentences.loc[all_genres.index[all_genres["origin"].eq(origin)]]
                         for word in lexical_features(subset, True) if " " not in word)
        if counts:
            cloud = WordCloud(width=900, height=550, colormap="viridis", background_color="white", random_state=42)
            ax.imshow(cloud.generate_from_frequencies(counts))
        ax.set_title(f"{origin} · content word frequency")
        ax.set_axis_off()
    save_figure(fig, eda, "16_content_word_clouds")


def refine_classification(documents: pd.DataFrame, sentences: pd.Series, eda: Path) -> None:
    duplicate_and_genre_charts(documents, eda)
    stylometry_by_genre(documents, eda)
    lexical_audit(documents, sentences, eda)
    (eda / "refinement_notes.md").write_text(
        "# AI vs Human EDA refinement\n\n"
        "The revised research question asks how effectively text classifiers distinguish the dataset's Human "
        "and AI labels and which linguistic features account for that discrimination. The generation methods "
        "describe template-based Human data and AI style simulations. A ranking of actual LLMs or conclusions "
        "about detector performance in the wild would require evaluation on independently verified texts.\n\n"
        "Duplicate rates divide excess rows by the original count within each displayed group. Genre analyses "
        "give each distinct normalized text one vote within its recorded origin/model and genre. A normalized "
        "text associated with multiple genres can contribute once to each genre. Overall stylometry uses one "
        "observation per text and origin. MATTR sensitivity reports coverage and distributions across four "
        "window sizes. Spearman correlations use pairwise available observations. Positive Cliff's delta "
        "indicates larger AI values. Sample sizes reflect availability within each comparison.\n\n"
        "Lexical tables use binary term presence for document frequency, smoothed log-odds (0.5 per cell), "
        "mutual information in nats, and Pearson's chi-square on the 2 × 2 table. Average TF-IDF includes "
        "documents without the term. Content bigrams omit pairs containing stopwords. All-word bigrams "
        "retain stopwords. Both sets use adjacent tokens within an approximate sentence. Full-corpus "
        "associations are descriptive. Predictive feature selection belongs inside training folds.\n",
        encoding="utf-8",
    )
