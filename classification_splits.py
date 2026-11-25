"""Audit candidate text families, freeze group splits, and measure leakage on development data."""

from hashlib import sha256
from pathlib import Path
import re

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from ai_human import LABELS, save_figure, text_key


RAW_THRESHOLD = 0.90
WEEKDAY = re.compile(r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b")
NUMBER = re.compile(r"\b\d+(?:[.,]\d+)*\b")


def template_signature(text: str, hint: str) -> str:
    # A template match requires an observed topic slot. Labels and generator names play no role.
    topic = text_key(hint)
    if not topic:
        return ""
    masked, matches = re.subn(rf"(?<!\w){re.escape(topic)}(?!\w)", "<topic>", text)
    if not matches:
        return ""
    masked = NUMBER.sub("<number>", WEEKDAY.sub("<weekday>", masked)).replace("’", "'").replace("‘", "'")
    return sha256(masked.encode("utf-8")).hexdigest()[:20]


def component_ids(ids: pd.Index, edges: pd.DataFrame) -> pd.Series:
    locations = pd.Series(np.arange(len(ids)), index=ids)
    left = edges["left_text_group"].map(locations)
    right = edges["right_text_group"].map(locations)
    valid = left.notna() & right.notna()
    graph = coo_matrix((np.ones(valid.sum(), dtype=bool), (left[valid].astype(int), right[valid].astype(int))),
                       shape=(len(ids), len(ids))).tocsr()
    _, components = connected_components(graph, directed=False)
    groups = pd.Series(components, index=ids)
    first_member = pd.Series(ids, index=ids).groupby(groups).min()
    return groups.map(first_member).astype(int).map(lambda value: f"F{value:04d}")


def group_families(data: pd.DataFrame, rows: pd.DataFrame, pairs: pd.DataFrame, eda: Path, output: Path) -> pd.Series:
    ids = pd.Index(data["text_group"].astype(int))
    signatures = rows[["text_group", "template_signature"]].loc[rows["template_signature"].ne("")].drop_duplicates()
    signatures["left_text_group"] = signatures.groupby("template_signature")["text_group"].transform("min")
    template_edges = signatures.rename(columns={"text_group": "right_text_group"})
    template_edges = template_edges.loc[template_edges["left_text_group"].ne(template_edges["right_text_group"])]
    template_edges.to_csv(eda / "template_signature_links.csv", index=False)

    cutoff = pairs.loc[pairs["cosine_similarity"].ge(RAW_THRESHOLD)]
    union = pd.concat([cutoff, template_edges], ignore_index=True)
    primary = component_ids(ids, union)
    by_signature = component_ids(ids, template_edges)
    left_signatures = cutoff["left_text_group"].map(by_signature)
    right_signatures = cutoff["right_text_group"].map(by_signature)
    comparable_edges = left_signatures.notna() & right_signatures.notna()
    pd.Series({"texts_in_prepared_corpus": len(data),
               "texts_with_detected_topic_slot": signatures["text_group"].nunique(),
               "raw_links_between_prepared_texts": int(comparable_edges.sum()),
               "raw_links_agreeing_with_signature_families": int((comparable_edges & left_signatures.eq(right_signatures)).sum())},
              name="count").to_csv(eda / "template_link_agreement.csv", index_label="measure")
    summaries, distributions = [], []
    for name, edges in [("Raw cosine ≥ 0.90", cutoff), ("Raw cosine ≥ 0.92", pairs.loc[pairs["cosine_similarity"].ge(.92)]),
                        ("Raw cosine ≥ 0.95", pairs.loc[pairs["cosine_similarity"].ge(.95)]),
                        ("Topic-slot signatures", template_edges), ("Union used for splitting", union)]:
        memberships = component_ids(ids, edges)
        sizes = memberships.value_counts()
        summaries.append((name, len(sizes), int(sizes.max()), int(sizes.eq(1).sum()), int(sizes[sizes.gt(1)].sum())))
        distributions.extend((name, size, count) for size, count in sizes.value_counts().sort_index().items())
    sensitivity = pd.DataFrame(summaries, columns=["grouping", "families", "largest_family", "singleton_families",
                                                   "texts_in_multitext_families"])
    sensitivity.to_csv(eda / "family_grouping_sensitivity.csv", index=False)
    pd.DataFrame(distributions, columns=["grouping", "family_size", "families"]).to_csv(
        eda / "family_size_distributions.csv", index=False
    )

    keys = data.set_index("text_group")["text_content"].map(text_key)
    vectors = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False, dtype=np.float32).fit_transform(keys)
    key_positions = pd.Series(np.arange(len(keys)), index=keys.index)
    with_family = data.assign(family_id=data["text_group"].map(primary))
    profile = []
    for family, sample in with_family.groupby("family_id"):
        member_ids = sample["text_group"].to_numpy()
        n = len(member_ids)
        minimum = median = fraction_above_threshold = np.nan
        weakest_left = weakest_right = None
        if n > 1:
            indexes = key_positions.loc[member_ids].to_numpy()
            similarity = (vectors[indexes] @ vectors[indexes].T).toarray()
            lower, upper = np.triu_indices(n, k=1)
            scores = similarity[lower, upper]
            weakest = int(np.argmin(scores))
            weakest_left, weakest_right = int(member_ids[lower[weakest]]), int(member_ids[upper[weakest]])
            minimum, median = float(scores[weakest]), float(np.median(scores))
            fraction_above_threshold = float(np.mean(scores >= RAW_THRESHOLD))
        sample_signatures = rows.loc[rows["text_group"].isin(member_ids) & rows["template_signature"].ne(""),
                                    "template_signature"]
        profile.append((family, n, " | ".join(sorted(sample["origin"].unique())),
                        " | ".join(sorted(sample["model_display"].unique())), sample_signatures.nunique(),
                        minimum, median, fraction_above_threshold, weakest_left, weakest_right))
    profiles = pd.DataFrame(profile, columns=["family_id", "distinct_texts", "origins", "recorded_models", "topic_signatures",
                                              "minimum_raw_cosine", "median_raw_cosine", "share_pairs_at_0_90",
                                              "weakest_left_text_group", "weakest_right_text_group"])
    profiles[["weakest_left_text_group", "weakest_right_text_group"]] = profiles[[
        "weakest_left_text_group", "weakest_right_text_group"]].astype("Int64")
    profiles = profiles.sort_values(["distinct_texts", "family_id"], ascending=[False, True])
    profiles.to_csv(eda / "candidate_family_audit.csv", index=False, float_format="%.6f")
    rows[["dataset_row", "text_id", "text_group", "template_signature"]].assign(
        family_id=rows["text_group"].map(primary)
    ).to_csv(output / "text_family_membership.csv", index=False)

    fig, (ax, cohesion) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for name in ("Raw cosine ≥ 0.90", "Union used for splitting"):
        histogram = pd.DataFrame(distributions, columns=["grouping", "size", "count"])
        points = histogram.loc[histogram["grouping"].eq(name)]
        ax.scatter(points["size"], points["count"], s=24, alpha=.8, label=name)
    ax.set(title="Candidate family size distribution", xlabel="Distinct texts in family", ylabel="Number of families",
           yscale="log")
    ax.legend(frameon=False)
    linked = profiles.loc[profiles["distinct_texts"].gt(1)]
    cohesion.scatter(linked["distinct_texts"], linked["minimum_raw_cosine"], color="#137D79", alpha=.65)
    cohesion.axhline(.9, linestyle="--", color="#60758E", linewidth=1, label="Raw-link cutoff")
    cohesion.set(title="Weakest pair in each merged family", xlabel="Distinct texts in family", ylabel="Minimum raw cosine")
    cohesion.legend(frameon=False)
    save_figure(fig, eda, "11_candidate_family_sizes_and_cohesion")
    return primary


def freeze_group_splits(data: pd.DataFrame) -> pd.DataFrame:
    # Choose the fold closest to a 20% holdout and to the overall class share using label counts only.
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    label = data["origin"].eq("AI").to_numpy()
    groups = data["family_id"].to_numpy()
    candidates = list(splitter.split(data, label, groups))
    dev, holdout = min(candidates, key=lambda pair: np.inf if len(np.unique(label[pair[1]])) != 2 else
                       abs(len(pair[1]) / len(data) - .20) + abs(np.mean(label[pair[1]]) - label.mean()))
    if len(np.unique(label[holdout])) != 2 or len(np.unique(label[dev])) != 2:
        raise ValueError("The candidate family groups do not support a holdout containing both classes.")
    frame = pd.DataFrame({"text_group": data["text_group"], "family_id": data["family_id"], "origin": data["origin"],
                          "model_display": data["model_display"], "domain": data["domain"],
                          "partition": "Development", "development_fold": pd.Series(pd.NA, index=data.index, dtype="Int64")})
    frame.iloc[holdout, frame.columns.get_loc("partition")] = "Held-out test"
    development = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=43)
    for fold, (train, validation) in enumerate(development.split(data.iloc[dev], label[dev], groups[dev]), 1):
        if len(np.unique(label[dev][validation])) != 2 or len(np.unique(label[dev][train])) != 2:
            raise ValueError(f"Development fold {fold} lacks one of the class labels.")
        frame.iloc[dev[validation], frame.columns.get_loc("development_fold")] = fold
    assert frame.groupby("family_id")["partition"].nunique().max() == 1
    assert frame.groupby("family_id")["development_fold"].nunique().max() == 1
    assert frame.loc[frame["partition"].eq("Development"), "development_fold"].notna().all()
    return frame


def leakage_diagnostic(rows: pd.DataFrame, clean: pd.DataFrame, split: pd.DataFrame, output: Path) -> None:
    """Compare protocols on a shared development test subset and matched training class counts."""
    output.mkdir(parents=True, exist_ok=True)
    dev = clean.merge(split[["text_group", "partition", "development_fold"]], on="text_group")
    dev = dev.loc[dev["partition"].eq("Development")]
    raw = rows.loc[rows["text_group"].isin(dev["text_group"])].copy()
    statistics, predictions = [], []
    for fold in sorted(dev["development_fold"].unique()):
        in_fold = dev["development_fold"].eq(fold)
        for seed in range(42, 47):
            test = dev.loc[in_fold].groupby("origin", group_keys=False).sample(frac=.5, random_state=seed)
            if test["origin"].nunique() != 2:
                raise ValueError("The shared diagnostic test subset needs at least one sample per class.")
            protocols = {
                "E1 Original rows": raw.loc[~raw["dataset_row"].isin(test["dataset_row"])],
                "E2 Distinct texts": dev.loc[~dev["text_group"].isin(test["text_group"])],
                "E3 Family holdout": dev.loc[~in_fold],
            }
            train_counts = pd.concat([pool["origin"].value_counts() for pool in protocols.values()], axis=1)
            train_counts = train_counts.fillna(0).min(axis=1).astype(int)
            for name, pool in protocols.items():
                train = pd.concat([pool.loc[pool["origin"].eq(origin)].sample(n=int(n), random_state=seed)
                                   for origin, n in train_counts.items()])
                model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), LinearSVC(random_state=seed))
                model.fit(train["text_content"], train["origin"])
                predicted = model.predict(test["text_content"])
                score = model.decision_function(test["text_content"])
                ref = test["origin"]
                # LinearSVC scores refer to classes_[1]. Orient them toward the AI label for AUC.
                ai_scores = score if model.classes_[1] == "AI" else -score
                exact_overlap = int(test["text_group"].isin(train["text_group"]).sum())
                group_overlap = int(test["family_id"].isin(train["family_id"]).sum())
                statistics.append((fold, seed, name, len(train), len(test), exact_overlap, group_overlap,
                                   accuracy_score(ref, predicted), balanced_accuracy_score(ref, predicted),
                                   f1_score(ref, predicted, average="macro"), roc_auc_score(ref.eq("AI"), ai_scores)))
                predictions.extend((fold, seed, name, row_id, true, pred) for row_id, true, pred in
                                   zip(test["text_group"], ref, predicted))
    scores = pd.DataFrame(statistics, columns=["development_fold", "seed", "protocol", "training_rows", "test_texts", "test_exact_overlap",
                                               "test_family_overlap", "accuracy", "balanced_accuracy", "macro_f1", "roc_auc"])
    scores.to_csv(output / "leakage_diagnostic_runs.csv", index=False, float_format="%.6f")
    pd.DataFrame(predictions, columns=["development_fold", "seed", "protocol", "text_group", "origin", "predicted_origin"]).to_csv(
        output / "leakage_diagnostic_predictions.csv", index=False
    )
    fold_scores = scores.groupby(["development_fold", "protocol"])[["accuracy", "macro_f1", "roc_auc",
                                                                     "test_exact_overlap", "test_family_overlap"]].mean()
    fold_scores.to_csv(output / "leakage_diagnostic_by_fold.csv", float_format="%.5f")
    result = fold_scores.groupby("protocol").agg(mean_macro_f1=("macro_f1", "mean"), sd_macro_f1=("macro_f1", "std"),
                                                 mean_exact_overlap=("test_exact_overlap", "mean"),
                                                 mean_family_overlap=("test_family_overlap", "mean"))
    result.to_csv(output / "leakage_diagnostic_summary.csv", float_format="%.5f")
    fig, ax = plt.subplots(figsize=(9, 4.6), layout="constrained")
    result["mean_macro_f1"].plot.bar(yerr=result["sd_macro_f1"], ax=ax, rot=0, color=["#B35328", "#60758E", "#137D79"],
                                     ylim=(0, 1.08), capsize=5)
    ax.bar_label(ax.containers[-1], fmt="%.3f", padding=4)
    ax.set(title="Leakage diagnostic on matched development tests", ylabel="Mean macro-F1 (± SD across 5 folds)", xlabel="")
    save_figure(fig, output, "development_leakage_comparison")
    (output / "leakage_diagnostic_notes.md").write_text(
        "# Development-only leakage diagnostic\n\n"
        "Within each development fold, five seeds sample half of each label as a common test set for all three protocols. "
        "E1 excludes those test rows, E2 excludes their normalized texts, and E3 excludes all families assigned "
        "to the fold. Sampling matches training class counts across protocols. The same word unigram/bigram TF-IDF "
        "and LinearSVC configuration is fitted separately on each training sample. The summary uses equal-weight fold means. "
        "Variation across folds is descriptive. The frozen held-out partition stays outside the diagnostic.\n",
        encoding="utf-8",
    )


def prepare_classification(raw: pd.DataFrame, documents: pd.DataFrame, near_pairs: pd.DataFrame,
                           eda: Path, output: Path, diagnostic: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    output.mkdir(parents=True, exist_ok=True)
    rows = documents.dropna(subset="text_group").copy()
    rows["text_group"] = rows["text_group"].astype(int)
    original_text = raw.reset_index(drop=True)["text_content"]
    rows["text_content"] = (rows["dataset_row"] - 1).map(original_text).str.strip()
    labels_per_key = rows.groupby("text_group")["origin"].nunique()
    rows = rows.loc[rows["origin"].isin(LABELS) & rows["text_group"].map(labels_per_key).eq(1)].copy()
    rows["template_signature"] = [template_signature(text_key(text), topic) for text, topic in
                                  zip(rows["text_content"], rows["topic_hint"])]
    clean = rows.drop_duplicates("text_group").reset_index(drop=True).copy()
    audit = rows.groupby("text_group").agg(original_rows=("dataset_row", "size"),
                                             recorded_domains=("domain", lambda vals: " | ".join(sorted(set(vals)))),
                                             recorded_models=("model_display", lambda vals: " | ".join(sorted(set(vals)))))
    clean = clean.join(audit, on="text_group")
    family = group_families(clean, rows, near_pairs, eda, output)
    clean["family_id"] = clean["text_group"].map(family)
    rows["family_id"] = rows["text_group"].map(family)
    split = freeze_group_splits(clean)
    clean.to_csv(output / "classification_clean.csv", index=False)
    split.to_csv(output / "group_splits.csv", index=False)
    split.groupby(["partition", "origin", "model_display"]).agg(
        texts=("text_group", "size"), families=("family_id", "nunique")
    ).to_csv(output / "split_balance.csv")
    split.loc[split["partition"].eq("Development")].groupby(["development_fold", "origin", "model_display"]).agg(
        texts=("text_group", "size"), families=("family_id", "nunique")
    ).to_csv(output / "development_fold_balance.csv")
    (output / "protocol.md").write_text(
        "# Data preparation and partition protocol\n\n"
        f"The corpus contains {len(clean):,} distinct texts with consistent origin labels and word tokens. "
        "The first eligible row supplies the text and per-document features. All eligible source rows are mapped "
        "to their family in `text_family_membership.csv`. The audit retains distinct genres and recorded models "
        "for texts with multiple observations.\n\n"
        f"The split uses {clean['family_id'].nunique():,} candidate families formed by taking the union of "
        "character 3–5 gram TF-IDF cosine links at 0.90 and exact topic-slot signatures. The signature replaces "
        "a verbatim `topic_hint` span plus weekday and numeric fields after whitespace and case normalization. "
        "Topic metadata serve only to detect repeated text structure. The EDA tables report size sensitivity, "
        "within-component minimum and median raw cosine, and the weakest pair in each component for inspection. "
        "Transitive components intentionally err toward keeping possible repeats together. These are candidate "
        "families inferred from the text and slot metadata.\n\n"
        "One of five seeded stratified group folds becomes the frozen held-out partition, based on distance "
        "from 20% of documents and the overall AI share. A second seed assigns five development folds. "
        "Use only development folds for training, feature selection, and tuning. The predictive inputs are raw "
        "text and features computed from text. Keep origin, domain, IDs, topics, source model, generation method, "
        "and family metadata out of predictive feature matrices.\n",
        encoding="utf-8",
    )
    leakage_diagnostic(rows, clean, split, diagnostic)
    return clean, split
