"""Explore the English Quotes representations before clustering."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.utils.extmath import row_norms
from threadpoolctl import threadpool_limits

from quote_preclustering_metrics import (BASELINE, DENSITY_K, QUALITY_K, SEED, UMAP_OPTIONS, UMAP_TRIALS,
                                         density_summary, density_table, fit_umap, geometry_and_linear,
                                         graph_diagnostics, original_rank_data, overlay_diagnostics,
                                         projected_neighbors, projection_quality)
from quote_representations import INDEX_COLUMNS, SELECTED_NAMES, sha256_file, write_json
from quote_similarity import (NORM_TOLERANCE, ROOT, align_main_metadata, artifact_path, checked_row_alignment,
                              cosine_block, csv, load_inputs, overlap_at_k, quote_fields, read_matrix)


STAGE_ROOT = ROOT / "PreClustering"
DEFAULT_OUTPUT = STAGE_ROOT / "Step4"
PRIMARY = ("R03", "R04", "R09", "R11", "R17", "R21")
FOCUS = ("R04", "R11", "R21")
THEMES = ("love", "life", "inspiration", "humor", "books", "philosophy", "friendship", "death")
NAMES = ("harry", "dumbledore", "hermione", "jace", "clary", "tessa", "gandalf", "katniss")
AUTHOR_COUNT, MIN_AUTHOR_QUOTES = 8, 15
HEATMAP_THEMES = ("love", "life", "humor", "books")
HEATMAP_PER_GROUP, RANDOM_HEATMAP_SIZE = 8, 36
EXAMPLES_PER_TAIL = 4
SUBDIRS = ("Validation", "Geometry", "LinearProjections", "UMAP", "MetadataOverlays", "SimilarityHeatmaps",
           "LocalDensity", "NeighborhoodGraphs", "ProjectionQuality", "figures")
STEP3_FILES = ("valid_corpus.csv", "excluded_quotes.csv", "nearest_neighbors.csv.gz", "Neighborhoods/query_metrics.csv.gz",
               "similarity_summary.csv", "neighborhood_summary.csv", "metadata_similarity_summary.csv",
               "representation_agreement.csv", "random_baseline_summary.csv", "linguistic_sensitivity_summary.csv")
LABELS = dict(R03="Unfiltered TF-IDF", R04="Filtered TF-IDF", R09="Filtered TF-IDF + bigrams",
              R11="LSA 100d", R17="GloVe mean", R21="Chunked Sentence-BERT")
SELECTION = {
    "R03": ("R04", "Keeps the unfiltered lexical reference for the effect of stopword removal."),
    "R04": ("R03", "Provides a simple filtered lexical baseline for token overlap and sparsity."),
    "R09": ("R04", "Retains the near-equivalent retrieval comparison to test the geometric effect of bigrams."),
    "R11": ("R12", "Tests the 100-dimensional LSA middle setting with similar retrieval to its alternatives."),
    "R17": ("R19", "Tests concentrated mean-pooled GloVe with stronger thematic retrieval than filtered IDF pooling."),
    "R21": ("R20", "Uses the stronger semantic family and retains the complete saved text coverage for long quotes."),
    "R05": ("R04", "The dialogue trial shows near-identical neighborhoods to R04."),
    "R06": ("R04", "Stemming changes neighbors and modestly improves cross-author retrieval. Keep as a future lexical control."),
    "R07": ("R04", "Lemmatization changes neighbors with a modest retrieval difference. Keep as a future lexical control."),
    "R10": ("R11", "Lower P5 LSA dimensionality provides weaker cross-author tag retrieval."),
    "R12": ("R11", "Higher P5 LSA dimensionality changes neighbors with a small tag-retrieval gain. Keep as a future LSA sensitivity."),
    "R13": ("R11", "Lower-dimensional P10 LSA has weaker cross-author tag retrieval and flagged low-energy rows."),
    "R14": ("R11", "P10 LSA at the same width changes preprocessing with similar cross-author retrieval."),
    "R15": ("R11", "Higher-dimensional P10 LSA has similar retrieval and adds both preprocessing and width changes."),
    "R16": ("R17", "The unfiltered mean pool has weaker cross-author tag retrieval."),
    "R18": ("R16", "Unfiltered IDF pooling keeps a lower thematic retrieval rate than R17."),
    "R19": ("R17", "Filtered IDF weighting changes neighbors with weaker cross-author tag retrieval."),
    "R20": ("R21", "Truncated embeddings give practically identical aggregate retrieval and are a useful long-quote control."),
}


def validate_corpus(index: pd.DataFrame, valid: pd.DataFrame, excluded: pd.DataFrame,
                    zero: pd.DataFrame, low: pd.DataFrame) -> np.ndarray:
    dropped = sorted(set(zero.representation_row) | set(low.representation_row))
    if excluded.representation_row.tolist() != dropped:
        raise ValueError("Step 3 exclusion records differ from the Step 2 zero-vector and low-energy diagnostics.")
    checked_row_alignment(excluded, index.iloc[dropped].reset_index(drop=True))
    for record in excluded.itertuples(index=False):
        zero_ids = set(zero.loc[zero.representation_row.eq(record.representation_row), "representation_id"])
        low_ids = set(low.loc[low.representation_row.eq(record.representation_row), "representation_id"])
        if set(record.zero_representations.split()) != zero_ids or set(record.low_energy_representations.split()) != low_ids:
            raise ValueError(f"Incorrect exclusion sources for canonical quote {record.canonical_quote_id}.")
        reason = "Zero vector" if zero_ids else "Low-energy LSA projection"
        if record.reason != reason:
            raise ValueError(f"Incorrect exclusion reason for canonical quote {record.canonical_quote_id}.")
    main = np.flatnonzero(~index.representation_row.isin(dropped).to_numpy())
    checked_row_alignment(valid, index.iloc[main].reset_index(drop=True))
    return main


def load_step3(step3: Path, inputs):
    manifest_path = artifact_path(step3, "analysis_manifest.json")
    receipt = json.loads(manifest_path.read_text(encoding="utf-8"))
    for name in ("step2_input_identity", "step2_files", "corpus_files"):
        if receipt["settings"].get(name) != inputs.identity[name]:
            raise ValueError(f"The Step 3 receipt does not match the validated {name}.")
    paths = {name: artifact_path(step3, name) for name in STEP3_FILES}
    digests = {name: sha256_file(path) for name, path in paths.items()}
    for name, digest in digests.items():
        if receipt["outputs"].get(name) != digest:
            raise ValueError(f"Step 3 checksum mismatch for {name}.")
    valid = pd.read_csv(paths["valid_corpus.csv"])
    excluded = pd.read_csv(paths["excluded_quotes.csv"], keep_default_na=False)
    main = validate_corpus(inputs.corpus.index, valid, excluded, inputs.zero, inputs.low)
    if len(main) != receipt["main_common_quotes"] or len(inputs.corpus.index) != receipt["original_quotes"]:
        raise ValueError("Step 3 corpus sizes differ from the receipt.")
    digests["analysis_manifest.json"] = sha256_file(manifest_path)
    return paths, digests, valid, excluded, main


def load_ranked_neighbors(paths: dict[str, Path], ids: np.ndarray) -> dict:
    filename = paths["nearest_neighbors.csv.gz"]
    columns = ["representation_id", "query_canonical_id", "neighbor_canonical_id", "rank", "cosine_similarity"]
    chunks = [chunk.loc[chunk.representation_id.isin(PRIMARY)]
              for chunk in pd.read_csv(filename, usecols=columns, chunksize=120_000)]
    edges = pd.concat(chunks, ignore_index=True)
    by_query = pd.read_csv(paths["Neighborhoods/query_metrics.csv.gz"],
                           usecols=["representation_id", "k", "query_canonical_id", "boundary_tied_candidates_omitted"])
    all_results = {}
    for rid in PRIMARY:
        selected = edges.loc[edges.representation_id.eq(rid)].sort_values(["query_canonical_id", "rank"])
        order = np.argsort(ids, kind="stable")
        expected_queries = np.repeat(ids[order], 20)
        if not np.array_equal(selected.query_canonical_id, expected_queries) or \
                not np.array_equal(selected["rank"], np.tile(np.arange(1, 21), len(ids))):
            raise ValueError(f"{rid} needs twenty complete, unique Step 3 ranks for each valid quote.")
        restore = np.argsort(order)
        targets = pd.Index(ids).get_indexer(selected.neighbor_canonical_id).reshape(-1, 20)[restore]
        scores = selected.cosine_similarity.to_numpy().reshape(-1, 20)[restore]
        if (targets < 0).any() or (targets == np.arange(len(ids))[:, None]).any() or \
                (np.diff(np.sort(targets, axis=1), axis=1) == 0).any() or not np.isfinite(scores).all() or \
                (np.abs(scores) > 1).any() or (np.diff(scores, axis=1) > 0).any():
            raise ValueError(f"{rid} includes malformed neighbor IDs or cosine scores.")
        ties = {}
        for k in QUALITY_K:
            counts = by_query.loc[by_query.representation_id.eq(rid) & by_query.k.eq(k)].set_index("query_canonical_id")
            if not counts.index.is_unique or set(counts.index) != set(ids):
                raise ValueError(f"Unmatched Step 3 boundary tie counts for {rid}, k={k}.")
            ties[k] = counts.loc[ids, "boundary_tied_candidates_omitted"].to_numpy()
            if (ties[k] < 0).any():
                raise ValueError(f"Negative boundary tie count for {rid}, k={k}.")
        all_results[rid] = targets, scores, ties
    return all_results


def review_shortlist(paths: dict[str, Path], manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairwise = pd.read_csv(paths["similarity_summary.csv"])
    pairwise = pairwise.loc[pairwise.corpus_scope.eq("Main common corpus")].set_index("representation_id")
    neighborhoods = pd.read_csv(paths["neighborhood_summary.csv"]).query("k == 10").set_index("representation_id")
    thematic = pd.read_csv(paths["random_baseline_summary.csv"]).query("k == 10 and metric == 'shared_tag_precision'")
    observed = thematic.pivot(index="representation_id", columns="mode", values="observed")
    random = thematic.pivot(index="representation_id", columns="mode", values="random_mean")
    pair_groups = pd.read_csv(paths["metadata_similarity_summary.csv"]).query("comparison == 'Author and theme'")
    balanced = pair_groups.pivot(index="representation_id", columns="pair_group", values="length_and_author_balanced_mean")
    agreement = pd.read_csv(paths["representation_agreement.csv"]).query("k == 10")
    by_pair = agreement.set_index(["representation_a", "representation_b"])
    rows = []
    for rid, option in manifest.iterrows():
        peer, rationale = SELECTION.get(rid, (None, "Baseline count representation outside the targeted TF-IDF and dense comparison."))
        if rid == "R08":
            peer, rationale = "R03", "Unfiltered bigrams are covered by the filtered bigram comparison, with weaker thematic retrieval."
        match = by_pair.loc[tuple(sorted((rid, peer))), :] if peer else None
        rows.append(dict(representation_id=rid, name=option["name"], family=option.family, dimensions=option.dimensions,
                         primary=rid in PRIMARY, comparison_id=peer, rationale=rationale,
                         pairwise_mean_cosine=pairwise.at[rid, "mean"], pairwise_std_cosine=pairwise.at[rid, "std"],
                         zero_cosine_pair_fraction=pairwise.at[rid, "zero_similarity_fraction"],
                         top10_reciprocal_share=neighborhoods.at[rid, "reciprocal_edge_fraction"],
                         top10_hub_edge_share=neighborhoods.at[rid, "top_one_percent_hub_edge_share"],
                         all_candidate_tag_precision=observed.at[rid, "All candidates"],
                         all_candidate_uniform_baseline=random.at[rid, "All candidates"],
                         cross_author_tag_precision=observed.at[rid, "Cross-author"],
                         cross_author_uniform_baseline=random.at[rid, "Cross-author"],
                         cross_author_precision_delta=observed.at[rid, "Cross-author"] - observed.at[peer, "Cross-author"] if peer else np.nan,
                         top10_overlap_vs_comparator=match.overlap_mean if peer else np.nan,
                         sampled_pair_spearman_vs_comparator=match.sampled_pair_spearman if peer else np.nan,
                         balanced_theme_minus_author_cosine=balanced.at[rid, "G3 Different authors, shared tags"] -
                         balanced.at[rid, "G2 Same author, no shared tags"]))
    return pd.DataFrame(rows), pairwise


def overlay_groups(meta) -> dict[str, dict[str, np.ndarray]]:
    names = set(SELECTED_NAMES)
    if set(NAMES) != names:
        raise ValueError("The character annotations must match the Step 3 normalized token forms.")
    author = meta.quotes.screened_author
    counts = author.dropna().value_counts().rename_axis("label").reset_index(name="quotes")
    counts = counts.query("quotes >= @MIN_AUTHOR_QUOTES").sort_values(["quotes", "label"], ascending=[False, True])
    return {"Theme": {tag: np.array([tag in labels for labels in meta.tags]) for tag in THEMES},
            "Author": {label: author.eq(label).to_numpy() for label in counts["label"].head(AUTHOR_COUNT)},
            "Character": {name: np.array([name in tokens for tokens in meta.name_sets]) for name in NAMES}}


def save_metadata(out: Path, meta, groups, lengths: np.ndarray) -> None:
    annotations = pd.DataFrame(dict(canonical_quote_id=meta.quotes.canonical_quote_id, word_tokens=lengths,
                                    screened_author=meta.quotes.screened_author,
                                    tags=[" | ".join(sorted(tags)) for tags in meta.tags],
                                    character_names=[" | ".join(sorted(names)) for names in meta.name_sets]))
    counts = []
    for kind, labels in groups.items():
        for label, mask in labels.items():
            annotations[f"{kind.lower()}::{label}"] = mask
            counts.append(dict(annotation_type=kind, annotation=label, quotes=mask.sum(),
                               quotes_with_screened_author=(mask & (meta.authors >= 0)).sum(),
                               distinct_screened_authors=len(set(meta.authors[mask]) - {-1})))
    csv(out / "MetadataOverlays" / "annotations.csv", annotations)
    csv(out / "MetadataOverlays" / "annotation_counts.csv", counts)


def sample_heatmaps(meta, groups) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    ids = meta.quotes.canonical_quote_id.to_numpy()
    tag_samples = [rng.choice(pool, min(HEATMAP_PER_GROUP, len(pool)), replace=False)
                   for t in HEATMAP_THEMES if len(pool := np.flatnonzero(groups["Theme"][t]))]
    tag_rows = set(np.concatenate(tag_samples))
    tags = sorted(tag_rows, key=lambda i: (tuple(t not in meta.tags[i] for t in HEATMAP_THEMES), ids[i]))
    authors = []
    for mask in list(groups["Author"].values())[:4]:
        pool = np.flatnonzero(mask)
        authors.extend(sorted(rng.choice(pool, min(HEATMAP_PER_GROUP, len(pool)), replace=False), key=lambda i: ids[i]))
    random_rows = sorted(rng.choice(len(ids), min(RANDOM_HEATMAP_SIZE, len(ids)), replace=False), key=lambda i: ids[i])
    return {name: np.array(rows, dtype=int) for name, rows in (("Thematic tags", tags), ("Screened authors", authors),
                                                             ("Random corpus", random_rows))}


def density_examples(meta, table, neighbors):
    ten = table.loc[table.k.eq(10)].reset_index(drop=True)
    ids = ten.canonical_quote_id.to_numpy()
    output = []
    for name, direction in (("Dense", 1), ("Isolated", -1)):
        order = np.lexsort((ids, direction * ten.mean_distance.to_numpy(), direction * ten.kth_distance.to_numpy()))
        for i in order[:EXAMPLES_PER_TAIL]:
            output.append(dict(tail=name, **quote_fields(meta, i), kth_distance=ten.kth_distance[i],
                               mean_distance=ten.mean_distance[i], positive_neighbors=ten.positive_neighbors[i],
                               boundary_tied=ten.boundary_tied[i],
                               **quote_fields(meta, neighbors[i, 0], prefix="nearest_")))
    return output


def fit_and_evaluate(matrix, rid, ids, inverse, neighbors, omitted, linear, meta, groups):
    k_ties = {k: counts > 0 for k, counts in omitted.items()}
    coordinates, parameters, quality, sensitivity, overlays = [], [], [], [], []
    baseline_neighbors = None
    lengths = meta.quotes.word_tokens.to_numpy()

    def record(method, trial, points, params):
        coordinates.append(pd.DataFrame(dict(representation_id=rid, method=method, trial=trial,
                                               canonical_quote_id=ids, x=points[:, 0], y=points[:, 1])))
        parameters.append(dict(representation_id=rid, method=method, trial=trial, **params))
        projected = projected_neighbors(points, ids)
        metrics = projection_quality(neighbors, inverse, projected, k_ties)
        quality.extend(dict(representation_id=rid, method=method, trial=trial, **row) for row in metrics)
        return projected, metrics

    record(linear[0]["linear_method"], "Baseline", linear[2],
           dict(n_components=2, centered=linear[0]["centered"], solver=linear[0]["solver"],
                random_state=SEED if not linear[0]["centered"] else None,
                n_iter=15 if not linear[0]["centered"] else None))
    for trial in UMAP_TRIALS if rid in FOCUS else (BASELINE,):
        count, distance, seed = trial
        label = "Baseline" if trial == BASELINE else (
            f"Neighbors {count}" if count != BASELINE[0] else f"Min dist {distance:g}" if distance != BASELINE[1] else f"Seed {seed}")
        points = fit_umap(matrix, trial)
        projected, metrics = record("UMAP", label, points, dict(**UMAP_OPTIONS, n_neighbors=count,
                                                                 min_dist=distance, random_state=seed))
        if trial == BASELINE:
            baseline_neighbors = projected
            for space, ranks in (("Original cosine", neighbors), ("UMAP Euclidean", projected)):
                overlays.extend(dict(representation_id=rid, space=space, **row)
                                for row in overlay_diagnostics(meta, groups, ranks))
                length_delta = np.abs(np.log1p(lengths)[:, None] - np.log1p(lengths[ranks[:, :10]]))
                overlays.append(dict(representation_id=rid, space=space, annotation_type="Length", annotation="Word tokens",
                                     queries=len(ids), neighbor_length_spearman=spearmanr(lengths, np.median(lengths[ranks[:, :10]], axis=1)).statistic,
                                     mean_neighbor_absolute_log_length_difference=length_delta.mean()))
        if rid in FOCUS:
            for row in metrics:
                k = row["k"]
                values = overlap_at_k(baseline_neighbors, projected, k)
                sensitivity.append(dict(representation_id=rid, trial=label, n_neighbors=count, min_dist=distance,
                                        random_state=seed, **row, baseline_projection_overlap=values.mean(),
                                        baseline_projection_overlap_p10=np.quantile(values, .1)))
    return coordinates, parameters, quality, sensitivity, overlays


def analyze(out, inputs, paths, valid, main, shortlist, pairwise):
    ids = valid.canonical_quote_id.to_numpy()
    meta, _ = align_main_metadata(inputs, main)
    if not np.array_equal(meta.quotes.canonical_quote_id, ids):
        raise ValueError("Quote metadata must align with the Step 3 valid corpus.")
    groups = overlay_groups(meta)
    lengths = meta.quotes.word_tokens.to_numpy()
    save_metadata(out, meta, groups, lengths)
    samples = sample_heatmaps(meta, groups)
    rank_sources = load_ranked_neighbors(paths, ids)
    inclusive_layout = np.flatnonzero(~inputs.corpus.index.representation_row.isin(inputs.zero.representation_row))
    dense_layout = len(inclusive_layout), np.searchsorted(inclusive_layout, main)
    sample_records = [dict(sample=name, position=position, **quote_fields(meta, i))
                      for name, rows in samples.items() for position, i in enumerate(rows)]
    csv(out / "SimilarityHeatmaps" / "sample_rows.csv", sample_records)
    geometry, spectra, validation, heatmaps = [], [], [], []
    coords, params, qualities, sensitivities, overlays = [], [], [], [], []
    distances, distance_stats, examples, graph, degrees, edge_dist = [], [], [], [], [], []
    for rid in PRIMARY:
        start = perf_counter()
        matrix = read_matrix(inputs.matrix_paths[rid])
        dimensions = inputs.manifest.at[rid, "dimensions"]
        if matrix.shape != (len(inputs.corpus.index), dimensions):
            raise ValueError(f"{rid} does not match its saved dimensions or row count.")
        matrix = matrix[main]
        vector_data = matrix.data if sparse.issparse(matrix) else matrix
        norm_error = np.max(np.abs(row_norms(matrix.astype(np.float64)) - 1))
        if not np.isfinite(vector_data).all() or not np.isfinite(norm_error) or norm_error > NORM_TOLERANCE:
            raise ValueError(f"{rid} contains invalid or non-unit common vectors.")
        neighbors, scores, omitted = rank_sources[rid]
        inverse, omitted[15] = original_rank_data(matrix, ids, neighbors, scores,
                                                  None if sparse.issparse(matrix) else dense_layout)
        validation.append(dict(representation_id=rid, matrix_file=inputs.manifest.at[rid, "matrix_file"],
                               matrix_sha256=inputs.manifest.at[rid, "matrix_sha256"], valid_quotes=len(ids),
                               dimensions=dimensions, maximum_unit_norm_error=norm_error,
                               verified_step3_neighbor_edges=neighbors.size))
        linear = geometry_and_linear(matrix)
        geometry.append(dict(representation_id=rid, **linear[0], mean_pairwise_cosine=pairwise.at[rid, "mean"],
                             pairwise_cosine_std=pairwise.at[rid, "std"],
                             zero_pair_fraction=pairwise.at[rid, "zero_similarity_fraction"]))
        spectra.append(linear[1].assign(representation_id=rid))
        for name, rows in samples.items():
            scores_sample = cosine_block(matrix[rows])
            np.fill_diagonal(scores_sample, 1)
            heatmaps.append(pd.DataFrame(dict(representation_id=rid, sample=name,
                                               row_position=np.repeat(np.arange(len(rows)), len(rows)),
                                               column_position=np.tile(np.arange(len(rows)), len(rows)),
                                               cosine_similarity=scores_sample.ravel())))
        local = density_table(ids, scores, omitted)
        distances.append(local.assign(representation_id=rid))
        distance_stats.extend(dict(representation_id=rid, **row) for row in density_summary(local, lengths))
        examples.extend(dict(representation_id=rid, **row) for row in density_examples(meta, local, neighbors))
        for destination, rows in zip((graph, degrees, edge_dist), graph_diagnostics(neighbors, scores, omitted, meta)):
            destination.extend(dict(representation_id=rid, **row) for row in rows)
        fit_result = fit_and_evaluate(matrix, rid, ids, inverse, neighbors, omitted, linear, meta, groups)
        for destination, rows in zip((coords, params, qualities, sensitivities, overlays), fit_result):
            destination.extend(rows)
        print(f"Completed {rid} in {perf_counter() - start:.1f} s", flush=True)

    for name, rows in {
        "Validation/representation_validation.csv": validation,
        "representation_shortlist.csv": shortlist,
        "geometry_summary.csv": geometry,
        "Geometry/component_spectra.csv": pd.concat(spectra, ignore_index=True),
        "projection_coordinates.csv": pd.concat(coords, ignore_index=True),
        "projection_parameters.csv": params,
        "projection_quality.csv": qualities,
        "umap_sensitivity.csv": sensitivities,
        "MetadataOverlays/annotation_neighborhoods.csv": overlays,
        "SimilarityHeatmaps/sample_cosines.csv": pd.concat(heatmaps, ignore_index=True),
        "LocalDensity/quote_distances.csv": pd.concat(distances, ignore_index=True),
        "LocalDensity/dense_and_isolated_examples.csv": examples,
        "local_density_summary.csv": distance_stats,
        "graph_diagnostics.csv": graph,
        "NeighborhoodGraphs/degree_distributions.csv": degrees,
        "NeighborhoodGraphs/edge_cosine_histograms.csv": edge_dist,
    }.items():
        csv(out / name, rows)


def verified_outputs(out: Path, settings: dict, include_figures: bool = True) -> bool:
    manifest = out / "analysis_manifest.json"
    if not manifest.is_file():
        return False
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    outputs = saved.get("outputs", {})
    return saved.get("settings") == settings and "projection_coordinates.csv" in outputs and all(
        (out / name).is_file() and sha256_file(out / name) == digest
        for name, digest in outputs.items() if include_figures or not name.startswith("figures/"))


def run(args) -> None:
    out = args.output_dir.resolve()
    protected = (ROOT.parent / "AIhuman", ROOT / "Representation", ROOT / "RepresentationAnalysis", ROOT / "EDA",
                 ROOT / "DataPreparation", ROOT / "Preprocessing", args.step2_dir, args.step3_dir,
                 args.prepared_dir, args.preprocessing_dir)
    if any(out.is_relative_to(path.resolve()) or path.resolve().is_relative_to(out) for path in protected):
        raise ValueError("Step 4 analysis must have a separate output directory from the protected project artifacts.")
    if out.is_relative_to(ROOT.parent.resolve()) and not out.is_relative_to(STAGE_ROOT.resolve()):
        raise ValueError("Use a folder under output/Authors/PreClustering for in-project Step 4 outputs.")
    inputs = load_inputs(args.step2_dir, args.prepared_dir, args.preprocessing_dir)
    paths, digests, valid, excluded, main = load_step3(args.step3_dir, inputs)
    script_root = Path(__file__).resolve().parent
    sources = ("quote_preclustering.py", "quote_preclustering_metrics.py", "quote_preclustering_figures.py",
               "quote_preclustering_report.py", "quote_similarity.py", "quote_similarity_metadata.py",
               "quote_representations.py", "author.py")
    scripts = {name: sha256_file(script_root / name) for name in sources}
    settings = dict(**inputs.identity, step3_files=digests, step4_code=scripts,
                    versions_step4={package: version(package) for package in
                                    ("numpy", "pandas", "scipy", "scikit-learn", "umap-learn", "numba",
                                     "pynndescent", "matplotlib", "threadpoolctl")},
                    platform=platform.platform(), python=platform.python_version(), seed=SEED, numerical_threads=4,
                    primary=list(PRIMARY), sensitivity_representations=list(FOCUS),
                    umap_trials=[list(values) for values in UMAP_TRIALS], umap_parameters=UMAP_OPTIONS,
                    quality_k=list(QUALITY_K), density_k=list(DENSITY_K), theme_tags=list(THEMES),
                    character_tokens=list(NAMES))
    if args.reuse and verified_outputs(out, settings):
        print(f"Reused verified Step 4 analysis at {out}")
        return
    if args.figures_only and not verified_outputs(out, settings, include_figures=False):
        raise ValueError("Figure regeneration requires current, verified Step 4 tables. Run the full analysis first.")
    for subdir in SUBDIRS:
        (out / subdir).mkdir(parents=True, exist_ok=True)
    receipt = out / "analysis_manifest.json"
    if not args.figures_only:
        receipt.unlink(missing_ok=True)
        csv(out / "Validation" / "valid_corpus.csv", valid)
        csv(out / "Validation" / "excluded_quotes.csv", excluded)
        names = pd.read_csv(paths["linguistic_sensitivity_summary.csv"]).query("representation_id in @PRIMARY")
        csv(out / "Validation" / "step3_linguistic_summary.csv", names)
        shortlist, pairwise = review_shortlist(paths, inputs.manifest)
        print(f"Validated {len(valid):,} common quotes and {len(excluded)} exclusions. Fitting projections.", flush=True)
        with threadpool_limits(limits=4):
            analyze(out, inputs, paths, valid, main, shortlist, pairwise)
        from quote_preclustering_report import write_reports

        write_reports(out)
    from quote_preclustering_figures import save_preclustering_figures

    save_preclustering_figures(out)
    output_hashes = {path.relative_to(out).as_posix(): sha256_file(path) for path in sorted(out.rglob("*"))
                     if path.is_file() and path != receipt}
    write_json(receipt, dict(settings=settings, original_quotes=len(inputs.corpus.index), valid_quotes=len(main),
                             excluded_quotes=len(excluded), outputs=output_hashes))
    print(f"Saved English Quotes Step 4 to {out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step2-dir", type=Path, default=ROOT / "Representation" / "Step2")
    parser.add_argument("--step3-dir", type=Path, default=ROOT / "RepresentationAnalysis" / "Step3")
    parser.add_argument("--prepared-dir", type=Path, default=ROOT / "DataPreparation")
    parser.add_argument("--preprocessing-dir", type=Path, default=ROOT / "Preprocessing")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--reuse", action="store_true", help="Reuse a complete analysis with verified input and output hashes.")
    modes.add_argument("--figures-only", action="store_true", help="Redraw figures from verified Stage 4 tables.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
