"""Write the Step 4 methodology and measured findings in English."""

from pathlib import Path

import pandas as pd


def markdown_table(headers, rows) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def methodology(out: Path, valid, excluded) -> None:
    text = f"""# English Quotes · Step 4 methodology

## Corpus and source artifacts

This study uses the ordered Step 3 common corpus of {len(valid):,} quotes. The exclusions are canonical IDs {', '.join(map(str, excluded.canonical_quote_id))}. The Step 2 manifest resolves matrix paths. The loader verifies the prepared and preprocessing fingerprints, row order, matrix checksums and family receipts. The Step 3 receipt must identify the same Step 2 files and corpus. Each consumed Step 3 artifact is checked against its recorded SHA-256. Step 4 checks the retained matrix rows for finite values and unit L2 norms, verifies all selected Step 3 top-20 IDs and scores, and keeps the original three exclusions. No embedding models or clustering algorithms are loaded.

## Geometry and projections

- Step 3 supplies the mean, standard deviation and zero share of unordered pairwise cosines. The mean direction is the normalized arithmetic mean of the stored L2 rows. We report the norm of the mean and each quote's cosine to that direction. These are related directional statistics. For unit rows the mean direction cosine equals the mean-vector norm, and the squared norm equals (1 + (n − 1) × pairwise mean cosine) / n. Centered covariance structure supplies a separate diagnostic.
- Dense maps use full, unwhitened PCA on a local float64 copy. PCA centers the data and reports eigenvalues of the sample covariance, normalized by total centered variance. Effective rank is exp(−sum(p × log(p))) with p the positive covariance eigenvalues divided by their sum. Tiny or zero weights contribute negligibly.
- Sparse maps use randomized two-component Truncated SVD with seed 42 and 15 power iterations on uncentered sparse input. The plot reports projected variance summed over the first two axes divided by total feature variance. A separate 40-component approximation plots squared singular values divided by total squared Frobenius norm. This is a partial uncentered energy spectrum. Effective rank is omitted for sparse inputs because the complete centered spectrum was not estimated.
- UMAP fits each saved representation directly with cosine distance. Sparse inputs stay in CSR format. The baseline uses 15 neighbors, min_dist 0.1, seed 42, spectral initialization, 500 epochs, one UMAP job and the UMAP 0.6 legacy layout option. The output geometry is Euclidean. The parameter table and manifest list explicit options, package versions, platform and all trials. UMAP's own cosine graph is built by the installed package on feature inputs. Original-space graph metrics independently use the saved Step 3 ranks.
- R04, R11 and R21 vary one setting at a time around the baseline. Neighbor counts are 5, 15, 30 and 50, min_dist values are 0.1 and 0.5, and seeds are 42–44. We compare fitted maps using Euclidean neighbor sets. Raw axes have arbitrary position and orientation across fits.

## Metadata and matched samples

Authors, themes and character flags enter only after the fit. Tags use the prepared normalized multi-label sets. The requested inspirational tag is represented by the existing normalized label `inspiration`. Author overlays use the eight most frequent screened authors with at least 15 valid quotes. Character highlights use exact normalized P4 tokens. Original lengths count P0 word tokens. Length colors use a logarithmic scale.

For each annotation, the neighborhood table reports directed top-10 edges and a uniform all-corpus reference with self excluded. The same-author name comparison conditions on edges with both screened identities known and matching. Its uniform reference draws from the query's screened author with the query removed and weights each query by its observed number of same-author edges. Thin groups are descriptive. Tag and author metadata rates have explicit eligible denominators.

Heatmaps use seed 42 and the same canonical IDs and order within each sample across representations. We draw up to eight quotes independently from each of four tag pools (love, life, humor and books), deduplicate the union, and order by the four-label membership signature and then canonical ID. Membership strips show each of the selected tags independently. The author sample draws up to eight quotes for each of the four most represented screened authors, ordered by author frequency group and then ID. The random sample contains 36 quotes ordered by ID. Every heatmap uses cosine limits from −1 to 1. Only sampled similarity submatrices are exported.

## Neighborhood distances and graphs

Local distances are 1 − cosine. For k=5, 10, 15 and 20 the per-quote table includes kth and mean distance, quantiles 10/50/90%, positive and zero counts, and whether an equal-scoring candidate was omitted at the boundary. The analysis uses the verified Step 3 top-20 edges. Step 3 supplies tie counts for k=5, 10 and 20. The k=15 count uses all eligible original-space scores. We use Spearman correlations for length versus distance. Tail examples use k=10 and deterministic order by kth distance, mean top-10 distance, then canonical ID.

Directed KNN includes one edge per ranked source-target pair. Mutual KNN uses one undirected edge for each reciprocal pair. Reciprocal share uses the number of directed edges with a reverse edge divided by all directed edges under the same filter. Component summaries are weakly connected for directed graphs and connected for mutual graphs. Isolates have no incident edges. The positive-only graph drops edges with cosine ≤ 0 from the existing lists. Boundary tie counts indicate ambiguity even when all adjacent edges are positive. Metadata rates exclude edges where either tag set is empty or either screened author is missing, for their respective denominator. Connected components describe graph connectivity.

## Quality metrics and limitations

Trustworthiness is 1 − 2 × rank penalty / [n × k × (2n − 3k − 1)]. Each of the projected top-k neighbors with original rank r greater than k adds r − k. The nearest eligible rank is one. Exact original cosine ranks use the Step 3 zero tolerance and canonical IDs for ties. Projected ranks use squared Euclidean distance with canonical IDs for ties. Both remove self. Overlap is |original top-k ∩ projected top-k| / k. A random set has expected overlap k/(n−1). We also report overlap on queries without an original boundary tie. Sensitivity uses the same overlap between each trial and its baseline with k=5, 10 and 20.

Full pairwise scores and original rank lookup tables are computed one representation at a time and kept in memory, so evaluation here has quadratic memory and time components. Saved top-20 edges alone cannot supply the out-of-set ranks required for exact trustworthiness. Dense cosine multiplication matches the Step 3 float32 block layout by inserting zero scratch rows for its two sensitivity-only positions. Those rows are removed before ranking, and their quotation vectors do not enter the product. A shape change can otherwise cause last-bit differences that change ties. Sparse zero and positive ties can make exact rankings depend on the deterministic tie rule. UMAP emphasizes the selected neighborhood scale and can distort density and global distances. The 2D embedding metrics quantify geometric fidelity. Thematic labels are weak multi-label annotations and screened identities cover a subset of the corpus. Reproducibility settings describe this run, with possible numerical variation across platforms or dependencies.

[scikit-learn trustworthiness](https://scikit-learn.org/1.8/modules/generated/sklearn.manifold.trustworthiness.html) · [PCA](https://scikit-learn.org/1.8/modules/generated/sklearn.decomposition.PCA.html) · [Truncated SVD](https://scikit-learn.org/1.8/modules/generated/sklearn.decomposition.TruncatedSVD.html) · [UMAP parameters](https://umap-learn.readthedocs.io/en/latest/parameters.html)
"""
    (out / "methodology.md").write_text(text, encoding="utf-8")


def findings(out: Path, valid, excluded) -> None:
    def read(name):
        return pd.read_csv(out / f"{name}.csv")

    shortlist = read("representation_shortlist").set_index("representation_id")
    geometry = read("geometry_summary").set_index("representation_id")
    reps = geometry.index
    density = read("local_density_summary").query("k == 10").set_index("representation_id")
    backgrounds = read("NeighborhoodGraphs/degree_distributions")
    graph = read("graph_diagnostics")
    mutual = graph.query("k == 10 and graph == 'Mutual' and edge_filter == 'All ranks'").set_index("representation_id")
    mutual_pos = graph.query("k == 10 and graph == 'Mutual' and edge_filter == 'Positive similarity'").set_index("representation_id")
    directed = graph.query("k == 10 and graph == 'Directed' and edge_filter == 'All ranks'").set_index("representation_id")
    quality = read("projection_quality").query("k == 10 and trial == 'Baseline'")
    linear = quality.query("method != 'UMAP'").set_index("representation_id")
    umap = quality.query("method == 'UMAP'").set_index("representation_id")
    sensitivity = read("umap_sensitivity").query("k == 10 and trial != 'Baseline'")
    counts = read("MetadataOverlays/annotation_counts")
    associations = read("MetadataOverlays/annotation_neighborhoods")
    u = associations.query("space == 'UMAP Euclidean' and representation_id == 'R21'")
    r21_names = u.query("annotation_type == 'Character'").set_index("annotation")
    examples = read("LocalDensity/dense_and_isolated_examples")
    tag_counts = counts.query("annotation_type == 'Theme'").set_index("annotation").quotes
    table = markdown_table(("ID", "Pairwise cosine", "Mean vector norm", "First two linear variance", "Effective rank"),
                           [(r, f"{geometry.at[r, 'mean_pairwise_cosine']:.3f}", f"{geometry.at[r, 'mean_vector_norm']:.3f}",
                             f"{geometry.at[r, 'first_two_variance_share']:.1%}",
                             f"{geometry.at[r, 'effective_rank']:.1f}" if pd.notna(geometry.at[r, "effective_rank"]) else "—")
                            for r in reps])
    selection = markdown_table(("ID", "Cross-author tag precision@10", "Comparator", "Overlap@10", "Decision"),
                               [(r, f"{shortlist.at[r, 'cross_author_tag_precision']:.1%}", shortlist.at[r, "comparison_id"],
                                 f"{shortlist.at[r, 'top10_overlap_vs_comparator']:.1%}",
                                 "Primary" if shortlist.at[r, "primary"] else "Sensitivity candidate")
                                for r in [*reps, "R06", "R07", "R12", "R14", "R15", "R19"]])
    quality_table = markdown_table(("ID", "Linear trustworthiness", "Linear overlap", "UMAP trustworthiness", "UMAP overlap"),
                                   [(r, f"{linear.at[r, 'trustworthiness']:.3f}", f"{linear.at[r, 'neighbor_overlap']:.1%}",
                                     f"{umap.at[r, 'trustworthiness']:.3f}", f"{umap.at[r, 'neighbor_overlap']:.1%}") for r in reps])
    density_table = markdown_table(("ID", "Median d10", "d10 p05–p95", "Quotes below 10 positive", "Tied boundaries", "Length / d10 Spearman"),
                                   [(r, f"{density.at[r, 'kth_distance_median']:.3f}",
                                     f"{density.at[r, 'kth_distance_p05']:.3f}–{density.at[r, 'kth_distance_p95']:.3f}",
                                     f"{density.at[r, 'queries_without_k_positive']:,}", f"{density.at[r, 'tied_queries']:,}",
                                     f"{density.at[r, 'length_spearman_kth']:+.3f}") for r in reps])
    graph_table = markdown_table(("ID", "Directed giant", "Reciprocal directed edges", "Mutual giant", "Mutual components",
                                  "Mutual isolates", "Positive mutual giant", "Mutual tag rate", "Mutual same-author rate"),
                                 [(r, f"{directed.at[r, 'largest_component_share']:.1%}",
                                   f"{directed.at[r, 'reciprocal_directed_edge_share']:.1%}",
                                   f"{mutual.at[r, 'largest_component_share']:.1%}", mutual.at[r, "components"],
                                   mutual.at[r, "isolated_nodes"], f"{mutual_pos.at[r, 'largest_component_share']:.1%}",
                                   f"{mutual.at[r, 'shared_tag_rate']:.1%}", f"{mutual.at[r, 'same_author_rate']:.1%}") for r in reps])
    stability = []
    for rid, group in sensitivity.groupby("representation_id"):
        seeds = group.loc[group.trial.str.startswith("Seed")]
        parameter = group.loc[~group.trial.str.startswith("Seed")]
        stability.append((rid, f"{seeds.baseline_projection_overlap.min():.1%}–{seeds.baseline_projection_overlap.max():.1%}",
                          f"{parameter.baseline_projection_overlap.min():.1%}–{parameter.baseline_projection_overlap.max():.1%}",
                          f"{group.trustworthiness.min():.3f}–{group.trustworthiness.max():.3f}"))
    stability_table = markdown_table(("ID", "Seed overlap with baseline", "Parameter overlap with baseline", "Trustworthiness range"), stability)
    theme_table = markdown_table(("Tag", "Quotes", "R21 UMAP same tag", "Uniform reference"),
                                 [(r.annotation, tag_counts[r.annotation], f"{r.same_annotation_rate:.1%}", f"{r.uniform_expected:.1%}")
                                  for r in u.query("annotation_type == 'Theme'").itertuples()])
    author_table = markdown_table(("Screened author", "Quotes", "R21 UMAP same selected author"),
                                  [(r.annotation, r.queries, f"{r.same_annotation_rate:.1%}")
                                   for r in u.query("annotation_type == 'Author'").itertuples()])
    name_table = markdown_table(("Token", "Quotes", "R21 UMAP same token", "Same token among same-author edges",
                                  "Within-author uniform reference", "Cross-author edges"),
                                 [(name, int(row.queries), f"{row.same_annotation_rate:.1%}",
                                   f"{row.same_annotation_among_same_author:.1%}" if pd.notna(row.same_annotation_among_same_author) else "—",
                                   f"{row.same_author_edge_weighted_uniform:.1%}" if pd.notna(row.same_author_edge_weighted_uniform) else "—",
                                   int(row.cross_author_neighbor_edges)) for name, row in r21_names.iterrows()])
    max_length = density.length_spearman_kth.abs().idxmax()
    r17_hubs = backgrounds.query("representation_id == 'R17' and k == 10 and graph == 'Directed' and edge_filter == 'All ranks' and degree_type == 'In-degree'")
    k20_direct = graph.query("k == 20 and graph == 'Directed'").pivot(index="representation_id", columns="edge_filter", values="zero_similarity_edges")
    mutual_scale = graph.query("graph == 'Mutual' and edge_filter == 'All ranks'").set_index(["representation_id", "k"])
    r21_original_names = associations.query("representation_id == 'R21' and space == 'Original cosine' and annotation_type == 'Character'").set_index("annotation")
    contrast = associations.query("annotation_type == 'Length' and representation_id in ['R04', 'R11', 'R21']")
    lengths = ", ".join(f"{r.representation_id} {r.space} {r.neighbor_length_spearman:+.2f}" for r in contrast.itertuples())
    tail = examples.query("representation_id == 'R21'").groupby("tail", sort=True).first()
    text = f"""# English Quotes · Step 4 findings

The study used {len(valid):,} aligned quotes and the {len(excluded)} exclusions from Step 3. See [methodology.md](methodology.md) for formulas, ties, sample construction and reproducibility.

## Shortlist

{selection}

The six primary representations preserve the unfiltered and filtered lexical contrast, the filtered bigram comparison, and one representative from each dense family. The cross-author uniform reference was {shortlist.at['R21', 'cross_author_uniform_baseline']:.1%}. R06 and R07 modestly improve retrieval over R04 while retaining only about two thirds of its top-10 sets, so stemming is worth testing as a control. R12 and the P10 LSA variants change neighborhoods with small retrieval differences. R19 changes the GloVe neighborhood with weaker thematic retrieval. The complete comparison includes all 21 variants, hub concentration, agreement and the author-balanced thematic contrast.

## Directional concentration and 2D projections

{table}

R17 combines a concentrated common direction with much larger top-10 cosines than its lexical counterparts. Its centered effective rank adds information about variation around that direction. R17's maximum incoming degree of {r17_hubs.degree.max()} at k=10 and low mutual reciprocity show that high cosine proximity can coexist with uneven neighbor access. R04 and R09 have {geometry.at['R04', 'zero_pair_fraction']:.1%} and {geometry.at['R09', 'zero_pair_fraction']:.1%} exact zero-cosine pairs. Comparing the PCA and sparse singular-energy curves requires their distinct denominators.

{quality_table}

The uncolored linear and UMAP panels use the same corpus. UMAP typically retains more original top-10 neighbors than the linear maps. Trustworthiness scores can be high while exact local overlap stays modest, since the rank penalty also accounts for how close a missed neighbor was. The random overlap reference at k=10 is {umap.iloc[0].overlap_random_expectation:.2%}. Independent UMAP fits use their own axes.

{stability_table}

The sensitivity table compares alternate fits to the baseline on the same canonical IDs. Local memberships change across seeds and parameters even when the trustworthiness ranges are close. Relative proximity on a repeated 2D map is a visualization aid.

## Tags, screened authors and names

{theme_table}

{author_table}

R21's tag neighborhoods show thematic enrichment with substantial overlap among themes. The books and love annotations have higher local enrichment than broader tags such as life and inspiration. Cassandra Clare and J.K. Rowling account for the strongest selected-author concentrations. The separate masks preserve multiple tags for one quote. All annotation neighborhood metrics are available both in the original space and in UMAP. The controlled author and random heatmaps use identical quote IDs and scales across representations. The high GloVe background cosine is visible even in the random sample.

{name_table}

Large character groups such as Jace, Clary and Harry occupy compact areas within author-associated regions. For Clary, the original same-author top-10 edges share the token {r21_original_names.at['clary', 'same_annotation_among_same_author']:.1%} of the time against a {r21_original_names.at['clary', 'same_author_edge_weighted_uniform']:.1%} within-author uniform reference. This concentration is present in the original space and persists in the map. The overlap of names, sources, authors and themes limits causal attribution. Character groups with one or two observations have little evidence about spatial structure.

## Length and local density

{density_table}

The largest absolute length–distance association at k=10 is {max_length} ({density.at[max_length, 'length_spearman_kth']:+.3f}). The median-neighbor length rank correlations for the focus representations are {lengths}. Length gradients in the overlays therefore differ by representation. Both dense and isolated tails occur. For R21, the first reported examples at the two extremes are IDs {int(tail.at['Dense', 'canonical_quote_id'])} and {int(tail.at['Isolated', 'canonical_quote_id'])}, with kth distances {tail.at['Dense', 'kth_distance']:.3f} and {tail.at['Isolated', 'kth_distance']:.3f}. Their texts, metadata, nearest neighbors and all other examples are in the tail table. Sparse distance curves approach the 1.0 plateau for queries with too few positive matches. Such points are valid observations.

## KNN connectivity

{graph_table}

The table describes k=10 before the positive-similarity filter and shows the resulting mutual giant after filtering. R04's mutual giant grows from {mutual_scale.at[('R04', 5), 'largest_component_share']:.1%} at k=5 to {mutual_scale.at[('R04', 20), 'largest_component_share']:.1%} at k=20. LSA's largest mutual component covers {mutual_scale.at[('R11', 5), 'largest_component_share']:.1%} at k=5, then reaches {mutual_scale.at[('R11', 20), 'largest_component_share']:.1%} at k=20 with {mutual_scale.at[('R11', 20), 'isolated_nodes']} isolates versus {mutual_scale.at[('R04', 20), 'isolated_nodes']} for R04. LSA therefore improves connectivity over R04 at the wider neighborhood scale. The k=20 directed lists include {int(k20_direct.at['R04', 'All ranks'])} zero-cosine R04 edges and {int(k20_direct.at['R09', 'All ranks'])} for R09. The positive-only graph quantifies the impact of these forced ties. Directed graphs use weak connectivity. Corpus-wide connection in a directed graph can coexist with a fragmented mutual graph.

## Step 5 experiment design

- Prioritize R21 for thematic evaluation, with R04 as an interpretable lexical baseline and R11 as a compact latent baseline. Keep R03 and R09 for targeted lexical contrasts and R17 as a concentration and hubness control. Retain the screened-author and character-name diagnostics when interpreting apparent thematic separation.
- Compare ordinary K-Means as a Euclidean centroid baseline with spherical K-Means when cosine assignments are the target. For unit rows cosine and squared Euclidean dissimilarity are monotone, while ordinary centroid updates allow prototype norms to vary and spherical updates normalize them.
- Consider cosine-based hierarchical agglomerative clustering with an appropriate linkage as a comparison for representations whose mutual connectivity differs strongly. Use the original representations as the input for candidate experiments and document the linkage choice.
- Evaluate density methods only after checking neighborhood distances and ties in the original space. The different local distance ranges and sparse plateaus suggest sensitivity to a single density scale in DBSCAN. HDBSCAN can compare persistence across density scales, with special attention to long, sparse and name-heavy quotations and the possibility that weak metadata only partially describes the structure.
"""
    (out / "findings.md").write_text(text, encoding="utf-8")


def write_reports(out: Path) -> None:
    valid = pd.read_csv(out / "Validation" / "valid_corpus.csv")
    excluded = pd.read_csv(out / "Validation" / "excluded_quotes.csv")
    methodology(out, valid, excluded)
    findings(out, valid, excluded)
