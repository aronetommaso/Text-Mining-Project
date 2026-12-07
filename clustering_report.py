"""Publish the empirical reports and cross-approach figures for Steps 5–8."""

import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from scipy.stats import spearmanr

from author import save_figure
from author_representations import author_stage
from clustering_experiments import CORE_CODE, VERSIONS, rank_results, table
from clustering_figures import heatmap, short
from quote_preclustering_report import markdown_table
from quote_representations import sha256_file, write_json


def figure_comparison(root, compared, stability):
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    threshold = compared.query("threshold == 5")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    for ax, metric in zip(axes, ("ari", "ami", "nearest_author_overlap")):
        title = {"ari": "Adjusted Rand index", "ami": "Adjusted mutual information",
                 "nearest_author_overlap": "Top-five nearest-author overlap"}[metric]
        grid = threshold.pivot(index="direct_representation", columns="thematic_representation", values=metric)
        im = heatmap(ax, grid, title, scale=(-1, 1) if metric != "nearest_author_overlap" else (0, 1),
                     cmap="RdBu_r" if metric != "nearest_author_overlap" else "viridis", annotate=True)
        fig.colorbar(im, ax=ax, shrink=.68)
    fig.suptitle("Direct versus thematic author clustering · minimum five quotes")
    save_figure(fig, out, "01_cross_approach_agreement")

    win = threshold.sort_values(["ari", "assigned_coverage"], ascending=False).iloc[0]
    contingency = pd.read_csv(root / "Comparison" / "author_contingencies.csv")
    chosen = contingency.loc[contingency.direct_experiment.eq(win.direct_experiment) &
                             contingency.thematic_experiment.eq(win.thematic_experiment)]
    grid = chosen.pivot(index="direct_cluster", columns="thematic_cluster", values="authors").fillna(0)
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    im = heatmap(ax, grid, f"{short(win.direct_representation)} versus {short(win.thematic_representation)}", annotate=True)
    ax.set(xlabel="Thematic cluster", ylabel="Direct cluster")
    fig.colorbar(im, ax=ax, label="Matched authors")
    save_figure(fig, out, "02_author_contingency")

    cohort = pd.read_csv(root / "AuthorCorpus" / "author_threshold_summary.csv")
    authors = pd.read_csv(root / "AuthorCorpus" / "author_eligibility.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    axes[0].plot(cohort.threshold, cohort.author_coverage, marker="o", label="Screened author coverage")
    axes[0].plot(cohort.threshold, cohort.quote_coverage, marker="s", label="Valid quote coverage")
    axes[0].set(xlabel="Minimum quotes", ylabel="Coverage", xticks=cohort.threshold, ylim=(0, 1.05))
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].hist(authors.quote_count, bins=np.arange(0, authors.quote_count.max()+6, 5), color="#275578")
    axes[1].set(xlabel="Valid quotes per author", ylabel="Authors")
    top = authors.nlargest(10, "quote_count").sort_values("quote_count")
    axes[2].barh(top.author, top.quote_count, color="#2C8373")
    axes[2].set(xlabel="Valid quotes", title="Most represented authors")
    save_figure(fig, out, "03_author_eligibility")

    boot = pd.read_csv(root / "Robustness" / "bootstrap_author_profiles.csv")
    boot = boot.loc[boot.profile_valid]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for ax, (metric, group) in zip(axes, boot.groupby("metric")):
        means = group.groupby(["author_id", "supports", "representation"], as_index=False).deviation.mean()
        for rep, block in means.groupby("representation"):
            ax.scatter(block.supports, block.deviation, s=12, alpha=.42, label=short(rep))
        ax.set(title=metric, xlabel="Original valid quotes per author", ylabel="Mean bootstrap agreement with original profile")
        ax.set_xscale("log")
    save_figure(fig, out, "04_author_profile_bootstrap")

    stability = stability.loc[stability.mean_ari.notna()].copy()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained", sharey=True)
    for ax, (approach, group) in zip(axes, stability.groupby("approach")):
        order = sorted(group.perturbation.unique())
        positions = {m: i for i, m in enumerate(order)}
        ax.scatter(group.perturbation.map(positions), group.mean_ari, color="#2C8373", alpha=.67)
        ax.set(title=f"Approach {approach}", xticks=range(len(order)), xticklabels=order, ylabel="Mean adjusted Rand index")
        ax.tick_params(axis="x", labelrotation=55, labelsize=8)
        ax.grid(axis="y", alpha=.2)
    save_figure(fig, out, "05_partition_stability")

    direct = author_stage("direct")
    files = sorted((direct / "Representations").glob("A*_diagnostics.csv"))
    diagnostics = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    groups = list(diagnostics.groupby("representation"))
    axes[0].boxplot([g.raw_centroid_norm for _, g in groups], tick_labels=[r for r, _ in groups])
    axes[0].set(title="Mean-pooled author centroid norms", ylabel="Norm before normalization")
    for rep, data in groups:
        axes[1].scatter(data.quote_count, data.mean_within_cosine, s=13, alpha=.45, label=rep)
    axes[1].set(title="Within-author semantic variation", ylabel="Mean pairwise cosine", xlabel="Valid quotation count")
    axes[1].legend(frameon=False, ncol=2, fontsize=8)
    save_figure(fig, out, "06_direct_author_geometry")
    thematic = author_stage("thematic")
    chosen = win.thematic_representation
    profile_path = thematic / "Representations" / f"{chosen}_rows.csv"
    profiles = pd.read_csv(profile_path)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    clean = profiles.loc[profiles.profile_valid]
    axes[0].hist(clean.thematic_entropy.dropna(), bins=14, color="#275578")
    axes[0].set(title="Thematic diversity", xlabel="Shannon entropy of assigned themes", ylabel="Authors")
    axes[1].scatter(clean.quote_count, clean.effective_themes, s=18, c=clean.coverage, cmap="viridis")
    axes[1].set(title="Diversity and author support", xlabel="Valid quotes", ylabel="Effective themes")
    fig.suptitle(f"Thematic profiles · {short(chosen)}")
    save_figure(fig, out, "07_thematic_author_geometry")
    with np.load(thematic / "Representations" / f"{chosen}.npz", allow_pickle=False) as data:
        profiles["matrix_row"] = np.arange(len(profiles))
        featured = profiles.loc[profiles.profile_valid].nlargest(12, "quote_count")
        values = data["matrix"][featured.matrix_row.to_numpy()]
    source_columns = pd.read_csv(thematic / "Representations" / f"{chosen}_columns.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    matrix = pd.DataFrame(values, index=featured.author, columns=source_columns.source_cluster)
    im = heatmap(axes[0], matrix, "Most represented authors by source quotation cluster")
    fig.colorbar(im, ax=axes[0], label="Profile share", shrink=.7)
    matrix.iloc[:8].plot.barh(stacked=True, legend=False, cmap="tab20", ax=axes[1])
    axes[1].set(title="Selected author thematic profiles", xlabel="Profile share", ylabel="")
    save_figure(fig, out, "09_individual_author_theme_profiles")
    result = pd.read_csv(thematic / "experiment_results.csv").query("threshold == 5 and status == 'valid'")
    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    for name, group in result.groupby("algorithm"):
        best = group.groupby("source_quote_clusters").primary_silhouette.max().sort_index()
        ax.plot(best.index, best, marker="o", label=name)
    ax.set(title="Source granularity and best thematic author silhouette", xlabel="Source quotation clusters",
           ylabel="Best Hellinger silhouette")
    ax.legend(frameon=False, fontsize=8)
    save_figure(fig, out, "08_source_granularity")


def format_partition(row):
    return f"{row.representation} {row.algorithm} ({row.variant}), {int(row.clusters)} clusters, silhouette {row.primary_silhouette:.3f}, coverage {row.coverage:.1%}"


def geometric_table(best, approach):
    frame = best.loc[best.approach.eq(approach) & best.selection_reason.eq("Maximum silhouette")]
    if approach != "A":
        frame = frame.loc[frame.threshold.eq(5)]
    ranked = frame.sort_values("primary_silhouette", ascending=False).drop_duplicates(["representation", "algorithm"])
    wide = ranked.pivot(index="representation", columns="algorithm", values="primary_silhouette")
    rows = []
    for rid, record in wide.iterrows():
        rows.append((rid, *(f"{value:.3f}" if np.isfinite(value) else "—" for value in record)))
    return markdown_table(["Representation", *wide.columns], rows)


def interpretation_text(root, a, b, c, data, stability):
    quote_final = pd.read_csv(root / "QuoteLevel" / "detail_finalists.csv")
    cluster_profiles = pd.read_csv(root / "QuoteLevel" / "cluster_profiles.csv")
    randomized = pd.read_csv(root / "QuoteLevel" / "Interpretation" / "matched_random_partitions.csv")
    observed = pd.read_csv(root / "QuoteLevel" / "Interpretation" / "observed_metadata_coherence.csv")
    quote_detail = []
    for row in quote_final.itertuples():
        base = randomized.loc[randomized.experiment_id.eq(row.experiment_id), "cross_author_tag_shared_rate"].mean()
        found = observed.loc[observed.experiment_id.eq(row.experiment_id), "cross_author_tag_shared_rate"].iloc[0]
        clusters = cluster_profiles.loc[cluster_profiles.experiment_id.eq(row.experiment_id)]
        sample = clusters.loc[clusters.quotes.ge(5)].nlargest(3, "mean_silhouette")
        if sample.empty:
            sample = clusters.nlargest(3, "quotes")
        quote_detail.append((row.finalist, row.representation, row.algorithm, int(row.clusters),
                             f"{row.primary_silhouette:.3f}", f"{row.coverage:.1%}", f"{found:.1%} / {base:.1%}",
                             "; ".join(sample.profile_label.astype(str))))
    quality = stability.loc[stability.perturbation.str.startswith("Subsample")].groupby(
        ["experiment_id", "representation", "algorithm"], as_index=False).mean_ari.mean().dropna()
    strongest = quality.nlargest(1, "mean_ari").iloc[0] if not quality.empty else None
    most_stable = (f"{strongest.representation} {strongest.algorithm} ({strongest.experiment_id}) "
                   f"had mean ARI {strongest.mean_ari:.3f} across both quote subsampling fractions."
                   if strongest is not None else "The quote subsample comparison yielded no valid stability ranking.")
    best_three = [rank_results(frame if name == "A" else frame.query("threshold == 5")).iloc[0]
                  for name, frame in zip("ABC", (a, b, c))]
    selected_author = pd.read_csv(author_stage("thematic") / "detail_finalists.csv").query("threshold == 5")
    selected_direct = pd.read_csv(author_stage("direct") / "detail_finalists.csv").query("threshold == 5")
    matched = data.query("threshold == 5").sort_values(["ari", "assigned_coverage"], ascending=False).iloc[0]
    comparable = selected_author.loc[selected_author.coverage.ge(.9) & selected_author.source_quote_clusters.ge(5)]
    bootstrap_rank = stability.loc[stability.perturbation.eq("Author bootstrap"), ["experiment_id", "mean_ari"]]
    informative = (comparable if not comparable.empty else selected_author).merge(bootstrap_rank, how="left")
    thematic_sil = informative.sort_values(["mean_ari", "primary_silhouette"], ascending=False).iloc[0]
    direct_sil = selected_direct.sort_values("primary_silhouette", ascending=False).iloc[0]
    direct_rank = selected_direct.loc[selected_direct.coverage.ge(.9)].merge(bootstrap_rank, how="left")
    direct_informative = (direct_rank if not direct_rank.empty else selected_direct.merge(bootstrap_rank, how="left"))
    direct_informative = direct_informative.sort_values(["mean_ari", "primary_silhouette"], ascending=False).iloc[0]
    pairs = pd.read_csv(root / "Comparison" / "author_pair_examples.csv")
    pair_demo = pairs.loc[pairs.direct_experiment.eq(matched.direct_experiment) &
                          pairs.thematic_experiment.eq(matched.thematic_experiment)].drop_duplicates("grouping")
    pair_table = markdown_table(("Relationship", "Author A", "Author B", "Direct distance", "Thematic distance"),
                                [(r.grouping, r.author_a, r.author_b, f"{r.cosine_distance:.3f}", f"{r.hellinger_distance:.3f}")
                                 for r in pair_demo.itertuples()])
    count_rows = []
    for phase, frame in zip("ABC", (a, b, c)):
        counts = frame.status.value_counts()
        count_rows.append((phase, len(frame), *(counts.get(key, 0) for key in ("valid", "degenerate", "skipped", "failed"))))
    counts = markdown_table(("Approach", "Configurations", "Valid", "Degenerate", "Skipped", "Failed"), count_rows)
    best = pd.read_csv(root / "best_configurations.csv")
    full = rank_results(a)
    k_max = full.loc[full.sweep_pass.ne("screen")].iloc[0]
    theme_row = quote_final.loc[quote_final.finalist.eq("Thematic finalist")]
    theme_text = f"{format_partition(theme_row.iloc[0])}. This is the cross-author thematic interpretation candidate." if not theme_row.empty else "See the retained quote finalists and their evidence."
    name_subset = cluster_profiles.loc[cluster_profiles.experiment_id.isin(theme_row.experiment_id) &
                                      cluster_profiles.quotes.ge(10)]
    if not name_subset.empty:
        character = name_subset.nlargest(1, "character_share").iloc[0]
        name_evidence = (f"In the thematic quote finalist, group {int(character.cluster)} has "
                         f"{character.character_share:.1%} of quotes containing inspected character names "
                         f"and {character.largest_author_share:.1%} maximum concentration among screened authors.")
    else:
        name_evidence = ""
    grounded_themes = []
    for rid, term, tag, label in (("R11", "love", "love", "Love and relationships"),
                                  ("R21", "book", "books", "Books and reading"),
                                  ("R21", "fear", "fear", "Fear and courage"),
                                  ("R21", "jace", "jace", "Character dialogue")):
        rows = cluster_profiles.loc[cluster_profiles.representation.eq(rid)
                                    & cluster_profiles.experiment_id.isin(quote_final.experiment_id)
                                    & cluster_profiles.profile_label.str.contains(rf"\b{term}\w*\b", na=False)
                                    & cluster_profiles.frequent_tags.str.contains(rf"\b{tag}\b", na=False)]
        if not rows.empty:
            p = rows.nlargest(1, "mean_silhouette").iloc[0]
            grounded_themes.append((label, rid, int(p.cluster), int(p.quotes), int(p.medoid_id),
                                    p.profile_label, ", ".join(p.frequent_tags.split(" | ")[:3])))
    examples = markdown_table(("Reading of the group", "Representation", "Group", "Quotes", "Medoid ID",
                               "Term signature", "Leading tags"), grounded_themes)
    cohort = pd.read_csv(root / "AuthorCorpus" / "author_threshold_summary.csv")
    cohort_table = markdown_table(("Minimum valid quotes", "Authors", "Quotes", "Valid quote coverage"),
                                  [(r.threshold, r.eligible_authors, r.eligible_quotes, f"{r.quote_coverage:.1%}") for r in cohort.itertuples()])
    boot = pd.read_csv(root / "Robustness" / "bootstrap_author_profiles.csv").query("profile_valid")
    by_author = boot.groupby(["approach", "author_id", "supports"]).deviation.mean().reset_index()
    support = []
    for name, frame in by_author.groupby("approach"):
        rho = spearmanr(frame.supports, frame.deviation).statistic
        v = frame.loc[frame.supports.eq(5)].deviation.mean()
        higher = frame.loc[frame.supports.ge(20)].deviation.mean()
        support.append((name, f"{v:.3f}", f"{higher:.3f}", f"{rho:.3f}"))
    bootstrap = markdown_table(("Approach", "Mean at five quotes", "Mean at 20+ quotes", "Support Spearman"), support)
    best_threshold = []
    for frame, name in ((b, "Direct"), (c, "Thematic")):
        for threshold, group in rank_results(frame).groupby("threshold"):
            hit = group.iloc[0]
            best_threshold.append((name, threshold, hit.observations, short(hit.representation), hit.algorithm,
                                   f"{hit.primary_silhouette:.3f}", f"{hit.coverage:.1%}"))
    threshold_table = markdown_table(("Approach", "Threshold", "Observations", "Representation", "Algorithm", "Silhouette", "Coverage"),
                                     best_threshold)
    table_final = markdown_table(("Role", "Representation", "Algorithm", "K", "Silhouette", "Coverage",
                                  "Cross-author tag rate / null", "Leading cluster signatures"), quote_detail)
    direct_profiles = pd.read_csv(author_stage("direct") / "cluster_profiles.csv")
    thematic_profiles = pd.read_csv(author_stage("thematic") / "cluster_profiles.csv")
    author_example = []
    for kind, file, row in (("Direct", direct_profiles, direct_informative), ("Thematic", thematic_profiles, thematic_sil)):
        pick = file.loc[file.experiment_id.eq(row.experiment_id)].nlargest(2, "authors")
        for r in pick.itertuples():
            theme = getattr(r, "characteristic_themes", r.tag_profile)
            author_example.append((kind, int(r.authors), r.medoid_author, str(theme).split(" | ")[0]))
    author_example_table = markdown_table(("Approach", "Authors", "Medoid author", "Leading theme or tag"), author_example)
    failure_lines = []
    for name, frame in zip("ABC", (a, b, c)):
        for reason, count in frame.loc[frame.status.eq("failed"), "error"].value_counts().items():
            failure_lines.append(f"- Approach {name} · {count} failures · {reason}")
    failures = "\n".join(failure_lines) if failure_lines else "All feasible algorithm families ran. The experiment tables retain skipped and degenerate configurations."
    text = f"""# English Quotes clustering findings

## Inputs and run totals

The study used the validated 2,478-quote corpus. The three previous exclusions remain outside the clustering population. The main author results use a minimum of five valid screened quotations per author.

{cohort_table}

{counts}

## Quote-level results

The highest observed quote silhouette was {format_partition(best_three[0])}. It evaluated {int(best_three[0].assigned)} of {int(best_three[0].observations)} quotes. The highest final-pass score was {format_partition(k_max)}. The experiment tables distinguish screening maxima from final-pass maxima.

{geometric_table(best, "A")}

{table_final}

**Thematic interpretation.** {theme_text} {name_evidence} Cross-author tag agreement is incomplete and overlaps with character names, author identity and repeated lexical patterns. Cluster signatures in the table are reading aids. The [quote profiles](QuoteLevel/Interpretation/qualitative_quote_profiles.md) contain actual medoid examples and identify mixed geometric groups.

{examples}

The reading and fear groups recur as lexical and thematic signals. The character dialogue group is associated with a specific fictional setting and should be interpreted alongside its author concentration.

**Subsample stability.** {most_stable} These trials condition on the existing representations.

## Direct author clustering

The primary cohort's highest cosine silhouette was {format_partition(best_three[1])}. Its strongest retained profile representative by silhouette was {format_partition(direct_sil)}. The most informative full-coverage direct author configuration was {format_partition(direct_informative)}, with mean bootstrap ARI {direct_informative.mean_ari:.3f}. It was the most stable high-coverage direct finalist in this resampling comparison. Individual author diagnostics record centroid concentration and within-author quote similarity.

{geometric_table(best, "B")}

## Thematic author clustering

The primary cohort's highest Hellinger silhouette was {format_partition(best_three[2])}. For detailed author interpretation, select the candidate with the best bootstrap ARI among retained profiles with at least 90% coverage and at least five source quote clusters, when available. That candidate was {format_partition(thematic_sil)}, with {int(thematic_sil.source_quote_clusters)} source quote clusters and mean bootstrap ARI {thematic_sil.mean_ari:.3f}. Its source-cluster mapping and equal-author summaries support the interpretation.

Some source groups have mixed subjects and anomalous character tokens among their discriminative terms. Inspect the source quotes before giving these coordinates thematic names. The weaker thematic bootstrap agreement limits confidence in author groups defined by those profiles.

{geometric_table(best, "C")}

{author_example_table}

### Threshold-dependent geometry

{threshold_table}

## Direct versus thematic authors

The highest matched primary-cohort agreement was {matched.direct_representation} versus {matched.thematic_representation}, with ARI {matched.ari:.3f}, AMI {matched.ami:.3f}, and top-five author-neighbor overlap {matched.nearest_author_overlap:.1%} across {int(matched.common_observations)} common authors. Assigned coverage was {matched.assigned_coverage:.1%}. Distances and internal silhouette values describe the geometry of each approach.

{pair_table}

The comparison tables retain the same-author-ID contingency data, character annotations, threshold membership changes, and separate tag-profile reference. Pairs can share concentrated quote themes while differing in average lexical or semantic direction.

## Author profile uncertainty

{bootstrap}

The direct column is mean cosine similarity to the original profile. The thematic column is mean Hellinger distance. Reference profiles use each author's full observed sample. The fixed-threshold and bootstrap fits are available in the stability tables.

## Failures and remaining questions

{failures}

Thematic metadata is overlapping and partially observed. Near-identical or concentrated representations can produce geometrically strong, coarse partitions whose topic interpretation requires close reading. Density coverage remains part of any density comparison.

- Prioritize character masking and author-balanced quote fitting as separate controls for strongly author-associated fictional dialogue. In a follow-up dialogue-word trial, measure whether the name-heavy groups persist after removing generic verbs such as *said*.
- Keep a directed GloVe geometry comparison on the shortlist because high common-direction concentration accompanies very coarse high-silhouette cuts. Test LSA dimensionality separately because the compact latent representation yielded strong full-corpus geometric and stability results.
- Treat stemming, lemmatization, minimum document frequency, and negation removal as lower-priority lexical sensitivity trials. Filtered lexical representations showed structure at the level of specific recurring terms. The current fits do not isolate the effect of those individual preprocessing choices.

See [methodology.md](methodology.md) for formulas, parameter grids, seed conventions and artifact provenance.
"""
    (root / "findings.md").write_text(text, encoding="utf-8")


def finalize(root):
    stages = [root / "QuoteLevel", author_stage("direct"), author_stage("thematic")]
    datasets = [pd.read_csv(path / "experiment_results.csv") for path in stages]
    for name in ("experiment_results", "best_configurations", "selected_configurations", "cluster_profiles"):
        table(root / f"{name}.csv", pd.concat([pd.read_csv(stage / f"{name}.csv").assign(approach=approach)
                                              for stage, approach in zip(stages, "ABC")], ignore_index=True))
    for file in ("author_eligibility.csv", "author_threshold_summary.csv"):
        table(root / file, pd.read_csv(root / "AuthorCorpus" / file))
    table(root / "author_representation_manifest.csv",
          pd.concat([pd.read_csv(stage / "author_representation_manifest.csv").assign(approach=approach)
                     for stage, approach in zip(stages[1:], "BC")], ignore_index=True))
    table(root / "thematic_source_partitions.csv", pd.read_csv(stages[0] / "thematic_source_partitions.csv"))
    comparison = pd.read_csv(root / "cross_approach_comparison.csv")
    stability = pd.read_csv(root / "stability_summary.csv")
    figure_comparison(root, comparison, stability)
    interpretation_text(root, *datasets, comparison, stability)
    pilot = json.loads((stages[0] / "centroid_pilot.json").read_text(encoding="utf-8"))
    lines = f"""# Methodology · English Quotes clustering

- Reuse the canonical 2,478-quote corpus, six saved representations, normalized tags, screened identities, saved neighbor ranks and baseline UMAP maps. Validate manifest hashes and the exact row order. Quote models fit the saved original-space vectors or their distances. Quote coordinates are used for plotting.
- K-Means uses Euclidean Lloyd fitting. Spherical K-Means uses k-means++ on unit rows, cosine assignments, normalized sums, deterministic donor reseeding, relative convergence tolerance 1e-6 and 300 iterations. Cosine loss is distinct from Euclidean inertia. The quote centroid pilot projected {pilot['projected_centroid_sweep_seconds']/60:.1f} minutes and recorded whether staged fitting was used ({pilot['coarse']}). Screening estimates used five restarts at every K and refits used twenty at the strongest K values and their immediate neighbors.
- HAC uses the validated condensed pair distances, with one full tree per representation, threshold and linkage. Merge order gives exact K cuts even for equal heights. Ward uses Euclidean geometry, including the square-root embedding scaled by 1/√2 for Hellinger. Saved cophenetic correlations use the tree's input distance.
- DBSCAN and HDBSCAN use precomputed distances. Both scikit-learn models count the point itself in minimum samples. Quote DBSCAN epsilon quantiles therefore use saved Step 3 ranks m−1. Author epsilon candidates use off-diagonal distances with the same convention. HDBSCAN uses the installed scikit-learn {VERSIONS['scikit-learn']} backend with EOM selection and exports public membership probabilities. Condensed trees and persistence are unavailable through that backend's public API.
- Silhouette evaluates assigned IDs with at least two clusters and fewer clusters than observations. Noise is preserved in the assignment archives. Report the full-grid maximum and any coverage-constrained maximum. Largest share, two-cluster cuts, singleton share and coverage identify candidates that require interpretive caution. Pairwise stability metrics use common assigned IDs and record the joint coverage.
- Direct author vectors average unit quote representations and normalize the result. Cohorts derive from distinct eligible canonical quotations. Thematic author profiles use the finalized quote assignments and preserve the source-cluster order. The inclusive variant adds an unassigned coordinate where applicable. Assigned-only profiles require five assigned quotations and at least 50% coverage. Hellinger is Euclidean distance on square-root probability vectors divided by √2. Jensen–Shannon uses the square root of base-2 divergence.
- Quote profiles use medoids in original cosine space, normalized class-level term counts weighted by smoothed inverse class frequency, and existing adjacent bigram positions. Metadata coherence is compared with 100 size-preserving permutations on the assigned subset. Eligible tag comparisons require tags on both endpoints. Cross-author comparisons additionally require different screened authors. Author-cluster metadata and source profiles use equal-author weights.
- Compare author partitions and neighbors on common canonical IDs. The separate tag reference divides each tagged quotation's contribution among its distinct tags. Repeated seeds evaluate centroid initialization. Subsampling refits the existing representation subsets. Author bootstraps resample each author's quotations with replacement at its observed sample size, with fixed source clusters for thematic profiles.
- Distance comparisons and weak metadata agreement are conditional on these original representations. Different populations and distance geometries have separate interpretations. The final reports distinguish geometric maxima, representative configurations, thematic evidence and stability.
"""
    (root / "methodology.md").write_text(lines, encoding="utf-8")
    outputs = {}
    manifest_path = root / "clustering_manifest.json"
    for path in sorted(root.rglob("*")):
        if path.is_file() and path != manifest_path:
            outputs[path.relative_to(root).as_posix()] = sha256_file(path)
    source_files = ("quote_clustering.py", "author_representations.py", "author_clustering.py",
                    "clustering_comparison.py", "clustering_figures.py", "clustering_interpretation.py",
                    "clustering_report.py")
    scripts = {name: sha256_file(Path(__file__).with_name(name)) for name in source_files}
    write_json(manifest_path, dict(code={**CORE_CODE, **scripts}, versions=VERSIONS,
                                   runtime=dict(python=platform.python_version(), platform=platform.platform()),
                                   configurations={name: len(frame) for name, frame in zip("ABC", datasets)},
                                   input_fingerprints=pilot["input"], outputs=outputs))
