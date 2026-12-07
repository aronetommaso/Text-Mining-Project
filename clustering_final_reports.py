"""Write the English interpretation and comparison reports for the final partitions."""

from pathlib import Path

import pandas as pd

from clustering_final import FINAL
from quote_preclustering_report import markdown_table


REPORTS = FINAL / "Reports"


def save(name, lines):
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / f"{name}.md").write_text("\n".join(lines).strip()+"\n",encoding="utf-8")


def read(path):
    return pd.read_csv(FINAL/path)


def source_text(text):
    return " ".join(str(text).split())


def strongest(frame, value, name, n=4):
    return ", ".join(str(item) for item in frame.nlargest(n,value)[name])


def quote_citation(row):
    return f'> {source_text(row.text)}\n\n[Quotation {int(row.canonical_quote_id)}] · attributed to {row.attributed_author}'


def write_selection(models):
    selection=read("Selection/final_selection.csv")
    stability=read("Selection/stability.csv")
    results=read("Selection/StoryData/A_results.csv")
    max_density=results.loc[results.algorithm.eq("DBSCAN")].nlargest(1,"primary_silhouette").iloc[0]
    max_hac=results.loc[results.representation.eq("R17")&results.algorithm.eq("HAC")].nlargest(1,"primary_silhouette").iloc[0]
    field=("Approach","Representation and model","Observations","Clusters","Cosine or Hellinger silhouette",
           "Complementary silhouette","Negative silhouettes")
    rows=[(r.approach, f"{r.representation_name} · {r.algorithm}", r.observations,r.clusters,
           f"{r.primary_silhouette:.6f}",f"{r.complementary_silhouette:.6f}",f"{r.negative_share:.1%}")
          for r in selection.itertuples()]
    lines=["# Final clustering selection","",markdown_table(field,rows),"",
           "All three partitions have full coverage. The [selection table](../Selection/final_selection.csv) records their exact settings, sizes, fingerprints and assignments.","",
           "## Quotations","",
           f"LSA with spherical K-Means was retained for its full coverage and comparatively strong centroid results. "
           f"The DBSCAN maximum of {max_density.primary_silhouette:.3f} evaluated {int(max_density.assigned)} of "
           f"{int(max_density.observations):,} quotes. The best mean-GloVe hierarchical run scored "
           f"{max_hac.primary_silhouette:.3f} and put {max_hac.largest_share:.1%} of quotes into one cluster. "
           "Inspect the membership balance and singleton counts of hierarchical cuts. Single-linkage chains can connect many points through local steps.",
           "", "## Direct authors","",
           "Mean Sentence-BERT profiles produced three fully assigned groups of 24, 58 and 26 authors. "
           "Sentence-BERT's Step 3 retrieval advantage concerns local neighbors. The modest global author silhouette concerns separation of all assigned author groups.",
           "", "## Thematic authors","",
           "The 12-group K-Means partition uses the exact official quotation assignment. Each author's 30 proportions sum to one. "
           "K-Means fits their square roots, with Hellinger silhouette as the main criterion and Jensen–Shannon silhouette alongside it. "
           "The smallest group contains four authors. Higher raw scores from three-component GloVe-derived profiles accompanied identical profile collisions and limited density coverage.",
           "", "## Stability"]
    fields=("Approach","Perturbation","Trials","Mean ARI","Mean AMI")
    lines+=["",markdown_table(fields,[(r.approach,r.perturbation,r.trials,f"{r.mean_ari:.3f}",f"{r.mean_ami:.3f}")
                                             for r in stability.itertuples()]),"",
            "The quotation and direct author partitions retain meaningful sensitivity to resampling. The final thematic bootstrap holds the quote partition fixed. "
            "These results describe the sampled quotation corpus and selected representations."]
    save("final_clustering_selection",lines)


def write_quotes():
    folder="Interpretation/QuoteLevel/Tables"
    profiles=read(f"{folder}/cluster_statistics.csv")
    terms=read(f"{folder}/discriminative_terms.csv")
    annotations=read(f"{folder}/metadata_enrichment.csv")
    examples=read(f"{folder}/quotation_examples.csv")
    null=read(f"{folder}/matched_random_coherence.csv")
    observed=read("Selection/quote_global_coherence.csv").iloc[0]
    baseline=read("Selection/quote_global_random_baseline.csv")
    lines=["# Quote cluster interpretation","",
           f"All 30 LSA groups are interpreted below. The overall cross-author shared-tag rate is {observed.cross_author_tag_shared_rate:.1%}, "
           f"compared with a matched random mean of {baseline.cross_author_tag_shared_rate.mean():.1%}. "
           "The tags overlap and each enrichment ratio compares the cluster's fraction of quotes with that tag to the corresponding corpus fraction.",
           "", "Frequency tables use readable, non-stemmed tokens and retain negations. Class-based TF-IDF multiplies normalized term frequency by a smoothed inverse count of clusters containing the term. The appendix records valid adjacent bigrams and mean TF-IDF from the filtered matrix."]
    for row in profiles.itertuples():
        words=terms.loc[terms.cluster.eq(row.cluster)]
        data=annotations.loc[annotations.cluster.eq(row.cluster)]
        tags=data.loc[data.kind.eq("Tag")].nlargest(3,"count")
        author=data.loc[data.kind.eq("Screened author")].nlargest(3,"count")
        sample=examples.loc[examples.cluster.eq(row.cluster)]
        medoid=sample.loc[sample.role.eq("Medoid")].iloc[0]
        border=sample.loc[sample.role.eq("Peripheral")].iloc[0]
        target=null.loc[null.cluster.eq(row.cluster)]
        ref=target.cross_author_tag_rate.mean()
        lines.extend(["",f"## {row.label}","",
            f"{row.category}. {row.confidence} interpretation confidence. {row.qualitative_evidence}",
            "",f"{row.quotes} quotes ({row.quote_share:.1%}). Mean silhouette {row.mean_silhouette:.3f}, "
            f"with {row.negative_share:.1%} negative individual scores. "
            f"There are {row.distinct_authors} distinct screened authors and the largest accounts for "
            f"{row.largest_author_share:.1%} of screened attributions.",
            "", f"Distinctive vocabulary includes {strongest(words,'class_tfidf','term',5)}. "
            f"Leading tags include {', '.join(tags.annotation)}. Frequent screened authors include {', '.join(author.annotation)}.",
            "",f"Cross-author shared tags occur on {row.cross_author_tag_rate:.1%} of evaluable pairs, versus {ref:.1%} in size-matched random membership.",
            "",quote_citation(medoid),"",f"Peripheral quotation {int(border.canonical_quote_id)} illustrates the edge of the group.", "",quote_citation(border)])
    save("quote_cluster_interpretation",lines)


def write_authors(thematic):
    title="Thematic author" if thematic else "Direct author"
    folder=f"Interpretation/{'ThematicAuthor' if thematic else 'DirectAuthor'}/Tables"
    summary=read(f"{folder}/cluster_statistics.csv")
    members=read(f"{folder}/membership.csv")
    examples=read(f"{folder}/quotation_examples.csv")
    dominant=read(f"{folder}/cluster_theme_matrix.csv").rename(columns={"theme":"term","lift":"class_tfidf"}) if thematic else read(f"{folder}/terms.csv")
    if thematic:
        quality=read(f"{folder}/profile_quality_summary.csv").iloc[0]
        meta=read(f"{folder}/screened_tag_agreement.csv").iloc[0]
        intro=(f"The 108 authors have {int(quality.unique_profiles)} distinct profiles and "
               f"{int(quality.zero_distance_pairs)} zero-distance author pairs. Top-five profile neighbors overlap "
               f"with screened-tag neighbors by {meta.overlap_at_5:.1%} across {int(meta.authors)} evaluable authors. "
               "The profile labels describe tendencies in the sampled quotes. Mixed or unclear source groups remain visible.")
    else:
        intro=("The three groups use cosine distances between normalized mean Sentence-BERT author profiles. "
               "Term and tag summaries give each author the same weight after within-author normalization. "
               "The descriptions concern the sampled quotations.")
    lines=[f"# {title} interpretation","",intro]
    for row in summary.itertuples():
        group=members.loc[members.cluster.eq(row.cluster)].sort_values("centrality_rank")
        words=dominant.loc[dominant.cluster.eq(row.cluster)]
        tags=read(f"{folder}/tag_enrichment.csv").loc[lambda d:d.cluster.eq(row.cluster)]
        strong=strongest(words,"class_tfidf","term",3)
        tag_set=strongest(tags,"author_balanced_share","tag",3)
        center=row.medoid
        lines.extend(["",f"## Group represented by {center}","",
            f"{row.authors} authors and {row.quotes} sampled quotes. Mean silhouette {row.mean_silhouette:.3f}. "
            f"Median silhouette {row.median_silhouette:.3f}. Negative silhouette share {row.negative_share:.1%}.",
            "",f"{'Themes most enriched over the author population' if thematic else 'Distinctive vocabulary'} include {strong}. "
            f"Leading screened tags include {tag_set}. "
            f"The equal-author mean share of quotations with inspected character names is {row.character_share:.1%}.",
            "",f"Central authors include {', '.join(group.author.head(3))}. A peripheral author is {group.author.iloc[-1]}.",
            "",f"Complete membership ({len(group)}) · "+", ".join(group.author), ""])
        for _,ex in examples.loc[examples.cluster.eq(row.cluster)].head(3).iterrows():
            lines.extend([quote_citation(ex),""])
    save("thematic_author_interpretation" if thematic else "direct_author_interpretation",lines)


def write_comparison():
    directory="Interpretation/Comparison/Tables"
    result=read(f"{directory}/agreement.csv").iloc[0]
    cases=read(f"{directory}/named_cases.csv")
    quotes=read(f"{directory}/named_case_quotes.csv")
    thresholds=read(f"{directory}/fixed_thresholds.csv")
    fits=read(f"{directory}/thematic_bootstrap_refits.csv")
    lines=["# Comparing the final author partitions","",
           f"The exact final author partitions match on all {int(result.common_observations)} screened author IDs. "
           f"ARI is {result.ari:.3f}, AMI is {result.ami:.3f}, and top-five neighbor overlap is {result.overlap_at_5:.1%}. "
           f"Pairwise co-clustering agreement is {result.co_cluster_agreement:.1%}, with "
           f"co-cluster Jaccard {result.co_cluster_jaccard:.3f}. The agreement rate includes pairs separated by both models.",
           "",
           "Direct distances compare averaged embeddings. Thematic distances compare each author's spread across quotation groups. "
           "The contingency matrix compares labels without assuming any correspondence between their cluster numbers.",
           "", "## Fixed-model support thresholds","",
           markdown_table(("Approach","Minimum quotes","Matched authors","ARI","AMI"),
                          [(r.approach,r.threshold,int(r.common_observations),f"{r.ari:.3f}",f"{r.ami:.3f}")
                           for r in thresholds.itertuples()]),
           "",f"Thematic bootstrap refits had mean ARI {fits.ari.mean():.3f} and mean AMI {fits.ami.mean():.3f} across {len(fits)} draws. "
           "The bootstrap preserves author support and the source quote labels. The threshold-20 thematic refit contains singleton groups. "
           "Independently reselected high-threshold winners remain exploratory evidence.", "", "## Named author comparisons"]
    for number, row in enumerate(cases.itertuples(),1):
        examples=quotes.loc[quotes.case_number.eq(number)]
        lines.extend(["",f"### {row.author_a} and {row.author_b} · {row.case}","",
                      f"Direct cosine distance {row.direct_cosine:.3f}. Thematic Hellinger distance {row.thematic_hellinger:.3f}. "
                      f"Their observed quote support is {row.quote_support_a} and {row.quote_support_b}."])
        if row.case=="Bootstrap instability":
            lines.append(f"{row.unstable_author} had mean thematic co-membership Jaccard {row.mean_comembership_jaccard:.3f} under resampling.")
        else:
            relation={"Agreement":"Both partitions place the pair in the same group.",
                      "Direct only":"The direct partition places the pair together, while their thematic assignments differ.",
                      "Thematic only":"The thematic partition places the pair together, while their direct assignments differ."}[row.case]
            lines.append(relation)
        for _, example in examples.iterrows():
            lines.extend(["",f"Leading source groups for {example.author} include {str(example.leading_themes).replace(' | ', ', ')}.","",
                          quote_citation(example)])
    save("author_clustering_comparison",lines)


def write_reports(models):
    write_selection(models)
    write_quotes()
    write_authors(False)
    write_authors(True)
    write_comparison()
