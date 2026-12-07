"""Run and interpret unsupervised clustering on the common English Quotes corpus."""

from time import perf_counter

import pandas as pd
from threadpoolctl import threadpool_limits

from clustering_experiments import (OUTPUT, PRIMARY, Sweep, assignment, load_corpus, parser, publish_results, rank_results,
                                    run_sweep, source_receipt, specification, table)
from clustering_models import fit_model
from quote_preclustering import load_ranked_neighbors
from quote_representations import write_json


STAGE = OUTPUT / "QuoteLevel"


def pilot(corpus, selected, algorithms, reuse):
    shapes = [rid for rid in ("R09", "R21") if rid in selected] or selected[:1]
    enabled = [name for name in ("K-Means", "Spherical K-Means") if not algorithms or name in algorithms]
    path = STAGE / "centroid_pilot.json"
    if not enabled:
        return False
    if reuse and path.is_file():
        saved = source_receipt(path)
        if saved["input"] == corpus.identity and saved["reps"] == list(selected) and saved["algorithms"] == enabled:
            return saved["coarse"]
    elapsed = {}
    for rid in shapes:
        x = corpus.matrix(rid)
        for name in enabled:
            config = specification(name, "euclidean" if name == "K-Means" else "cosine", k=16, starts=5)
            start = perf_counter()
            fit_model(x, {}, config)
            elapsed[f"{rid} {name}"] = perf_counter() - start
    estimate = max(elapsed.values()) * len(selected) * len(enabled) * 29 * 4
    coarse = estimate > 1800
    write_json(path, dict(input=corpus.identity, reps=list(selected), algorithms=enabled, seconds=elapsed,
                          projected_centroid_sweep_seconds=estimate, coarse=coarse))
    print(f"Quote centroid pilot projects {estimate / 60:.1f} minutes. Coarse-to-fine: {coarse}.", flush=True)
    return coarse


def source_candidates(results, selected, scores):
    """Choose one source per family and add a compact set of distinct detailed finalists."""
    ranked = rank_results(results)
    ranked = ranked.loc[ranked.sweep_pass.ne("screen")]
    profiles = []
    for rid, group in ranked.groupby("representation", sort=False):
        if rid not in selected:
            continue
        usable = group.loc[~group.flagged]
        pool = usable if not usable.empty else group.loc[group.coverage.ge(.5)]
        if len(pool):
            profiles.append(dict(pool.iloc[0], source_reason="Representative for " + rid))
        elif len(group):
            profiles.append(dict(group.iloc[0], source_reason="Highest valid score with low coverage"))
    candidate = ranked.loc[ranked.experiment_id.isin(scores)]
    preferred = candidate.loc[~candidate.flagged]
    if preferred.empty:
        preferred = candidate.loc[candidate.coverage.ge(.5)]
    finalists = []
    for criterion, key in (("Geometric finalist", "primary_silhouette"),
                           ("Thematic finalist", "cross_author_tag_lift"),
                           ("Granularity finalist", "clusters")):
        options = preferred.loc[~preferred.representation.isin([r["representation"] for r in finalists])].copy()
        if options.empty:
            break
        if key == "cross_author_tag_lift":
            options[key] = options.experiment_id.map(scores)
            options = options.loc[options[key].notna()]
        if key == "clusters":
            options = options.loc[~options.clusters.isin([r["clusters"] for r in finalists])]
        if not options.empty:
            finalists.append(dict(options.sort_values([key, "experiment_id"], ascending=[False, True]).iloc[0], finalist=criterion))
    for final in finalists:
        if final["experiment_id"] not in {row["experiment_id"] for row in profiles}:
            profiles.append(dict(final, source_reason=final["finalist"]))
    return pd.DataFrame(profiles), pd.DataFrame(finalists)


def main():
    args = parser(__doc__).parse_args()
    corpus = load_corpus()
    selected = tuple(args.representation or PRIMARY)
    if not set(selected).issubset(PRIMARY):
        raise ValueError(f"Select from {', '.join(PRIMARY)}.")
    STAGE.mkdir(parents=True, exist_ok=True)
    if not args.figures_only:
        neighbors = load_ranked_neighbors(corpus.paths, corpus.ids)
        results = []
        with threadpool_limits(limits=4):
            coarse = pilot(corpus, selected, args.algorithm, args.reuse)
            for rid in selected:
                sweep = Sweep(STAGE, "A", rid, 0, corpus.ids, corpus.matrix(rid), corpus.identity, args.reuse)
                records = run_sweep(sweep, args.algorithm, neighbor_ranks=neighbors[rid][1], coarse=coarse)
                results.extend(records)
                print(f"{rid}: {len(records)} quote experiments, "
                      f"{sum(row['status'] == 'valid' for row in records)} valid.", flush=True)
                publish_results(STAGE, records, merge=True)
        from clustering_interpretation import interpret_quotes

        with threadpool_limits(limits=4):
            interpret_quotes(STAGE, corpus, source_candidates)
    from clustering_figures import stage_figures

    stage_figures(STAGE, "A")
    print(f"Saved quote clustering to {STAGE}", flush=True)


if __name__ == "__main__":
    main()
