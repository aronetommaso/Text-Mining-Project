"""Fit direct and thematic clusters of screened English Quotes authors."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from author_representations import QUOTE_STAGE, author_stage, load_profile, make_authors
from clustering_experiments import (THRESHOLDS, Sweep, assignment, digest, load_corpus, parser, publish_results, rank_results,
                                    run_sweep, source_receipt, table)
from clustering_models import distance_spaces
from clustering_interpretation import author_profiles
from quote_preclustering_metrics import geometry_and_linear
from quote_representations import sha256_file


def validated_profiles(stage, authors):
    receipt = source_receipt(stage / "representation_receipt.json")
    path = stage / "author_representation_manifest.csv"
    if sha256_file(path) != receipt["outputs"].get(path.name):
        raise ValueError("Author representation manifest checksum mismatch.")
    rows = pd.read_csv(path).to_dict("records")
    if any("source_experiment" in row for row in rows):
        source = pd.read_csv(QUOTE_STAGE / "thematic_source_partitions.csv").set_index("experiment_id")
        for cid in {row["source_experiment"] for row in rows}:
            if cid not in source.index:
                raise ValueError(f"Unknown source quotation partition {cid}.")
            assignment(QUOTE_STAGE, source.loc[cid].to_dict() | {"experiment_id": cid})
        if any(row["source_assignment_sha256"] != source.at[row["source_experiment"], "assignment_sha256"] for row in rows):
            raise ValueError("The thematic profiles refer to superseded quote assignments.")
    for row in rows:
        matrix, index = load_profile(stage, row, authors)
        yield row, matrix, index


def choose_author_models(results):
    ranked = rank_results(results)
    selections = []
    for _, group in ranked.groupby(["representation", "threshold"]):
        usable = group.loc[~group.flagged]
        pool = usable if not usable.empty else group.loc[group.coverage.ge(.5)]
        if pool.empty:
            pool = group
        best = pool.iloc[0]
        selections.append(dict(best, selection_reason="Representative for profile and threshold"))
    return pd.DataFrame(selections, columns=[*ranked.columns, "selection_reason"])


def author_coordinates(stage, detail, profiles, authors):
    coordinates = []
    for rid in detail.representation.unique():
        x, idx, info = profiles[rid]
        positions = np.flatnonzero(idx.profile_valid.to_numpy(dtype=bool))
        if len(positions) < 3 or x.shape[1] < 2:
            continue
        matrix = x[positions]
        if "source_experiment" in info:
            matrix = np.sqrt(matrix)
        summary, _, points = geometry_and_linear(matrix)
        coordinates.append(pd.DataFrame(dict(representation=rid, author_id=authors.ids[positions],
                                               x=points[:, 0], y=points[:, 1], method=summary["linear_method"])))
    if coordinates:
        table(stage / "Interpretation" / "author_coordinates.csv", pd.concat(coordinates, ignore_index=True))


def main():
    args = parser(__doc__, author=True).parse_args()
    stage = author_stage(args.approach)
    approach = "B" if args.approach == "direct" else "C"
    corpus = load_corpus()
    authors = make_authors(corpus.metadata, corpus.ids)
    profiles = {record["representation"]: (matrix, index, record)
                for record, matrix, index in validated_profiles(stage, authors)}
    reps = args.representation or list(profiles)
    if not set(reps).issubset(profiles):
        raise ValueError(f"Unknown author representations: {sorted(set(reps) - set(profiles))}.")
    if not args.figures_only:
        with threadpool_limits(limits=4):
            for rid in reps:
                matrix, index, info = profiles[rid]
                records = []
                for n in args.threshold or THRESHOLDS:
                    mask = authors.supports(n) & index.profile_valid.to_numpy(dtype=bool)
                    if mask.sum() < 2:
                        print(f"{rid} threshold {n}: fewer than two valid profiles.", flush=True)
                        continue
                    context = dict(source_quote_clusters=int(info["source_quote_clusters"])) if approach == "C" else {}
                    sweep = Sweep(stage, approach, rid, n, authors.ids[mask], matrix[mask],
                                  digest([info["input_fingerprint"], info["matrix_sha256"]]), args.reuse, **context)
                    records.extend(run_sweep(sweep, args.algorithm))
                if records:
                    publish_results(stage, records, merge=True)
                    print(f"{rid}: {len(records)} author experiments.", flush=True)
            results = pd.read_csv(stage / "experiment_results.csv")
            detail = choose_author_models(results)
            table(stage / "detail_finalists.csv", detail)
            if not detail.empty:
                author_profiles(stage, corpus, authors, detail, profiles)
                author_coordinates(stage, detail, profiles, authors)
    from clustering_figures import stage_figures

    stage_figures(stage, approach)
    print(f"Saved author clustering to {stage}", flush=True)


if __name__ == "__main__":
    main()
