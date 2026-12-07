"""Publish the three final English Quotes partitions and their interpretation."""

import argparse
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from author_representations import author_stage, load_profile, make_authors, pool_vectors, thematic_profiles
from clustering_experiments import OUTPUT, assignment, digest, load_corpus, source_receipt, table
from quote_representations import sha256_file, write_json
from quote_similarity import ROOT, artifact_path


FINAL = ROOT / "Final"
SELECTED = {
    "A": ("QuoteLevel", "A-R11-3da4c738a945fa36", "R11", "LSA (100 dimensions)", "QuoteLevel"),
    "B": ("AuthorLevel/Direct", "B-A21-4ecef5d0e861fd95", "A21", "Mean Sentence-BERT author embeddings", "DirectAuthor"),
    "C": ("AuthorLevel/Thematic", "C-T11-3da4c738a945fa36-assigned-04dd7e70bc87d7fa",
          "T11-3da4c738a945fa36-assigned", "Quote-cluster thematic distributions", "ThematicAuthor"),
}
RATIONALE = {
    "A": "Full coverage, balanced group sizes and the strongest subsampling ARI among detailed quote finalists.",
    "B": "Full coverage, three reasonably sized groups and the strongest bootstrap ARI among full-coverage direct finalists.",
    "C": "Highest saved K-Means silhouette for the exact final quote source, with full coverage and zero singletons.",
}
ANALYSIS_MODULES = ("clustering_final.py", "clustering_final_analysis.py", "clustering_final_reports.py")
VERSIONS = {name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "wordcloud")}


class Evidence:
    """Resolve and verify the source artifacts used by the final publication."""

    def __init__(self):
        receipt = OUTPUT / "clustering_manifest.json"
        self.receipt = source_receipt(receipt)
        self.paths = {"Clustering/clustering_manifest.json": sha256_file(receipt)}

    def file(self, name):
        if name in self.paths:
            return artifact_path(ROOT, name)
        file = artifact_path(ROOT, name)
        value = sha256_file(file)
        if name.startswith("Clustering/") and value != self.receipt["outputs"].get(name.removeprefix("Clustering/")):
            raise ValueError(f"Clustering evidence checksum mismatch for {name}.")
        self.paths[name] = value
        return file

    def csv(self, name, **kwargs):
        return pd.read_csv(self.file(name), **kwargs)


@dataclass
class Partition:
    approach: str
    title: str
    filename: str
    source_stage: str
    row: dict
    ids: np.ndarray
    labels: np.ndarray
    silhouettes: np.ndarray
    features: object
    profile: dict | None = None

    @property
    def path(self):
        return FINAL / "Interpretation" / self.filename / "Tables"


def aligned(ids, expected, message):
    if not np.array_equal(ids, expected) or len(np.unique(ids)) != len(ids):
        raise ValueError(message)


def validate_partition(evidence, stage, row, expected):
    path = f"Clustering/{stage}"
    cached = source_receipt(evidence.file(f"{path}/Experiments/{row['experiment_id']}.json"))
    for name in ("assignment_sha256", "input_fingerprint", "hyperparameters", "assignment_path"):
        if cached[name] != row[name]:
            raise ValueError(f"Experiment receipt and table differ on {name}.")
    evidence.file(f"{path}/{row['assignment_path']}")
    arrays = assignment(OUTPUT / stage, row)
    aligned(arrays["ids"], expected, f"Canonical order differs for {row['experiment_id']}.")
    labels, scores = arrays["labels"], arrays["silhouette"]
    if len(labels) != len(expected) or not np.isfinite(scores).all() or (labels < 0).any() or (
        len(np.unique(labels)) != row["clusters"]
    ) or not np.isclose(scores.mean(), row["primary_silhouette"], atol=1e-7, rtol=0):
        raise ValueError(f"Inconsistent labels, coverage or silhouette for {row['experiment_id']}.")
    return arrays


def register_sources(evidence):
    for name in (
        "Preprocessing/preprocessing_summary.csv",
        "RepresentationAnalysis/Step3/PairwiseSimilarity/similarity_histograms.csv",
        "RepresentationAnalysis/Step3/random_baseline_summary.csv",
        "RepresentationAnalysis/Step3/similarity_summary.csv",
        "PreClustering/Step4/projection_coordinates.csv",
        "Clustering/author_threshold_summary.csv",
        "Clustering/QuoteLevel/Interpretation/observed_metadata_coherence.csv",
        "Clustering/QuoteLevel/Interpretation/matched_random_partitions.csv",
        "Clustering/Robustness/bootstrap_author_profiles.csv",
        "Clustering/Robustness/refit_results.csv",
        "Clustering/Robustness/threshold_author_membership.csv",
        "Clustering/stability_summary.csv",
        "Clustering/cross_approach_comparison.csv",
    ):
        evidence.file(name)


def load_final_inputs(evidence):
    corpus = load_corpus()
    if evidence.receipt["input_fingerprints"] != corpus.identity:
        raise ValueError("The clustering receipt refers to a different validated common corpus.")
    register_sources(evidence)
    authors = make_authors(corpus.metadata, corpus.ids)
    eligible = authors.supports(5)
    author_ids = authors.ids[eligible]
    partitions = {}
    for key, (stage, identifier, rep, title, filename) in SELECTED.items():
        rows = evidence.csv(f"Clustering/{stage}/experiment_results.csv").set_index("experiment_id", drop=False)
        row = rows.loc[identifier].to_dict()
        expected_k = {"A": 30, "B": 3, "C": 12}[key]
        expected_algorithm = "K-Means" if key == "C" else "Spherical K-Means"
        if row["representation"] != rep or row["algorithm"] != expected_algorithm or row["requested_k"] != expected_k                 or row["threshold"] != (0 if key == "A" else 5) or row["status"] != "valid":
            raise ValueError(f"Saved configuration changed for approach {key}.")
        arrays = validate_partition(evidence, stage, row, corpus.ids if key == "A" else author_ids)
        profile = None
        if key == "A":
            features = corpus.matrix(rep)
        else:
            profile = evidence.csv(f"Clustering/{stage}/author_representation_manifest.csv").set_index("representation", drop=False).loc[rep].to_dict()
            for field in ("matrix_path", "row_path"):
                evidence.file(f"Clustering/{stage}/{profile[field]}")
            features, index = load_profile(OUTPUT / stage, profile, authors)
            if not index.loc[eligible, "profile_valid"].all():
                raise ValueError("An eligible final author profile is invalid.")
            features = features[eligible]
        partitions[key] = Partition(key, title, filename, stage, row, arrays["ids"], arrays["labels"],
                                    arrays["silhouette"], features, profile)

    a, b, c = partitions.values()
    if len(a.ids) != 2478 or len(b.ids) != 108:
        raise ValueError("Final study populations changed.")
    members = [authors.members[i] for i in np.flatnonzero(eligible)]
    if not np.allclose(pool_vectors(corpus.matrix("R21"), members)[0], b.features, atol=1e-8, rtol=0):
        raise ValueError("Direct profiles differ from the mean of the selected quote vectors.")
    if c.profile["source_experiment"] != a.row["experiment_id"] or             c.profile["source_assignment_sha256"] != a.row["assignment_sha256"]:
        raise ValueError("Thematic profiles must use the exact official quote assignment.")
    rep = c.row["representation"]
    prefix = f"Clustering/{c.source_stage}/Representations/{rep}"
    counts, probs, cols, valid, _, _ = thematic_profiles(a.labels, members)
    path = evidence.file(prefix + "_counts.npz")
    if c.profile["counts_sha256"] != sha256_file(path):
        raise ValueError("Thematic count fingerprint changed.")
    with np.load(path, allow_pickle=False) as data:
        aligned(data["canonical_quote_ids"], a.ids, "Thematic quote IDs are misaligned.")
        aligned(data["author_ids"], c.ids, "Thematic author IDs are misaligned.")
        if not (np.array_equal(data["source_labels"], a.labels) and np.array_equal(data["counts"], counts)
                and np.array_equal(data["source_clusters"], cols)):
            raise ValueError("Thematic counts differ from the official quote labels.")
    columns = evidence.csv(prefix + "_columns.csv")
    if not np.array_equal(columns.source_cluster, np.arange(30)) or not valid.all() or not np.allclose(c.features, probs):
        raise ValueError("Thematic profile columns or probabilities are invalid.")
    for key in ("B", "C"):
        model = partitions[key]
        evidence.file(f"Clustering/{model.source_stage}/Interpretation/author_coordinates.csv")
        if key == "C":
            results = evidence.csv(f"Clustering/{model.source_stage}/experiment_results.csv")
            for n in (10, 20):
                row = results.loc[results.representation.eq(rep) & results.threshold.eq(n) &
                                  results.algorithm.eq("K-Means") & results.requested_k.eq(12)].iloc[0].to_dict()
                validate_partition(evidence, model.source_stage, row, authors.ids[authors.supports(n)])
    return corpus, authors, partitions


def output_hashes():
    return {path.relative_to(FINAL).as_posix(): sha256_file(path)
            for path in sorted(FINAL.rglob("*")) if path.is_file() and path.name != "final_manifest.json"}


def valid_cache(saved, layer, identity):
    files = saved.get(layer + "_files", {})
    return saved.get(layer + "_identity") == identity and bool(files) and all(
        (FINAL / file).is_file() and sha256_file(FINAL / file) == checksum for file, checksum in files.items())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse", action="store_true", help="Reuse verified tables and figures.")
    mode.add_argument("--figures-only", action="store_true", help="Render from verified final analytical tables.")
    args = parser.parse_args()
    evidence = Evidence()
    with threadpool_limits(limits=4):
        corpus, authors, models = load_final_inputs(evidence)
    manifest = FINAL / "final_manifest.json"
    saved = source_receipt(manifest) if (args.reuse or args.figures_only) and manifest.is_file() else {}
    here = Path(__file__).parent
    core_code = {name: sha256_file(here / name) for name in ANALYSIS_MODULES}
    source_ids = {key: value.row["assignment_sha256"] for key, value in models.items()}
    analysis_identity = digest([core_code, source_ids, evidence.paths, corpus.identity, VERSIONS])
    figure_identity = digest([analysis_identity, sha256_file(here / "clustering_storytelling.py")])
    cached = valid_cache(saved, "analysis", analysis_identity)
    if args.reuse and cached and valid_cache(saved, "figure", figure_identity):
        print(f"Reused verified final clustering at {FINAL}")
        return
    if args.figures_only and not cached:
        raise ValueError("Figure regeneration requires the current verified final analysis tables.")
    FINAL.mkdir(parents=True, exist_ok=True)
    if not cached:
        from clustering_final_analysis import analyze
        from clustering_final_reports import write_reports

        with threadpool_limits(limits=4):
            analyze(evidence, corpus, authors, models)
            write_reports(models)
        hashes = output_hashes()
        analysis_files = {file: value for file, value in hashes.items()
                          if file.startswith(("Selection/", "Reports/", "Interpretation/")) and
                          "/Figures/" not in file and "/ClusterCards/" not in file and
                          not file.endswith(("figure_catalog.csv", "figure_catalog.md", "storytelling.md"))}
    else:
        analysis_files = saved["analysis_files"]

    from clustering_storytelling import render

    render()
    hashes = output_hashes()
    write_json(manifest, dict(analysis_identity=analysis_identity, figure_identity=figure_identity,
                              analysis_files=analysis_files,
                              figure_files={file: value for file, value in hashes.items() if file not in analysis_files},
                              source_artifacts=evidence.paths, configurations={key: model.row["experiment_id"] for key, model in models.items()},
                              assignment_hashes=source_ids, code=core_code, versions=VERSIONS, outputs=hashes))
    print(f"Saved final clustering report and figures to {FINAL}", flush=True)


if __name__ == "__main__":
    main()
