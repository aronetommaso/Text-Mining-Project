"""Validate clustering inputs and persist resumable experiment records."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.utils.extmath import row_norms
from threadpoolctl import threadpool_limits

from clustering_models import Fit, distance_spaces, evaluate, fit_model, hierarchy, hierarchy_cuts
from quote_preclustering import PRIMARY, checked_row_alignment, load_step3
from quote_representations import sha256_file, write_json
from quote_similarity import ROOT, align_main_metadata, artifact_path, load_inputs, read_matrix


OUTPUT = ROOT / "Clustering"
DIMENSIONS = dict(zip(PRIMARY, (7114, 6974, 16875, 100, 50, 384)))
THRESHOLDS = (5, 10, 20)
ALGORITHMS = ("K-Means", "Spherical K-Means", "HAC", "DBSCAN", "HDBSCAN")
QUANTILES = (.05, .10, .20, .35, .50, .65, .80, .90, .95)
VERSIONS = {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "pandas")}
CORE_CODE = {name: sha256_file(Path(__file__).with_name(name))
             for name in ("clustering_models.py", "clustering_experiments.py")}


def digest(payload):
    return sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False, float_format="%.12g")
    temporary.replace(path)


def save_arrays(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def source_receipt(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Corpus:
    inputs: object
    paths: dict
    valid: pd.DataFrame
    rows: np.ndarray
    metadata: object
    traits: dict
    step4: dict
    identity: dict

    @property
    def ids(self):
        return self.valid.canonical_quote_id.to_numpy()

    def matrix(self, rid):
        x = read_matrix(self.inputs.matrix_paths[rid])
        if x.shape != (len(self.inputs.corpus.index), DIMENSIONS[rid]):
            raise ValueError(f"{rid} does not match the saved row and dimension inventory.")
        x = x[self.rows]
        if not np.allclose(row_norms(x.astype(np.float64)), 1, atol=2e-6, rtol=0):
            raise ValueError(f"{rid} contains invalid or nonunit rows.")
        return x


def load_corpus():
    inputs = load_inputs(ROOT / "Representation" / "Step2", ROOT / "DataPreparation", ROOT / "Preprocessing")
    paths, hashes, valid, excluded, rows = load_step3(ROOT / "RepresentationAnalysis" / "Step3", inputs)
    root = ROOT / "PreClustering" / "Step4"
    manifest = root / "analysis_manifest.json"
    receipt = source_receipt(manifest)
    if receipt["settings"]["step3_files"] != hashes or any(
        receipt["settings"][key] != inputs.identity[key] for key in ("step2_input_identity", "step2_files", "corpus_files")
    ):
        raise ValueError("Step 4 and Step 3 refer to different input artifacts.")
    files = ("Validation/valid_corpus.csv", "Validation/excluded_quotes.csv", "projection_coordinates.csv",
             "LocalDensity/quote_distances.csv", "representation_shortlist.csv")
    saved = {name: artifact_path(root, name) for name in files}
    for name, path in saved.items():
        if sha256_file(path) != receipt["outputs"].get(name):
            raise ValueError(f"Step 4 checksum mismatch for {name}.")
    checked_row_alignment(pd.read_csv(saved[files[0]]), valid)
    if not pd.read_csv(saved[files[1]], keep_default_na=False).equals(excluded) or len(valid) != 2478:
        raise ValueError("Step 4 and Step 3 quote populations differ.")
    shortlist = pd.read_csv(saved["representation_shortlist.csv"])
    if tuple(shortlist.loc[shortlist.primary, "representation_id"]) != PRIMARY or any(
        inputs.manifest.at[rid, "dimensions"] != dim for rid, dim in DIMENSIONS.items()
    ):
        raise ValueError("The validated shortlist or representation dimensions have changed.")
    meta, traits = align_main_metadata(inputs, rows)
    identity = dict(step2=inputs.identity, step3=hashes, step4=sha256_file(manifest), ordered_ids=digest(valid.canonical_quote_id.tolist()))
    return Corpus(inputs, paths, valid, rows, meta, traits, saved, identity)


def parser(description, author=False):
    arg = argparse.ArgumentParser(description=description)
    if author:
        arg.add_argument("--approach", choices=("direct", "thematic"), required=True)
        arg.add_argument("--threshold", type=int, choices=THRESHOLDS, nargs="+")
    arg.add_argument("--representation", nargs="+")
    arg.add_argument("--algorithm", nargs="+", choices=ALGORITHMS)
    mode = arg.add_mutually_exclusive_group()
    mode.add_argument("--reuse", action="store_true")
    mode.add_argument("--figures-only", action="store_true")
    return arg


def specification(algorithm, metric, **params):
    return dict(algorithm=algorithm, fit_metric=metric, seed=42, params=params)


def configurations(n, approach, distances, neighbor_ranks=None, starts=20):
    quote = approach == "A"
    thematic = approach == "C"
    primary = "hellinger" if thematic else "cosine"
    for k in range(2, min(30 if quote else 15, n - 1) + 1):
        yield specification("K-Means", "euclidean", k=k, starts=starts)
        yield specification("Spherical K-Means", "cosine", k=k, starts=starts)
        for method in ("single", "complete", "average"):
            yield specification("HAC", primary, k=k, linkage=method)
            if thematic:
                yield specification("HAC", "jensen_shannon", k=k, linkage=method)
        yield specification("HAC", primary if thematic else "euclidean", k=k, linkage="ward")
    minimums = (5, 10, 15, 20) if quote else (2, 3, 5, 8)
    sizes = (10, 20, 30, 50) if quote else (3, 5, 8, 10, 15)
    for metric in distances:
        if metric == "euclidean":
            continue
        if n > 1 and neighbor_ranks is None:
            d = distances[metric].copy()
            np.fill_diagonal(d, np.inf)
            ranked = np.sort(d, axis=1)
        for m in minimums:
            if m > n:
                yield specification("DBSCAN", metric, eps=None, min_samples=m)
            else:
                k_distances = 1 - neighbor_ranks[:, m - 2] if neighbor_ranks is not None else ranked[:, m - 2]
                for eps in np.unique(np.maximum(np.quantile(k_distances, QUANTILES), np.finfo(float).eps)):
                    yield specification("DBSCAN", metric, eps=float(eps), min_samples=m)
        for size in sizes:
            for m in ((5, 10, 20) if quote else minimums):
                yield specification("HDBSCAN", metric, min_cluster_size=size, min_samples=m)


class Sweep:
    def __init__(self, path, approach, representation, threshold, ids, x, fingerprint, reuse, **context):
        self.path, self.ids = path, np.asarray(ids)
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Expected distinct canonical observations.")
        self.run = dict(approach=approach, representation=representation, threshold=threshold, **context)
        self.identity = digest(dict(run=self.run, upstream=fingerprint, ids=self.ids.tolist(), versions=VERSIONS, code=CORE_CODE))
        self.reuse = reuse
        self.primary = "hellinger" if approach == "C" else "cosine"
        self.features, self.distances = distance_spaces(x, approach == "C")
        self.hierarchies = {}
        (path / "Experiments").mkdir(parents=True, exist_ok=True)

    def experiment(self, spec, pass_name="full"):
        algorithm, metric, params = spec["algorithm"], spec["fit_metric"], spec["params"]
        variant = params.get("linkage", metric)
        eid = f"{self.run['approach']}-{self.run['representation']}-{digest([self.identity, spec, pass_name])[:16]}"
        record = self.path / "Experiments" / f"{eid}.json"
        assignment = self.path / "Assignments" / f"{eid}.npz"
        if self.reuse and record.is_file():
            old = source_receipt(record)
            if old["input_fingerprint"] == self.identity and (
                not old.get("assignment_path") or (
                    assignment.is_file() and sha256_file(assignment) == old.get("assignment_sha256")
                )
            ) and (not old.get("hierarchy_path") or (
                (self.path / old["hierarchy_path"]).is_file()
                and sha256_file(self.path / old["hierarchy_path"]) == old.get("hierarchy_sha256")
            )) and old["status"] != "failed":
                return old
        result = dict(**self.run, experiment_id=eid, algorithm=algorithm, fit_metric=metric, variant=variant,
                      seed=spec["seed"], hyperparameters=json.dumps(params, sort_keys=True), requested_k=params.get("k"),
                      sweep_pass=pass_name, observations=len(self.ids), status="skipped", error=None,
                      input_fingerprint=self.identity, primary_silhouette=None, assignment_path=None)
        if len(self.ids) < 3 or (algorithm == "DBSCAN" and params["eps"] is None) or (
            algorithm == "HDBSCAN" and (params["min_samples"] > len(self.ids) or 2 * params["min_cluster_size"] > len(self.ids))
        ):
            result["error"] = "Population too small for this model to yield two clusters."
        else:
            start = perf_counter()
            try:
                if algorithm == "HAC":
                    key = (metric, variant)
                    if key not in self.hierarchies:
                        z, corr = hierarchy(self.distances[metric], variant)
                        cuts = hierarchy_cuts(z, range(2, min(30, len(self.ids) - 1) + 1))
                        hpath = self.path / "Experiments" / f"tree-{digest([self.identity, key])[:20]}.npz"
                        save_arrays(hpath, linkage=z)
                        self.hierarchies[key] = cuts, corr, hpath, sha256_file(hpath)
                    cuts, corr, hpath, checksum = self.hierarchies[key]
                    fit = Fit(cuts[params["k"]], {})
                    result.update(hierarchy_path=hpath.relative_to(self.path).as_posix(), hierarchy_sha256=checksum,
                                  cophenetic=float(corr) if np.isfinite(corr) else None)
                else:
                    fit = fit_model(self.features, self.distances, spec)
                result["fit_seconds"] = perf_counter() - start
                start = perf_counter()
                metrics, scores = evaluate(fit.labels, self.distances, self.primary, self.distances.get("cosine"))
                result.update(metrics, evaluation_seconds=perf_counter() - start, objective=fit.objective,
                              iterations=fit.iterations, convergence=fit.convergence)
                save_arrays(assignment, ids=self.ids, labels=fit.labels, silhouette=scores, **fit.artifacts)
                result.update(assignment_path=assignment.relative_to(self.path).as_posix(), assignment_sha256=sha256_file(assignment),
                              status="valid" if metrics["primary_silhouette"] is not None else "degenerate")
            except (ValueError, RuntimeError, FloatingPointError, MemoryError) as error:
                result.update(status="failed", error=f"{type(error).__name__}: {error}")
        write_json(record, result)
        return result


def refine_epsilon(sweep, results, neighbor_ranks=None):
    extra = []
    density = pd.DataFrame([r for r in results if r["algorithm"] == "DBSCAN" and r["status"] not in ("failed", "skipped")])
    if density.empty:
        return extra
    for metric, group in density.groupby("fit_metric"):
        if (group.status.eq("valid") & group.coverage.ge(.9)).any():
            continue
        group = group.assign(params=group.hyperparameters.map(json.loads))
        group["m"] = group.params.map(lambda p: p["min_samples"])
        group["eps"] = group.params.map(lambda p: p["eps"])
        ranked = None
        if neighbor_ranks is None:
            d = sweep.distances[metric].copy()
            np.fill_diagonal(d, np.inf)
            ranked = np.sort(d, axis=1)
        for m, rows in group.groupby("m"):
            values = 1 - neighbor_ranks[:, m - 2] if ranked is None else ranked[:, m - 2]
            ordered = rows.sort_values("eps")
            e, c = ordered.eps.to_numpy(), ordered.coverage.to_numpy()
            candidates = list(np.quantile(values, [.01, .99]))
            for limit in (.5, .75, .9):
                candidates.extend(((e[:-1] + e[1:]) / 2)[(c[:-1] < limit) != (c[1:] < limit)])
            for eps in sorted(set(np.maximum(candidates, np.finfo(float).eps)) - set(e)):
                spec = specification("DBSCAN", metric, eps=float(eps), min_samples=int(m))
                extra.append(sweep.experiment(spec, "density_refinement"))
    return extra


def run_sweep(sweep, algorithms=None, neighbor_ranks=None, coarse=False):
    results = []
    staged = coarse and sweep.run["approach"] == "A"
    choices = list(configurations(len(sweep.ids), sweep.run["approach"], sweep.distances, neighbor_ranks,
                                  starts=5 if staged else 20))
    for spec in choices:
        name = spec["algorithm"]
        if algorithms is None or name in algorithms:
            results.append(sweep.experiment(spec, "screen" if staged and name in ALGORITHMS[:2] else "full"))
    if staged:
        screening = pd.DataFrame([row for row in results if row["sweep_pass"] == "screen" and row["status"] == "valid"])
        if not screening.empty:
            for name, group in screening.groupby("algorithm"):
                top = group.sort_values("primary_silhouette", ascending=False).requested_k.head(3)
                for k in sorted({int(k + delta) for k in top for delta in (-1, 0, 1) if 2 <= k + delta <= 30}):
                    results.append(sweep.experiment(specification(name, "euclidean" if name == "K-Means" else "cosine",
                                                                  k=k, starts=20), "refit"))
    if algorithms is None or "DBSCAN" in algorithms:
        results.extend(refine_epsilon(sweep, results, neighbor_ranks))
    return results


def assignment(path, row):
    file = path / row["assignment_path"]
    if sha256_file(file) != row["assignment_sha256"]:
        raise ValueError(f"Assignment checksum mismatch for {row['experiment_id']}.")
    with np.load(file, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def is_flagged(row):
    return (row.clusters <= 2 or row.largest_share > .8 or row.coverage < .5
            or row.singleton_clusters / row.clusters > .2)


def rank_results(results):
    valid = results.loc[results.status.eq("valid")].copy()
    if valid.empty:
        return valid
    valid["flagged"] = valid.apply(is_flagged, axis=1)
    return valid.sort_values(["primary_silhouette", "coverage", "experiment_id"], ascending=[False, False, True])


def selections(results):
    ranked = rank_results(results)
    if ranked.empty:
        return ranked.copy(), ranked.copy()
    best, retained = [], []
    for _, group in ranked.groupby(["representation", "threshold", "algorithm", "fit_metric", "variant"], dropna=False):
        final = group.loc[group.sweep_pass.ne("screen")]
        chosen = final if not final.empty else group
        best.append(dict(chosen.iloc[0], selection_reason="Maximum silhouette"))
        if group.iloc[0].sweep_pass == "screen":
            best.append(dict(group.iloc[0], selection_reason="Maximum screening silhouette"))
        retained.append(dict(chosen.iloc[0], selection_reason="Maximum silhouette"))
        alternative = chosen.loc[~chosen.flagged]
        if chosen.iloc[0].flagged and not alternative.empty:
            retained.append(dict(alternative.iloc[0], selection_reason="Non-degenerate alternative"))
        if group.iloc[0].algorithm in ALGORITHMS[-2:]:
            for threshold in (.50, .75, .90):
                available = group.loc[group.coverage.ge(threshold)]
                if not available.empty:
                    best.append(dict(available.iloc[0], selection_reason=f"Maximum at coverage ≥ {threshold:.0%}"))
    return pd.DataFrame(best), pd.DataFrame(retained)


def publish_results(path, records, merge=False):
    current = pd.DataFrame(records)
    file = path / "experiment_results.csv"
    if merge and file.is_file():
        saved = pd.read_csv(file)
        if not current.empty:
            # Replace every swept family for a population, including superseded input fingerprints.
            columns = ["representation", "threshold", "algorithm"]
            keys = pd.MultiIndex.from_frame(current[columns].fillna(""))
            old = pd.MultiIndex.from_frame(saved[columns].fillna(""))
            saved = saved.loc[~old.isin(keys)]
        current = pd.concat([saved, current], ignore_index=True)
    table(file, current)
    best, selected = selections(current)
    table(path / "best_configurations.csv", best if len(best.columns) else current.iloc[:0])
    table(path / "selected_configurations.csv", selected if len(selected.columns) else current.iloc[:0])
    return current
