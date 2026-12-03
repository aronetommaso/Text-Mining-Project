"""Build and audit the aligned Step 2 representations for English Quotes."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import row_norms
from threadpoolctl import threadpool_limits

from representation_eda import DEFAULT_MODEL
from text_representations import (GLOVE_DEFAULT, MINILM_FILES, MINILM_REVISION, MiniLMEncoder, load_glove_vocabulary,
                                  pool_glove, resolve_minilm_snapshot)


ROOT = Path(__file__).resolve().parent / "output" / "Authors"
FAMILY_DIRS = {"sparse": "Sparse", "lsa": "LSA", "glove": "GloVe", "sbert": "SentenceBERT"}
FAMILY_IDS = dict(zip(FAMILY_DIRS, ((1, 9), (10, 15), (16, 19), (20, 21))))
VOCABULARY_EXPECTATIONS = {"p4": 7114, "p5": 6974, "p7": 6969, "p9": 5138, "p10": 5587}
INSPECT_TERMS = ("not", "never", "love", "life", "people", "world", "said", "say", "harry", "dumbledore", "jace", "clary")
SELECTED_NAMES = ("clary", "jace", "harry", "hermione", "dumbledore", "gandalf", "katniss", "tessa")
INDEX_COLUMNS = ["representation_row", "quote_id", "canonical_quote_id"]
SEED = 42


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


@dataclass
class Corpus:
    quotes: pd.DataFrame
    authors: pd.DataFrame
    index: pd.DataFrame
    records: list[dict]
    tokens: dict[str, list[list[str]]]
    step1: pd.DataFrame
    fingerprints: dict[str, str]


def adjacent_bigrams(words: list[str], sentence_lengths: list[int], kept: list[int] | None = None):
    """Yield bigrams on original P4 positions within each exported sentence."""
    if any(n <= 0 for n in sentence_lengths) or sum(sentence_lengths) != len(words):
        raise ValueError("P4 sentence lengths must partition all tokens into nonempty sentences.")
    if kept is not None and (kept != sorted(set(kept)) or any(i < 0 or i >= len(words) for i in kept)):
        raise ValueError("Retained P4 positions must be increasing, unique, and in range.")
    active = set(kept) if kept is not None else set(range(len(words)))
    start = 0
    for length in sentence_lengths:
        stop = start + length
        for i in range(start, stop - 1):
            if i in active and i + 1 in active:
                yield f"{words[i]} {words[i + 1]}"
        start = stop


def load_corpus(prepared: Path, preprocessing: Path) -> Corpus:
    paths = {"clean_quotes": prepared / "quotes_clean.jsonl", "screened_authors": prepared / "quotes_authors.jsonl",
             "preprocessing_variants": preprocessing / "preprocessing_variants.jsonl",
             "preprocessing_row_index": preprocessing / "preprocessing_row_index.csv",
             "preprocessing_summary": preprocessing / "preprocessing_summary.csv"}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(f"Missing Step 2 input {path}. Prepare the quote corpus and run quote_preprocessing.py.")
    fingerprints = {key: sha256_file(path) for key, path in paths.items()}
    index = pd.read_csv(paths["preprocessing_row_index"])[INDEX_COLUMNS]
    if index.empty or not np.array_equal(index["representation_row"], np.arange(len(index))):
        raise ValueError("The preprocessing row index must have consecutive zero-based rows.")
    if index.isna().any().any() or not index["canonical_quote_id"].is_unique:
        raise ValueError("The preprocessing index needs a unique canonical ID in each row.")
    quotes = pd.read_json(paths["clean_quotes"], lines=True).set_index("canonical_quote_id", drop=False)
    if not quotes.index.is_unique or set(quotes.index) != set(index["canonical_quote_id"]):
        raise ValueError("Cleaned quote IDs do not match the preprocessing index.")
    quotes = quotes.loc[index["canonical_quote_id"]].reset_index(drop=True)
    if not quotes["quote_id"].equals(index["quote_id"]) or not quotes["quote_text"].map(lambda x: isinstance(x, str)).all():
        raise ValueError("The prepared text and quote IDs must match the preprocessing index.")
    authors = pd.read_json(paths["screened_authors"], lines=True)
    if not set(authors["canonical_quote_id"]).issubset(index["canonical_quote_id"]):
        raise ValueError("The screened author corpus includes a quote outside the representation corpus.")
    with paths["preprocessing_variants"].open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    if not pd.DataFrame(records, columns=INDEX_COLUMNS).equals(index):
        raise ValueError("The token artifact row order or quote identifiers differ from the preprocessing index.")
    tokens = {variant: [record["tokens"][variant] for record in records] for variant in ("p0", *VOCABULARY_EXPECTATIONS)}
    if any(not isinstance(token, str) or not token or any(char.isspace() for char in token)
           for documents in tokens.values() for words in documents for token in words):
        raise ValueError("The exported tokens must be nonempty words without embedded whitespace.")
    for i, record in enumerate(records):
        words = tokens["p4"][i]
        positions = record["retained_p4_positions"]["p5"]
        # Validate sentence metadata and retained positions even for independent dense runs.
        tuple(adjacent_bigrams(words, record["p4_sentence_lengths"], positions))
        if [words[pos] for pos in positions] != tokens["p5"][i]:
            raise ValueError(f"The retained positions do not reconstruct P5 for row {i}.")
        if any(len(tokens[variant][i]) != len(positions) for variant in ("p9", "p10")):
            raise ValueError(f"Morphological variants do not align with P5 for row {i}.")
    step1 = pd.read_csv(paths["preprocessing_summary"]).set_index("variant_id")
    return Corpus(quotes, authors, index, records, tokens, step1, fingerprints)


class Artifacts:
    """Persist matrices and publish a shared manifest for completed representation families."""

    def __init__(self, path: Path, corpus: Corpus):
        self.path, self.corpus = path, corpus
        self.path.mkdir(parents=True, exist_ok=True)
        self.identity = sha256(json.dumps(corpus.fingerprints, sort_keys=True).encode()).hexdigest()
        self.index_file = path / "row_index.csv"
        stamp = path / "input_fingerprints.json"
        if stamp.exists():
            prior = json.loads(stamp.read_text(encoding="utf-8"))
            if prior["input_identity"] != self.identity or not self.index_file.is_file() \
                    or prior["saved_row_index_sha256"] != sha256_file(self.index_file):
                raise ValueError(f"Inputs or row index changed in {path}. Choose a new --output-dir for these inputs.")
        else:
            if self.index_file.exists() or (path / "representation_summary.csv").exists():
                raise ValueError(f"Use a separate Step 2 output directory to preserve the existing representations in {path}.")
            corpus.index.to_csv(self.index_file, index=False)
            write_json(stamp, {"input_identity": self.identity, **corpus.fingerprints,
                               "saved_row_index_sha256": sha256_file(self.index_file)})
        self.row_sha = sha256_file(self.index_file)

    def family_path(self, family: str) -> Path:
        return self.path / FAMILY_DIRS[family]

    def state(self, family: str) -> dict:
        file = self.family_path(family) / "build_receipt.json"
        return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}

    def verify_receipt(self, receipt: dict, settings: dict | None = None) -> bool:
        if receipt.get("status") != "complete" or receipt.get("input_identity") != self.identity \
                or receipt.get("row_index_sha256") != self.row_sha or (settings is not None and receipt["settings"] != settings):
            return False
        return all((self.path / file).is_file() and sha256_file(self.path / file) == digest
                   for file, digest in receipt["artifacts"].items())

    def publish(self) -> None:
        receipts = {family: self.state(family) for family in FAMILY_DIRS}
        complete = {family: entry for family, entry in receipts.items() if self.verify_receipt(entry)}
        if "lsa" in complete:
            dependencies = complete["lsa"]["settings"]["source_matrices"]
            sparse_hashes = complete.get("sparse", {}).get("artifacts", {})
            if any(sparse_hashes.get(file) != digest for file, digest in dependencies.items()):
                complete.pop("lsa")
        for filename, key in [("representation_manifest.csv", "manifest"), ("representation_summary.csv", "summary"),
                              ("zero_vectors.csv", "zero_vectors"), ("runtime_breakdown.csv", "runtimes")]:
            records = [row for entry in complete.values() for row in entry[key]]
            if key == "zero_vectors" and not records:
                pd.DataFrame(columns=["representation_id", *INDEX_COLUMNS]).to_csv(self.path / filename, index=False)
            elif records:
                table = pd.DataFrame(records)
                if key != "runtimes":
                    table = table.sort_values("representation_id", kind="stable")
                table.to_csv(self.path / filename, index=False, float_format="%.9g")
            elif (self.path / filename).exists():
                pd.DataFrame(columns=pd.read_csv(self.path / filename, nrows=0).columns).to_csv(self.path / filename, index=False)


class FamilyBuild:
    """Collect valid matrices, diagnostics and timings for one representation family."""

    def __init__(self, artifacts: Artifacts, family: str, settings: dict):
        self.artifacts, self.family, self.settings = artifacts, family, settings
        self.path = artifacts.family_path(family)
        self.path.mkdir(parents=True, exist_ok=True)
        self.manifest, self.summary, self.zero_vectors, self.runtimes = [], [], [], []
        write_json(self.path / "build_receipt.json", {"status": "in_progress"})

    def timing(self, label: str, seconds: float, scope: str = "shared") -> None:
        self.runtimes.append({"family": FAMILY_DIRS[self.family], "operation": label, "scope": scope, "seconds": seconds})

    def table(self, name: str, data: pd.DataFrame) -> None:
        data.to_csv(self.path / name, index=False, float_format="%.9g")

    def matrix(self, rid: str, name: str, variant: str, matrix, before: np.ndarray, seconds: float, *,
               dimensions: int, weighting: str, ngrams: str = "", min_df: int | None = None, vocab: str = "",
               source: str = "", revision: str = "", seed: int | None = None, l2: bool = True,
               normalized_copy=None, model_metadata: str = "") -> None:
        index = self.artifacts.corpus.index
        if matrix.shape != (len(index), dimensions):
            raise ValueError(f"{rid} has unexpected shape {matrix.shape}.")
        is_sparse = sparse.issparse(matrix)
        if is_sparse:
            matrix = matrix.tocsr()
            matrix.eliminate_zeros()
            entries = matrix.data
            nonzero = matrix.getnnz(axis=1)
            memory = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
        else:
            entries = matrix
            nonzero = np.count_nonzero(matrix, axis=1)
            memory = matrix.nbytes
        if np.isnan(entries).any() or np.isinf(entries).any():
            raise ValueError(f"{rid} contains nonfinite values.")
        norms = row_norms(matrix.astype(np.float64))
        zero = nonzero == 0
        if not np.array_equal(zero, norms == 0) or not np.array_equal(zero, before == 0) \
                or (l2 and not np.allclose(norms[~zero], 1, atol=2e-6, rtol=0)):
            raise ValueError(f"{rid} failed zero-vector or normalization validation.")
        if vocab:
            columns = pd.read_csv(self.path / vocab, keep_default_na=False)
            if not np.array_equal(columns["matrix_column"], np.arange(dimensions)) or not columns["feature_name"].is_unique:
                raise ValueError(f"{rid} vocabulary does not match the matrix column order.")
        file = self.path / f"{rid}{'.npz' if is_sparse else '.npy'}"
        if is_sparse:
            sparse.save_npz(file, matrix)
        else:
            np.save(file, matrix, allow_pickle=False)
        supplementary = ""
        if normalized_copy is not None:
            copy_norms = row_norms(normalized_copy.astype(np.float64))
            if not np.array_equal(copy_norms == 0, zero) or not np.allclose(copy_norms[~zero], 1, atol=2e-6, rtol=0):
                raise ValueError(f"{rid} has an invalid L2-normalized companion.")
            copy_path = self.path / f"{rid}_l2.npz"
            sparse.save_npz(copy_path, normalized_copy.tocsr())
            supplementary = copy_path.relative_to(self.artifacts.path).as_posix()
        self.manifest.append({
            "representation_id": rid, "name": name, "family": FAMILY_DIRS[self.family], "preprocessing_variant": variant,
            "input_identity": self.artifacts.identity, "row_index_sha256": self.artifacts.row_sha, "feature_weighting": weighting,
            "ngrams": ngrams, "minimum_document_frequency": min_df, "dimensions": dimensions,
            "normalization": "L2" if l2 else "Raw with L2 companion", "model_source": source, "model_revision": revision,
            "random_state": seed, "matrix_file": file.relative_to(self.artifacts.path).as_posix(), "matrix_sha256": sha256_file(file),
            "row_index_file": "row_index.csv", "vocabulary_file": f"{self.path.name}/{vocab}" if vocab else "",
            "l2_companion_file": supplementary, "model_metadata_file": model_metadata,
        })
        density = float(nonzero.sum() / (len(index) * dimensions))
        self.summary.append({
            "representation_id": rid, "name": name, "family": FAMILY_DIRS[self.family], "variant": variant,
            "quotes": len(index), "dimensions": dimensions, "nonzero_entries": int(nonzero.sum()),
            "density": density, "sparsity": 1 - density, "mean_nonzero_per_quote": float(nonzero.mean()),
            "median_nonzero_per_quote": float(np.median(nonzero)), "zero_vectors": int(zero.sum()),
            "l2_norm_minimum": float(norms.min()), "l2_norm_median": float(np.median(norms)), "l2_norm_mean": float(norms.mean()),
            "l2_norm_maximum": float(norms.max()), "input_l2_norm_mean_nonzero": float(before[~zero].mean()) if np.any(~zero) else 0,
            "output_l2_norm_mean_nonzero": float(norms[~zero].mean()) if np.any(~zero) else 0,
            "has_nan": False, "has_infinite": False, "matrix_storage_bytes": memory, "saved_file_bytes": file.stat().st_size,
            "construction_seconds": seconds, "normalization": "L2" if l2 else "Raw with L2 companion",
        })
        self.zero_vectors.extend({"representation_id": rid, **row} for row in index.loc[zero].to_dict("records"))
        self.timing(rid, seconds, scope="matrix")

    def finish(self) -> None:
        first, last = FAMILY_IDS[self.family]
        if sorted(row["representation_id"] for row in self.manifest) != [f"R{i:02d}" for i in range(first, last + 1)]:
            raise ValueError(f"The {self.family} build did not produce its full set of representations.")
        receipt = self.path / "build_receipt.json"
        file_hashes = {p.relative_to(self.artifacts.path).as_posix(): sha256_file(p) for p in sorted(self.path.iterdir())
                       if p.is_file() and p != receipt}
        write_json(receipt, {"status": "complete", "input_identity": self.artifacts.identity,
                             "row_index_sha256": self.artifacts.row_sha, "settings": self.settings, "artifacts": file_hashes,
                             "manifest": self.manifest, "summary": self.summary, "zero_vectors": self.zero_vectors,
                             "runtimes": self.runtimes})


def count_features(corpus: Corpus, variant: str, include_bigrams: bool):
    counts = []
    for words, source, record in zip(corpus.tokens[variant], corpus.tokens["p4"], corpus.records):
        document = Counter(words)
        if include_bigrams:
            kept = record["retained_p4_positions"]["p5"] if variant == "p5" else None
            document.update(adjacent_bigrams(source, record["p4_sentence_lengths"], kept))
        counts.append(document)
    vectorizer = DictVectorizer(dtype=np.float32)
    return vectorizer.fit_transform(counts).tocsr(), vectorizer.get_feature_names_out()


def feature_statistics(counts, vocabulary: np.ndarray, tfidf=None, idf=None) -> pd.DataFrame:
    occurrences = np.asarray(counts.sum(axis=0)).ravel().astype(int)
    df = counts.getnnz(axis=0)
    mean = np.full(len(df), np.nan)
    nonzero_mean = np.full(len(df), np.nan)
    if tfidf is not None:
        total_weight = np.asarray(tfidf.sum(axis=0, dtype=np.float64)).ravel()
        mean = total_weight / counts.shape[0]
        nonzero_mean = total_weight / df
    return pd.DataFrame({"feature_name": vocabulary, "matrix_column": np.arange(len(df)),
                         "ngram_size": [1 + name.count(" ") for name in vocabulary], "term_frequency": occurrences,
                         "document_frequency": df, "relative_document_frequency": df / counts.shape[0],
                         "idf_weight": idf if idf is not None else np.nan, "mean_tfidf_weight": mean,
                         "mean_nonzero_tfidf_weight": nonzero_mean})


def selected_feature_forms(corpus: Corpus) -> dict:
    forms = defaultdict(Counter)
    selected = set(INSPECT_TERMS)
    for variant in ("p9", "p10"):
        for normal, transformed in zip(corpus.tokens["p5"], corpus.tokens[variant]):
            for source, target in zip(normal, transformed):
                if source in selected:
                    forms[variant, source][target] += 1
    return forms


def run_sparse(build: FamilyBuild) -> None:
    corpus = build.artifacts.corpus
    specs = [("R03", "p4", False), ("R04", "p5", False), ("R05", "p7", False), ("R06", "p9", False),
             ("R07", "p10", False), ("R08", "p4", True), ("R09", "p5", True)]
    forms = selected_feature_forms(corpus)
    sensitivity, affected_ids, selected, expectation = [], [], [], []
    for rid, variant, bigrams in specs:
        start = perf_counter()
        counts, vocabulary = count_features(corpus, variant, bigrams)
        build.timing(f"{rid} count matrix and vocabulary", perf_counter() - start)
        dimensions = len(vocabulary)
        ngrams = "Unigrams and adjacent bigrams" if bigrams else "Unigrams"
        if not bigrams:
            declared = int(corpus.step1.loc[variant, "vocabulary_size"])
            expected = VOCABULARY_EXPECTATIONS[variant]
            expectation.append((variant.upper(), declared, expected, dimensions, int(counts.sum()),
                                int(corpus.step1.loc[variant, "total_tokens"]), dimensions == declared == expected))
            if dimensions != declared or dimensions != expected or int(counts.sum()) != int(corpus.step1.loc[variant, "total_tokens"]):
                print(f"Vocabulary audit mismatch for {variant.upper()}: generated {dimensions}, "
                      f"Step 1 {declared}, project expectation {expected}.", flush=True)
        if rid == "R03":
            stats = feature_statistics(counts, vocabulary)
            for raw_id, name, matrix in [("R01", "Binary Bag-of-Words", counts.astype(bool)),
                                         ("R02", "Raw Term Frequency", counts)]:
                start = perf_counter()
                companion = normalize(matrix.astype(np.float32), copy=False)
                before = row_norms(matrix.astype(np.float64))
                seconds = perf_counter() - start
                build.table(f"{raw_id}_features.csv", stats)
                build.matrix(raw_id, name, "P4", matrix, before, seconds, dimensions=dimensions,
                             weighting="Binary feature presence" if raw_id == "R01" else "Raw term counts",
                             ngrams="Unigrams", min_df=1, vocab=f"{raw_id}_features.csv", l2=False, normalized_copy=companion)

        start = perf_counter()
        transformer = TfidfTransformer(norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False)
        tfidf = transformer.fit_transform(counts)
        before = row_norms(counts.multiply(transformer.idf_).tocsr().astype(np.float64))
        seconds = perf_counter() - start
        stats = feature_statistics(counts, vocabulary, tfidf, transformer.idf_)
        build.table(f"{rid}_features.csv", stats)
        build.matrix(rid, f"TF-IDF · {variant.upper()} · {ngrams}", variant.upper(), tfidf, before, seconds,
                     dimensions=dimensions, weighting="Raw count × smoothed IDF", ngrams=ngrams, min_df=1,
                     vocab=f"{rid}_features.csv")

        by_feature = stats.set_index("feature_name")
        for term in INSPECT_TERMS:
            mapping = forms.get((variant, term), {term: None})
            for form, mapped_count in sorted(mapping.items()):
                match = by_feature.loc[form].to_dict() if form in by_feature.index else {}
                selected.append({"representation_id": rid, "variant": variant.upper(), "source_term": term,
                                 "feature_name": form, "present": bool(match), "mapped_occurrences_from_source": mapped_count,
                                 "term_frequency": match.get("term_frequency", 0), "document_frequency": match.get("document_frequency", 0),
                                 "relative_document_frequency": match.get("relative_document_frequency", 0),
                                 "idf_weight": match.get("idf_weight"), "mean_tfidf_weight": match.get("mean_tfidf_weight"),
                                 "mean_nonzero_tfidf_weight": match.get("mean_nonzero_tfidf_weight")})

        if rid in {"R04", "R07", "R08", "R09"}:
            frequency = counts.getnnz(axis=0)
            ng_sizes = stats["ngram_size"].to_numpy()
            for threshold in (1, 2, 3, 5):
                active = frequency >= threshold
                filtered = counts[:, active]
                zeros = filtered.getnnz(axis=1) == 0
                density = filtered.nnz / np.prod(filtered.shape) if filtered.shape[1] else 0
                sensitivity.append((rid, variant.upper(), ngrams, threshold, filtered.shape[1], int((active & (ng_sizes == 1)).sum()),
                                    int((active & (ng_sizes == 2)).sum()), dimensions - filtered.shape[1],
                                    1 - filtered.shape[1] / dimensions, filtered.nnz, density, 1 - density, int(zeros.sum())))
                affected_ids.extend({"representation_id": rid, "min_df": threshold, **row}
                                    for row in corpus.index.loc[zeros].to_dict("records"))
    build.table("unigram_vocabulary_audit.csv", pd.DataFrame(expectation, columns=["variant", "step1_vocabulary_size",
                "project_expected_vocabulary", "generated_vocabulary_size", "generated_token_count", "step1_token_count", "vocabulary_match"]))
    build.table("selected_term_weights.csv", pd.DataFrame(selected))
    build.table("min_df_sensitivity.csv", pd.DataFrame(sensitivity, columns=["representation_id", "variant", "ngrams", "min_df",
                "vocabulary_size", "unigrams", "bigrams", "vocabulary_reduction_terms", "vocabulary_reduction_fraction",
                "nonzero_entries", "density", "sparsity", "zero_vectors"]))
    build.table("min_df_zero_vectors.csv", pd.DataFrame(affected_ids, columns=["representation_id", "min_df", *INDEX_COLUMNS]))


def run_lsa(build: FamilyBuild) -> None:
    rows, low_energy = [], []
    for start_id, variant, source_id in ((10, "P5", "R04"), (13, "P10", "R07")):
        read_start = perf_counter()
        matrix = sparse.load_npz(build.artifacts.family_path("sparse") / f"{source_id}.npz").tocsr()
        build.timing(f"Read {source_id}", perf_counter() - read_start)
        if matrix.shape[0] != len(build.artifacts.corpus.index) or min(matrix.shape) <= 200:
            raise ValueError(f"{source_id} cannot support the aligned 200-dimensional SVD.")
        start = perf_counter()
        model = TruncatedSVD(n_components=200, algorithm="randomized", n_iter=7, random_state=SEED)
        projected = model.fit_transform(matrix)
        build.timing(f"{variant} randomized SVD fit and project 200 components", perf_counter() - start)
        np.save(build.path / f"{variant}_svd_components.npy", model.components_, allow_pickle=False)
        variance = pd.DataFrame({"component": np.arange(1, 201), "explained_variance": model.explained_variance_,
                                 "explained_variance_ratio": model.explained_variance_ratio_,
                                 "cumulative_explained_variance_ratio": np.cumsum(model.explained_variance_ratio_, dtype=np.float64),
                                 "singular_value": model.singular_values_})
        build.table(f"{variant}_explained_variance.csv", variance)
        squared_source = np.square(matrix.data.astype(np.float64)).sum()
        for offset, dimensions in enumerate((50, 100, 200)):
            rid = f"R{start_id + offset:02d}"
            start = perf_counter()
            projection = projected[:, :dimensions]
            before = row_norms(projection.astype(np.float64))
            stored = np.divide(projection, before[:, None], out=np.zeros_like(projection), where=before[:, None] > 0)
            seconds = perf_counter() - start
            error = np.sqrt(max(0, squared_source - np.dot(before, before)))
            rows.append((rid, source_id, variant, matrix.shape[0], matrix.shape[1], dimensions,
                         dimensions / matrix.shape[1], variance["cumulative_explained_variance_ratio"].iat[dimensions - 1],
                         error, error / np.sqrt(squared_source), float(before.mean()), float(np.median(before)),
                         int(np.count_nonzero(before == 0))))
            ids = build.artifacts.corpus.index.assign(unnormalized_l2_norm=before)
            low_energy.extend({"representation_id": rid, **row}
                              for row in ids.loc[(before > 0) & (before < 1e-6)].to_dict("records"))
            build.matrix(rid, f"LSA · {variant} · {dimensions}d", variant, stored, before, seconds, dimensions=dimensions,
                         weighting=f"First {dimensions} components from {source_id} randomized SVD (200d fit)",
                         ngrams="Unigram TF-IDF input", min_df=1, source="scikit-learn TruncatedSVD", seed=SEED,
                         model_metadata="LSA/svd_metadata.json")
    build.table("lsa_diagnostics.csv", pd.DataFrame(rows, columns=["representation_id", "input_representation", "variant", "quotes",
                "input_dimensions", "output_dimensions", "output_to_input_dimension_ratio", "cumulative_explained_variance_ratio",
                "reconstruction_frobenius_error", "relative_reconstruction_error", "mean_unnormalized_norm",
                "median_unnormalized_norm", "zero_vectors"]))
    build.table("low_projection_norm_rows.csv", pd.DataFrame(low_energy,
                columns=["representation_id", *INDEX_COLUMNS, "unnormalized_l2_norm"]))
    write_json(build.path / "svd_metadata.json", {"estimator": "scikit-learn TruncatedSVD", "algorithm": "randomized",
               "components_per_fit": 200, "iterations": 7, "random_state": SEED, "scikit_learn_version": version("scikit-learn"),
               "basis_artifacts": {"R04": "P5_svd_components.npy", "R07": "P10_svd_components.npy"},
               "projection": "Multiply by transpose of requested component prefix, then L2-normalize nonzero rows."})


def glove_diagnostics(build: FamilyBuild, per_quote: pd.DataFrame, corpus: Corpus) -> None:
    build.table("coverage_by_quote.csv", per_quote)
    low = per_quote.loc[per_quote["low_coverage"]].copy()
    build.table("low_coverage_quotes.csv", low.merge(corpus.quotes[["canonical_quote_id", "quote_text"]],
                                                      on="canonical_quote_id", validate="many_to_one"))
    bins = pd.cut(per_quote["word_tokens_p0"], [0, 10, 25, 50, 100, np.inf],
                  labels=["1–10", "11–25", "26–50", "51–100", "101+"], include_lowest=True)
    length = per_quote.assign(quote_length_bin=bins).groupby(["variant", "quote_length_bin"], observed=True).agg(
        quotes=("coverage", "size"), mean_quote_coverage=("coverage", "mean"), median_quote_coverage=("coverage", "median"),
        zero_coverage_quotes=("zero_coverage", "sum"), low_coverage_quotes=("low_coverage", "sum"),
        total_tokens=("variant_tokens", "sum"), covered_tokens=("covered_tokens", "sum")
    ).reset_index()
    length["token_coverage"] = length["covered_tokens"] / length["total_tokens"].replace(0, np.nan)
    build.table("coverage_by_quote_length.csv", length)
    attribution = corpus.authors[["canonical_quote_id", "author_key", "author"]].drop_duplicates(["canonical_quote_id", "author_key"])
    names = attribution.groupby("author_key")["author"].agg(lambda values: values.mode().iat[0])
    by_author = per_quote.merge(attribution, on="canonical_quote_id")
    author_data = by_author.groupby(["variant", "author_key"]).agg(
        quotes=("coverage", "size"), mean_quote_coverage=("coverage", "mean"), median_quote_coverage=("coverage", "median"),
        low_coverage_quotes=("low_coverage", "sum"), zero_coverage_quotes=("zero_coverage", "sum"),
        total_tokens=("variant_tokens", "sum"), covered_tokens=("covered_tokens", "sum")
    ).reset_index()
    author_data["author"] = author_data["author_key"].map(names)
    author_data["token_coverage"] = author_data["covered_tokens"] / author_data["total_tokens"].replace(0, np.nan)
    build.table("coverage_by_screened_author.csv", author_data)


def run_glove(build: FamilyBuild, file: Path, source: dict) -> None:
    corpus = build.artifacts.corpus
    counters = {variant: [Counter(doc) for doc in corpus.tokens[variant]] for variant in ("p4", "p5")}
    vocabulary = {word for docs in counters.values() for doc in docs for word in doc}
    start = perf_counter()
    vectors = load_glove_vocabulary(file, vocabulary)
    build.timing("Load GloVe once for the P4 and P5 vocabulary", perf_counter() - start)
    write_json(build.path / "glove_metadata.json", {**source, "dimensions": 50, "loaded_types": len(vectors),
               "requested_types": len(vocabulary), "weighted_pooling": "Variant-specific smoothed corpus IDF × count"})
    rows, oov_rows, names, details = [], [], [], []
    for offset, (variant, docs) in enumerate(counters.items()):
        display = variant.upper()
        start = perf_counter()
        mean, weighted, covered = pool_glove(docs, vectors)
        build.timing(f"{display} mean and weighted pooling", perf_counter() - start)
        for rid, title, raw, weighting in [(f"R{16 + offset}", "GloVe Mean", mean, "Mean of covered token occurrences"),
                                           (f"R{18 + offset}", "GloVe IDF-weighted Mean", weighted,
                                            "Mean weighted by smoothed corpus IDF per covered token occurrence")]:
            start = perf_counter()
            before = row_norms(raw.astype(np.float64))
            stored = normalize(raw, copy=True)
            build.matrix(rid, f"{title} · {display}", display, stored, before, perf_counter() - start, dimensions=50,
                         weighting=weighting, source=source["source"], revision=source["sha256"],
                         model_metadata="GloVe/glove_metadata.json")

        frequencies = Counter()
        for doc in docs:
            frequencies.update(doc)
        oov = {word: count for word, count in frequencies.items() if word not in vectors}
        totals = np.array([sum(doc.values()) for doc in docs], dtype=int)
        coverage = np.divide(covered, totals, out=np.zeros(len(docs)), where=totals > 0)
        low = coverage < .80
        oov_selected_names = set(SELECTED_NAMES).intersection(oov)
        missed_names = np.array([sum(doc[name] for name in oov_selected_names) for doc in docs])
        detail = corpus.index.assign(variant=display, word_tokens_p0=list(map(len, corpus.tokens["p0"])),
                                     variant_tokens=totals, covered_tokens=covered, oov_tokens=totals - covered,
                                     coverage=coverage, low_coverage=low, zero_coverage=covered == 0,
                                     selected_name_oov_tokens=missed_names)
        details.append(detail)
        rows.append((display, int(totals.sum()), int(covered.sum()), covered.sum() / totals.sum(), len(frequencies),
                     len(frequencies) - len(oov), (len(frequencies) - len(oov)) / len(frequencies), coverage.mean(),
                     np.median(coverage), int((covered == 0).sum()), int(low.sum()), int((totals == 0).sum()),
                     int(missed_names.sum()), int(missed_names[low].sum()), int(np.sum((totals - covered)[low]))))
        oov_doc_frequency = Counter(word for doc in docs for word in doc.keys() & oov.keys())
        oov_rows.extend((display, word, count, oov_doc_frequency[word], word in oov_selected_names)
                        for word, count in sorted(oov.items(), key=lambda item: (-item[1], item[0])))
        names.extend((display, name, frequencies[name], name in vectors, oov.get(name, 0),
                      sum(docs[i][name] for i in np.flatnonzero(low)) if name in oov else 0) for name in SELECTED_NAMES)
    build.table("coverage_summary.csv", pd.DataFrame(rows, columns=["variant", "total_tokens", "covered_tokens", "token_coverage",
                "vocabulary_size", "covered_types", "vocabulary_coverage", "mean_quote_coverage", "median_quote_coverage",
                "zero_coverage_quotes", "low_coverage_quotes", "empty_quotes", "selected_name_oov_tokens",
                "selected_name_oov_tokens_in_low_coverage_quotes", "all_oov_tokens_in_low_coverage_quotes"]))
    build.table("oov_terms.csv", pd.DataFrame(oov_rows, columns=["variant", "term", "term_frequency", "document_frequency", "selected_name"]))
    build.table("selected_fictional_name_coverage.csv", pd.DataFrame(names, columns=["variant", "term", "occurrences", "in_glove",
                "oov_occurrences", "oov_occurrences_in_low_coverage_quotes"]))
    glove_diagnostics(build, pd.concat(details, ignore_index=True), corpus)


def verify_minilm_snapshot(folder: Path) -> dict:
    required = (*MINILM_FILES, "modules.json", "1_Pooling/config.json")
    missing = [file for file in required if not (folder / file).is_file()]
    if missing:
        raise FileNotFoundError(f"MiniLM snapshot {folder} is missing {', '.join(missing)}.")
    hashes = {file: sha256_file(folder / file) for file in required}
    digest = sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    if digest != "ed4c767010083b544ac7dd946055236446d638023b36fe68a2e6f901cd9f9280":
        raise ValueError(f"MiniLM file hashes in {folder} differ from pinned revision {MINILM_REVISION}.")

    def configuration(file: str) -> dict:
        return json.loads((folder / file).read_text(encoding="utf-8"))

    modules = [module["type"].rsplit(".", 1)[-1] for module in configuration("modules.json")]
    pooling = configuration("1_Pooling/config.json")
    active_pooling = [key for key, active in pooling.items() if key.startswith("pooling_mode_") and active]
    sentence = configuration("sentence_bert_config.json")
    if modules != ["Transformer", "Pooling", "Normalize"] or active_pooling != ["pooling_mode_mean_tokens"] \
            or pooling["word_embedding_dimension"] != 384 or sentence["do_lower_case"]:
        raise ValueError("MiniLM pooling does not match Transformer, masked mean, and L2 normalization.")
    return {"source": DEFAULT_MODEL, "revision": MINILM_REVISION, "sha256_files": hashes,
            "snapshot_fingerprint": digest, "sentence_transformer_max_length": sentence["max_seq_length"],
            "sentence_transformer_wrapper_lowercases": sentence["do_lower_case"],
            "tokenizer_lowercases": configuration("tokenizer_config.json")["do_lower_case"],
            "tokenizer_config_max_length": configuration("tokenizer_config.json")["model_max_length"],
            "model_weights_dimensions": configuration("config.json")["hidden_size"], "modules": modules, "pooling": pooling}


def run_sbert(build: FamilyBuild, folder: Path, configuration: dict, verification_seconds: float) -> None:
    corpus = build.artifacts.corpus
    build.timing("Resolve and verify pinned snapshot files", verification_seconds)
    start = perf_counter()
    encoder = MiniLMEncoder(folder)
    build.timing("Load MiniLM tokenizer and model", perf_counter() - start)
    texts = corpus.quotes["quote_text"].tolist()
    start = perf_counter()
    lengths = encoder.lengths(texts)
    build.timing("Audit all untruncated tokenizer lengths", perf_counter() - start)
    limit = encoder.max_length
    specials = encoder.tokenizer.num_special_tokens_to_add(pair=False)
    capacity = limit - specials
    if capacity <= 0 or limit != configuration["sentence_transformer_max_length"] or encoder.model.config.hidden_size != 384:
        raise ValueError("MiniLM input budget or hidden dimension disagrees with the verified configuration.")
    content = lengths - specials
    if (content < 0).any():
        raise ValueError("Some MiniLM sequences have fewer tokens than their special-token count.")
    affected = lengths > limit
    print(f"Encoding {len(texts):,} MiniLM documents and re-encoding {int(affected.sum())} as chunks.", flush=True)
    start = perf_counter()
    truncated_raw = encoder.encode(texts, lengths, normalize_embeddings=False)
    before_trunc = row_norms(truncated_raw.astype(np.float64))
    truncated = normalize(truncated_raw, copy=True)
    t20 = perf_counter() - start

    start = perf_counter()
    chunked = truncated.copy()
    before_chunks = before_trunc.copy()
    chunks = np.ones(len(texts), dtype=int)
    for i in np.flatnonzero(affected):
        raw, chunks[i] = encoder.encode_chunks(texts[i], normalize_embedding=False)
        before_chunks[i] = np.linalg.norm(raw)
        chunked[i] = normalize(raw.reshape(1, -1))[0]
    if not np.array_equal(truncated[~affected], chunked[~affected]) \
            or not np.array_equal(chunks, np.maximum(1, np.ceil(content / capacity)).astype(int)):
        raise ValueError("MiniLM chunking failed to reuse short vectors or cover all long content.")
    t21 = perf_counter() - start
    lengths_table = corpus.index.assign(word_tokens_p0=list(map(len, corpus.tokens["p0"])), model_subword_tokens=lengths,
                                        content_subword_tokens=content, special_tokens=specials, sequence_limit=limit,
                                        content_tokens_per_chunk=capacity, requires_truncation=affected,
                                        chunk_count=chunks, largest_chunk_tokens=np.minimum(content, capacity) + specials)
    build.table("model_token_lengths.csv", lengths_table)
    similarity = np.clip(np.sum(truncated[affected].astype(np.float64) * chunked[affected], axis=1), -1, 1)
    build.table("truncation_vs_chunking.csv", lengths_table.loc[affected].assign(cosine_similarity=similarity))
    by_length = lengths_table[["word_tokens_p0", "model_subword_tokens", "content_subword_tokens"]].quantile([0, .5, .9, .95, .99, 1])
    build.table("model_token_length_quantiles.csv", by_length.rename_axis("quantile").reset_index())
    build.table("chunking_summary.csv", pd.DataFrame([{"quotes": len(texts), "sequence_limit": limit,
                "content_tokens_per_chunk": capacity, "affected_quotes": int(affected.sum()), "affected_fraction": affected.mean(),
                "unaffected_vectors_identical": int((~affected).sum()), "maximum_chunks": int(chunks.max()),
                "mean_cosine_affected": similarity.mean() if len(similarity) else np.nan,
                "median_cosine_affected": np.median(similarity) if len(similarity) else np.nan,
                "minimum_cosine_affected": similarity.min() if len(similarity) else np.nan}]))
    write_json(build.path / "minilm_metadata.json", {**configuration, "runtime_versions": build.settings["versions"],
               "special_tokens": specials, "content_tokens_per_chunk": capacity, "batch_size": 48,
               "chunk_pooling": "L2-normalized chunk vectors, averaged with content-token weights, then L2-normalized",
               "input_text": "quote_text from the prepared corpus, tokenizer normalization only"})
    for rid, name, stored, before, timing in [("R20", "Sentence-BERT · Truncated", truncated, before_trunc, t20),
                                                ("R21", "Sentence-BERT · Chunked", chunked, before_chunks, t21)]:
        build.matrix(rid, name, "Minimally cleaned text", stored, before, timing, dimensions=384,
                     weighting="Masked token mean" if rid == "R20" else "Content-token-weighted mean of normalized chunk vectors",
                     source=DEFAULT_MODEL, revision=MINILM_REVISION, model_metadata="SentenceBERT/minilm_metadata.json")


def build_family(artifacts: Artifacts, family: str, glove: Path, minilm_dir: Path | None, reuse: bool) -> None:
    settings = {"recipe_version": 1, "versions": {name: version(name) for name in ("numpy", "scipy", "scikit-learn")}}
    if family == "sparse":
        runner, params = run_sparse, ()
    elif family == "lsa":
        source = artifacts.state("sparse")
        if not artifacts.verify_receipt(source):
            raise ValueError("Build the aligned sparse family with `--family sparse` before LSA.")
        settings["source_matrices"] = {key: source["artifacts"][key] for key in ("Sparse/R04.npz", "Sparse/R07.npz")}
        runner, params = run_lsa, ()
    elif family == "glove":
        if not glove.is_file():
            raise FileNotFoundError(f"GloVe 50d file not found at {glove}. Use --glove with a local text or gzip file.")
        source = {"source": "Gensim-data glove-wiki-gigaword-50" if glove.name == GLOVE_DEFAULT.name else "Local GloVe 50d input",
                  "filename": glove.name, "sha256": sha256_file(glove), "file_bytes": glove.stat().st_size}
        settings["model"] = source
        runner, params = run_glove, (glove, source)
    else:
        for package in ("torch", "transformers", "huggingface-hub", "tokenizers"):
            settings["versions"][package] = version(package)
        start = perf_counter()
        folder = minilm_dir or resolve_minilm_snapshot(("modules.json", "1_Pooling/config.json"))
        model = verify_minilm_snapshot(folder)
        settings["model"] = model
        runner, params = run_sbert, (folder, model, perf_counter() - start)
    if reuse and artifacts.verify_receipt(artifacts.state(family), settings):
        print(f"Reused verified {FAMILY_DIRS[family]} artifacts.", flush=True)
        return
    print(f"Building {FAMILY_DIRS[family]} for {len(artifacts.corpus.index):,} aligned quotes.", flush=True)
    build = FamilyBuild(artifacts, family, settings)
    runner(build, *params)
    build.finish()


def write_methodology(artifacts: Artifacts) -> None:
    path = artifacts.path
    manifest_path = path / "representation_manifest.csv"
    if not manifest_path.is_file():
        return
    manifest = pd.read_csv(manifest_path)
    rid_range = ", ".join(manifest["representation_id"].tolist())
    (path / "methodology.md").write_text(
        "# English Quotes · Step 2 representations\n\n"
        f"This build contains {len(manifest)} representations across {len(artifacts.corpus.index):,} aligned rows "
        f"({rid_range}). The shared row index preserves the Step 1 order and canonical quote IDs. "
        "`input_fingerprints.json` records SHA-256 for the prepared corpora, token export, Step 1 index and summary, "
        "and the saved Step 2 index. Matrix and vocabulary paths are relative to this directory. The manifest "
        "includes matrix hashes, source revisions, and configuration references. The earlier outputs are under "
        "the parent representation directory. Quote text alone supplies features. The screened author corpus "
        "supplies attribution for coverage diagnostics.\n\n"
        "## Sparse representations\n\n"
        "Unigrams come directly from exported token arrays. For P4, a bigram uses P4 positions i and i+1 "
        "inside a single exported sentence. P5 also requires that both original positions survive the filter. "
        "Adjacency is defined after contraction expansion. Binary BoW stores 1 for feature presence. Raw TF "
        "stores counts. Both have separate L2 companions. TF-IDF multiplies raw count by ln((1+N)/(1+df))+1 "
        "and L2-normalizes each nonzero row. The main vocabulary includes every observed feature. The minimum-DF "
        "sensitivity counts use column filters with a fixed set of rows. Positive IDF and normalization preserve "
        "the nonzero pattern of each filtered count matrix, so sensitivity tables can be derived directly from "
        "those counts. Feature TF always refers to raw occurrences, including in the Binary BoW vocabulary audit. "
        "Non-TF-IDF entries leave the TF-IDF-specific fields blank.\n\n"
        "The all-documents mean divides weights by the full corpus size. The nonzero mean divides by DF. "
        "A stem or lemma can receive occurrences from multiple original forms. `selected_term_weights.csv` shows "
        "observed mappings for monitored words and the statistics of the entire resulting feature. Terms with "
        "high DF, including frequent negations, receive lower IDF than rarer character-name features. Relative "
        "IDF and term frequency characterize the weighting. The later similarity stage can examine semantic utility.\n\n"
        "## LSA\n\n"
        "Each unigram TF-IDF input uses one 200-dimensional randomized TruncatedSVD fit (seed 42, seven iterations). "
        "The 50-, 100-, and 200-dimensional results use nested prefixes of that fit. The saved row embeddings "
        "are L2-normalized. The fitted basis and per-component explained variance are saved by input variant. "
        "Frobenius reconstruction error comes from sqrt(||X||² − ||X Vᵀ||²) for the corresponding orthonormal "
        "component prefix V. This calculation uses the unnormalized projections and the sparse input norm. "
        "`low_projection_norm_rows.csv` flags nonzero projections below 1e-6 before normalization. "
        "Those rows keep their vectors, and their direction warrants caution in later comparisons. "
        "Explained variance describes the fitted lexical space.\n\n"
        "## GloVe\n\n"
        "The local 50-dimensional vector file is read once for the union of P4 and P5 vocabulary. The mean pools "
        "covered occurrences. Weighted pooling uses smoothed IDF from the respective variant, multiplies by term "
        "counts, and divides by the sum of covered-token weights. Both pooled vectors receive L2 normalization. "
        "Coverage tables report token and vocabulary rates. Quote-level coverage is zero for an empty token list. "
        "Low coverage means less than 80%. Length is measured with the same P0 token count for both variants. "
        "Author rows use the screened attribution subset and include quote counts. Selected character forms are "
        "spelling checks, so a covered form can still have multiple senses. The model metadata records the precise "
        "local file and SHA-256. [Gensim-data model catalog](https://github.com/piskvorky/gensim-data#models)\n\n"
        "## Sentence-BERT\n\n"
        "The pinned MiniLM snapshot specifies Transformer, attention-mask-aware mean pooling, and final L2 normalization. "
        "The Sentence Transformers configuration determines the sequence limit. Special tokens count against that limit. "
        "The model tokenizer applies its packaged normalization directly to the minimally cleaned `quote_text`. "
        "For R20, sequences fit within the limit using tokenizer truncation. For R21, the short vectors are copied "
        "from R20. Longer quotes use contiguous, non-overlapping content-token chunks. Each chunk adds the standard "
        "special tokens and is explicitly checked for token preservation and length. Chunk vectors are L2-normalized, "
        "averaged with content-token weights, and L2-normalized again. The only cosine comparison here quantifies the "
        "effect of chunking on the same long quotation. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)\n\n"
        "## Audit and reproducibility\n\n"
        "The audit records shape, row and feature alignment, nonzero entries, density, sparsity, zero IDs, finite "
        "values, pre-normalization and stored norms, and storage. Sparse storage includes CSR buffers. Dense storage "
        "is the array size. Family timings show common preparation separately from each matrix construction. "
        "Construction times exclude plotting, validation, and disk export. The LSA fit is shared across dimensions. "
        "The GloVe pools of each variant are computed together. R21 shares the initial encoding with R20. Reusing Step 2 "
        "artifacts checks the input, row index, configuration, model fingerprints, and saved file hashes. All rows "
        "remain available to the later similarity-stage loader.\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=ROOT / "DataPreparation")
    parser.add_argument("--preprocessing-dir", type=Path, default=ROOT / "Preprocessing")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "Representation" / "Step2")
    parser.add_argument("--family", choices=("all", *FAMILY_DIRS), default="all")
    parser.add_argument("--glove", type=Path, default=GLOVE_DEFAULT)
    parser.add_argument("--minilm-dir", type=Path, help="Local copy of the exact pinned MiniLM snapshot.")
    parser.add_argument("--reuse", action="store_true", help="Reuse complete families with matching inputs and verified file hashes.")
    args = parser.parse_args()
    artifacts = Artifacts(args.output_dir, load_corpus(args.prepared_dir, args.preprocessing_dir))
    selected = tuple(FAMILY_DIRS) if args.family == "all" else (args.family,)
    with threadpool_limits(limits=4):
        for family in selected:
            try:
                build_family(artifacts, family, args.glove, args.minilm_dir, args.reuse)
            finally:
                artifacts.publish()
                write_methodology(artifacts)
    from quote_representation_figures import save_step2_figures

    save_step2_figures(artifacts.path)
    print(f"Saved Step 2 representations to {artifacts.path}", flush=True)


if __name__ == "__main__":
    main()
