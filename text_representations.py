"""Build text-only representations for exploratory clustering and classification development."""

from collections import Counter
import gzip
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import normalize, StandardScaler

from ai_human import SENTENCE_BOUNDARY, WORD_PATTERN, save_figure
from classification_audit import lexical_features
from representation_eda import DEFAULT_MODEL


MINILM_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
GLOVE_DEFAULT = Path.home() / "gensim-data" / "glove-wiki-gigaword-50" / "glove-wiki-gigaword-50.gz"
MINILM_FILES = ("tokenizer.json", "tokenizer_config.json", "config.json", "model.safetensors",
                "sentence_bert_config.json", "special_tokens_map.json", "vocab.txt")


def resolve_minilm_snapshot(extra_files: tuple[str, ...] = ()) -> Path:
    """Resolve the pinned MiniLM snapshot, downloading only required files when missing."""
    from huggingface_hub import hf_hub_download, snapshot_download

    config = hf_hub_download(DEFAULT_MODEL, "sentence_bert_config.json", revision=MINILM_REVISION)
    folder = Path(config).parent
    files = (*MINILM_FILES, *extra_files)
    if not all((folder / file).is_file() for file in files):
        folder = Path(snapshot_download(DEFAULT_MODEL, revision=MINILM_REVISION, allow_patterns=list(files)))
    return folder


class MiniLMEncoder:
    """Use mask-aware mean pooling and the saved Sentence Transformers sequence limit."""

    def __init__(self, model_dir: Path | None = None):
        import json
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.source = f"`{DEFAULT_MODEL}` revision `{MINILM_REVISION}`" if model_dir is None else f"local model `{model_dir.name}`"
        if model_dir is None:
            model_dir = resolve_minilm_snapshot()
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(model_dir), local_files_only=True).eval()
        self.max_length = json.loads((model_dir / "sentence_bert_config.json").read_text())["max_seq_length"]
        self.torch = torch
        torch.set_num_threads(min(torch.get_num_threads(), 4))

    def lengths(self, texts: list[str]) -> np.ndarray:
        sequences = self.tokenizer(texts, truncation=False, padding=False, add_special_tokens=True, verbose=False)
        return np.fromiter(map(len, sequences["input_ids"]), dtype=int, count=len(texts))

    def pool(self, inputs, normalize_embeddings: bool = True) -> np.ndarray:
        tokens = self.model(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1)
        pooled = (tokens * mask).sum(1) / mask.sum(1).clamp(min=1)
        if normalize_embeddings:
            pooled = self.torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled.numpy()

    def encode(self, texts: list[str], lengths: np.ndarray, *, normalize_embeddings: bool = True) -> np.ndarray:
        embeddings = np.empty((len(texts), self.model.config.hidden_size), dtype=np.float32)
        order = np.argsort(lengths, kind="stable")
        with self.torch.inference_mode():
            for start in range(0, len(order), 48):
                batch = order[start:start + 48]
                inputs = self.tokenizer([texts[index] for index in batch], return_tensors="pt", padding=True,
                                        truncation=True, max_length=self.max_length)
                embeddings[batch] = self.pool(inputs, normalize_embeddings)
        return embeddings

    def encode_chunks(self, text: str, *, normalize_embedding: bool = True) -> tuple[np.ndarray, int]:
        tokens = self.tokenizer(text, truncation=False, add_special_tokens=False, verbose=False)["input_ids"]
        window = self.max_length - self.tokenizer.num_special_tokens_to_add(pair=False)
        chunks = [tokens[start:start + window] for start in range(0, len(tokens), window)]
        encoded = [self.tokenizer.prepare_for_model(chunk, truncation=False, return_attention_mask=True,
                                                    verbose=False) for chunk in chunks]
        for chunk, encoding in zip(chunks, encoded):
            expected = self.tokenizer.build_inputs_with_special_tokens(chunk)
            if len(expected) > self.max_length or encoding["input_ids"] != expected:
                raise ValueError("MiniLM chunk encoding changed or exceeded its configured token budget.")
        batch = self.tokenizer.pad(encoded, padding=True, return_tensors="pt", verbose=False)
        with self.torch.inference_mode():
            pooled = np.average(self.pool(batch), axis=0, weights=[len(chunk) for chunk in chunks])
        if normalize_embedding:
            pooled = normalize(pooled.reshape(1, -1))[0]
        return pooled, len(chunks)


def embedding_length_audit(data: pd.DataFrame, word_lengths: list[int], lengths: np.ndarray, limit: int, eda: Path) -> None:
    rows = pd.DataFrame({"quote_id": data["quote_id"], "word_tokens": word_lengths,
                         "model_subword_tokens_with_special_tokens": lengths})
    rows["sequence_limit"] = limit
    rows["would_truncate"] = lengths > limit
    rows["tokens_over_limit"] = np.maximum(lengths - limit, 0)
    rows.to_csv(eda / "quote_token_lengths.csv", index=False)
    values = rows[["word_tokens", "model_subword_tokens_with_special_tokens"]]
    percentiles = values.quantile([0, .5, .9, .95, .99, 1])
    percentiles.index = ["minimum", "median", "percentile_90", "percentile_95", "percentile_99", "maximum"]
    percentiles.to_csv(eda / "quote_token_length_percentiles.csv", index_label="statistic", float_format="%.2f")


def load_glove_vocabulary(file: Path, vocabulary: set[str]) -> dict[str, np.ndarray]:
    # Read only vectors matching the corpus vocabulary. Both raw text and Gensim's gzip format work.
    if not file.is_file():
        raise FileNotFoundError(f"Pass --glove with the GloVe 50d text or gzip file. Expected {file}.")
    vectors = {}
    opener = gzip.open if file.suffix.lower() == ".gz" else open
    with opener(file, "rt", encoding="utf-8") as stream:
        for line in stream:
            word, _, coordinates = line.partition(" ")
            if word in vocabulary:
                vector = np.fromstring(coordinates, sep=" ", dtype=np.float32)
                if len(vector) == 50:
                    vectors[word] = vector
    if not vectors:
        raise ValueError(f"No 50-dimensional GloVe vectors matched words in {file}.")
    return vectors


def pool_glove(documents: list[Counter], vectors: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unnormalized mean and IDF-weighted mean vectors and covered token counts."""
    frequencies = Counter(word for words in documents for word in words)
    simple = np.zeros((len(documents), 50), dtype=np.float32)
    weighted = np.zeros_like(simple)
    covered_tokens = np.zeros(len(documents), dtype=np.int64)
    for row, counts in enumerate(documents):
        used = {word: count for word, count in counts.items() if word in vectors}
        if used:
            matrix = np.vstack([vectors[word] for word in used])
            weights = np.asarray(list(used.values()))
            idf = np.asarray([1 + np.log((1 + len(documents)) / (1 + frequencies[word])) for word in used])
            simple[row] = np.average(matrix, axis=0, weights=weights)
            weighted[row] = np.average(matrix, axis=0, weights=weights * idf)
            covered_tokens[row] = weights.sum()
    return simple, weighted, covered_tokens


def glove_vectors(documents: list[list[str]], file: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    counts = [Counter(words) for words in documents]
    vectors = load_glove_vocabulary(file, {word for doc in counts for word in doc})
    simple, weighted, covered = pool_glove(counts, vectors)
    totals = np.array([sum(doc.values()) for doc in counts])
    coverage = np.divide(covered, totals, out=np.zeros(len(counts)), where=totals > 0)
    return normalize(simple), normalize(weighted), coverage


def save_matrices(matrices: dict, rows: pd.DataFrame, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rows.to_csv(folder / "row_index.csv", index=False)
    summary = []
    for name, matrix in matrices.items():
        # Matrix rows follow row_index.csv, and dense and sparse formats are marked by extension.
        if sparse.issparse(matrix):
            matrix = matrix.tocsr()
            matrix.eliminate_zeros()
            file = folder / f"{name}.npz"
            sparse.save_npz(file, matrix)
            n_nonzero = matrix.nnz
            zero_rows = np.count_nonzero(matrix.getnnz(axis=1) == 0)
        else:
            file = folder / f"{name}.npy"
            np.save(file, matrix, allow_pickle=False)
            n_nonzero = np.count_nonzero(matrix)
            zero_rows = np.count_nonzero(~matrix.any(axis=1))
        summary.append((name, file.name, *matrix.shape, n_nonzero / np.prod(matrix.shape), zero_rows))
    pd.DataFrame(summary, columns=["representation", "file", "documents", "dimensions", "density", "zero_vectors"]).to_csv(
        folder / "representation_summary.csv", index=False, float_format="%.7f"
    )


def project_umap(matrices: dict, categories: pd.Series, output: Path, name: str) -> None:
    from umap import UMAP

    fig, axes = plt.subplots(1, len(matrices), figsize=(14, 4.8), layout="constrained")
    colors = ["#2D5191", "#B35328", "#137D79", "#8062A0", "#7B641B", "#BF6380", "#8391A2"]
    groups = categories.value_counts().index.tolist()
    muted = "No selected tag"
    visible = [group for group in groups if group != muted]
    palette = dict(zip(visible, colors))
    for ax, (title, matrix) in zip(axes, matrices.items()):
        points = UMAP(n_neighbors=15, min_dist=.12, metric="cosine", random_state=42, n_jobs=1,
                      compatibility_layout=True).fit_transform(matrix)
        for group in ([muted] if muted in groups else []) + visible:
            selected = categories.eq(group).to_numpy()
            color = "#A6B4C5" if group == muted else palette[group]
            ax.scatter(*points[selected].T, s=6 if group == muted else 11, alpha=.27 if group == muted else .68,
                       c=color, linewidths=0, label=group, rasterized=True)
        ax.set(title=title, xticks=[], yticks=[])
    handles, labels = axes[-1].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), loc="outside lower center", frameon=False, markerscale=1.6)
    save_figure(fig, output, name)


def quote_representations(clean: pd.DataFrame, pipelines: dict, encoder: MiniLMEncoder, glove: Path,
                          eda: Path, output: Path) -> None:
    matrices = {}
    output.mkdir(parents=True, exist_ok=True)
    text = clean["quote_text"].tolist()
    print(f"Encoding and comparing {len(text):,} quotes.", flush=True)
    lengths = encoder.lengths(text)
    embedding_length_audit(clean, [len(doc) for doc in pipelines["P0 Minimal"]], lengths, encoder.max_length, eda)
    for i, token_lists in enumerate(pipelines.values()):
        vectorizer = DictVectorizer(dtype=np.float32)
        bow = vectorizer.fit_transform([Counter(doc) for doc in token_lists])
        pd.Series(vectorizer.get_feature_names_out(), name="term").to_csv(
            output / f"vocabulary_p{i}.csv", index_label="matrix_column"
        )
        matrices[f"tfidf_p{i}"] = TfidfTransformer().fit_transform(bow)
        if i == 1:
            matrices["binary_bow"] = bow.astype(bool)
            matrices["term_frequency"] = bow
    simple, weighted, coverage = glove_vectors(pipelines["P1 Lowercase"], glove)
    matrices["glove_mean"] = simple
    matrices["glove_idf_mean"] = weighted
    matrices["sentence_bert"] = encoder.encode(text, lengths)
    long_quotes = []
    for index in np.flatnonzero(lengths > encoder.max_length):
        chunked, n_chunks = encoder.encode_chunks(text[index])
        cosine = np.clip(np.dot(chunked, matrices["sentence_bert"][index]), -1, 1)
        long_quotes.append((clean["quote_id"].iloc[index], lengths[index], n_chunks, cosine))
    pd.DataFrame(long_quotes, columns=["quote_id", "subword_tokens", "chunks", "truncated_vs_chunked_cosine"]).to_csv(
        output / "long_quote_chunking_audit.csv", index=False, float_format="%.6f"
    )
    rows = clean[["quote_id", "canonical_quote_id"]].assign(glove_token_coverage=coverage)
    save_matrices(matrices, rows, output)
    themes = {"inspiration", "life", "love", "humor", "books"}
    categories = clean["tags_normalized"].map(lambda tags: sorted(themes.intersection(tags)))
    color_group = categories.map(lambda values: values[0].capitalize() if len(values) == 1 else
                                 ("Multiple selected tags" if values else "No selected tag"))
    project_umap({"TF-IDF (P1)": matrices["tfidf_p1"], "GloVe (mean)": simple, "Sentence-BERT": matrices["sentence_bert"]},
                 color_group, output, "quote_representation_umap")
    (output / "representation_notes.md").write_text(
        "# English Quotes representations\n\n"
        f"All matrices contain the same {len(text):,} quotes and use quote text alone. Binarized counts, raw term "
        "frequency, and four L2-normalized TF-IDF matrices compare lexical preprocessing. GloVe 50d uses lowercased "
        "in-vocabulary word means or smooth IDF-weighted means. The row index reports coverage and summaries count "
        f"zero vectors. MiniLM uses {encoder.source} and mask-aware mean pooling. "
        f"At the configured limit of {encoder.max_length} tokens including special tokens, "
        f"{int((lengths > encoder.max_length).sum())} quotes are truncated in this exploratory representation. The EDA "
        "token audit lists their IDs for review. The prepared text retains full quotes. The chunking audit "
        "compares truncated vectors to token-weighted means over non-overlapping chunks for the affected quotes.\n\n"
        "The UMAP panels use the same quotes and independent cosine projections. Color encodes selected tags after "
        "projection. Quotes with more than one selected tag have a separate color. These projections are "
        "exploratory descriptions of different feature spaces.\n",
        encoding="utf-8",
    )


def document_sentences(text: str) -> list[list[str]]:
    return [words for sentence in SENTENCE_BOUNDARY.split(text) if (words := WORD_PATTERN.findall(sentence))]


def pos_counts(documents: list[list[list[str]]]):
    from nltk import pos_tag_sents

    sentences = iter(pos_tag_sents([sentence for document in documents for sentence in document]))
    counters = []
    for document in documents:
        grams = Counter()
        for _ in document:
            tags = [tag for _, tag in next(sentences)]
            for n in (1, 2, 3):
                grams.update(" ".join(tags[start:start + n]) for start in range(len(tags) - n + 1))
        counters.append(grams)
    vectorizer = DictVectorizer(dtype=np.float32)
    return vectorizer.fit_transform(counters), vectorizer.get_feature_names_out()


def classification_representations(clean: pd.DataFrame, split: pd.DataFrame, encoder: MiniLMEncoder, output: Path) -> None:
    development = clean.loc[clean["text_group"].isin(split.loc[split["partition"].eq("Development"), "text_group"])].copy()
    texts = development["text_content"].tolist()
    print(f"Encoding and comparing {len(texts):,} development texts.", flush=True)
    sentences = [document_sentences(text) for text in texts]
    vectorizer = CountVectorizer(analyzer=lambda text: lexical_features(document_sentences(text), False),
                                 min_df=2, dtype=np.float32)
    words = vectorizer.fit_transform(texts)
    word_tfidf = TfidfTransformer(sublinear_tf=True).fit_transform(words)
    char_vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), lowercase=False, min_df=2,
                                     sublinear_tf=True, dtype=np.float32)
    char = char_vectorizer.fit_transform(texts)
    pos_matrix, pos_vocabulary = pos_counts(sentences)
    pos = TfidfTransformer().fit_transform(pos_matrix)
    features = development.select_dtypes(include="number").columns.difference(["dataset_row", "text_group", "original_rows"])
    style = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()).fit_transform(
        development[features]).astype(np.float32)
    context = encoder.encode(texts, encoder.lengths(texts))
    hybrid = normalize(sparse.hstack([word_tfidf, char, pos, sparse.csr_matrix(normalize(style)), sparse.csr_matrix(context)],
                                     format="csr"))
    matrices = {"binary_bow": words.astype(bool), "word_tfidf": word_tfidf, "char_tfidf": char, "pos_tfidf": pos,
                "stylometric": style, "sentence_bert": context, "hybrid": hybrid}
    ids = development[["text_group", "family_id"]].merge(split[["text_group", "development_fold"]], on="text_group", sort=False)
    save_matrices(matrices, ids, output)
    vocabularies = {"word": vectorizer.get_feature_names_out(), "character": char_vectorizer.get_feature_names_out(),
                    "pos": pos_vocabulary}
    for name, vocabulary in vocabularies.items():
        pd.Series(vocabulary, name="feature").to_csv(output / f"{name}_vocabulary.csv", index_label="matrix_column")
    pd.Series(features, name="feature").to_csv(output / "stylometric_columns.csv", index_label="matrix_column")
    project_umap({"Word TF-IDF": word_tfidf, "Character TF-IDF": char, "Sentence-BERT": context},
                 development["origin"], output, "development_representation_umap")
    (output / "representation_notes.md").write_text(
        "# AI vs Human development representations\n\n"
        "Exploratory matrices use only the frozen development corpus. Binary word counts and word TF-IDF include "
        "adjacent unigrams and bigrams with function words. Character TF-IDF uses case-sensitive 3–5 grams and retains "
        "punctuation. POS TF-IDF uses Penn Treebank 1–3 grams confined to approximate sentences. Stylometry uses "
        "development medians and standardization. The hybrid matrix combines L2-normalized word, character, POS, "
        "stylometric, and MiniLM blocks then normalizes the concatenation. No labels or audit fields enter the matrices.\n\n"
        "These matrices support exploratory comparison and projection. Refit all learned feature transforms inside "
        "each training fold for predictive evaluation. The held-out test is excluded from this stage.\n",
        encoding="utf-8",
    )
