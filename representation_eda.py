"""Representation EDA for the AI vs Human Text Classification Dataset 2026.

Compare BoW, TF-IDF, LSA and Sentence-BERT sentence embeddings *before*
classification or clustering.

Outputs are saved to output/; no plt.show() is used.

Important: this script explores representations fitted on an EDA sample.
For predictive experiments, fit vocabulary/IDF/LSA on training data only.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Safe in non-interactive environments
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize


DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def build_document_representations(
    df: pd.DataFrame,
    output_dir: str = "output",
    sample_size: int | None = 800,
    lsa_components: int = 100,
    include_sentence_bert: bool = True,
    model_name: str = DEFAULT_MODEL,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Create four comparable document representations from raw text only.

    Label and domain are kept ONLY as metadata for subsequent EDA plots.
    BoW and TF-IDF use exactly the same vocabulary; no stopword removal.
    Sentence-BERT is a pretrained *sentence* encoder, not vanilla BERT [CLS].
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    required = {"text_content", "label", "domain"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(df.columns))}")

    # Use one shared set of documents for *all* representations.
    data = df.copy()
    data = data.loc[data["text_content"].notna()].copy()
    data["text_content"] = data["text_content"].astype(str).str.strip()
    data = data.loc[data["text_content"].ne("")].copy()
    data = data.dropna(subset=["label", "domain"])
    if len(data) < 10:
        raise ValueError("At least 10 non-empty, labeled documents are required.")
    if sample_size is not None:
        if sample_size < 10:
            raise ValueError("sample_size must be >= 10, or None for all documents")
        if len(data) > sample_size:
            data = data.sample(n=sample_size, random_state=random_state)
    data = data.reset_index(drop=True)
    texts = data["text_content"].tolist()

    # Consistent vocabulary across BoW and TF-IDF: unigrams + bigrams.
    vectorizer = CountVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_features=10_000,
        stop_words=None,  # stylistic/function words can help AI detection
        dtype=np.float32,
    )
    try:
        bow = vectorizer.fit_transform(texts)
    except ValueError as exc:
        raise ValueError("Cannot build vocabulary; inspect texts and min_df.") from exc

    tfidf = TfidfTransformer(norm="l2", use_idf=True).fit_transform(bow)
    representations: dict[str, object] = {
        "BoW": bow,
        "TF-IDF": tfidf,
    }

    k = min(lsa_components, tfidf.shape[0] - 1, tfidf.shape[1] - 1)
    if k < 2:
        raise ValueError("Not enough rows/features for LSA: need >= 3 features.")
    lsa_model = TruncatedSVD(n_components=k, random_state=random_state)
    lsa = lsa_model.fit_transform(tfidf)
    representations["LSA"] = normalize(lsa, norm="l2")

    if include_sentence_bert:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Install the optional encoder: pip install sentence-transformers"
            ) from exc
        print(f"Encoding {len(texts)} documents using {model_name} ...")
        model = SentenceTransformer(model_name)
        embeddings = model.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        representations["Sentence-BERT"] = embeddings

    # Physical properties: dimension, storage, fraction of nonzero cells.
    rows = []
    for name, matrix in representations.items():
        if sparse.issparse(matrix):
            nnz = matrix.nnz
            memory_bytes = (
                matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
            )
            representation_type = "sparse"
        else:
            nnz = int(np.count_nonzero(matrix))
            memory_bytes = matrix.nbytes
            representation_type = "dense"
        rows.append(
            {
                "representation": name,
                "n_documents": matrix.shape[0],
                "n_dimensions": matrix.shape[1],
                "type": representation_type,
                "nonzero_fraction": nnz / (matrix.shape[0] * matrix.shape[1]),
                "matrix_memory_mib": memory_bytes / 1024**2,
                "lsa_explained_variance_ratio": (
                    float(lsa_model.explained_variance_ratio_.sum())
                    if name == "LSA" else np.nan
                ),
            }
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(out / "04_representation_properties.csv", index=False)
    print("\n=== REPRESENTATION PROPERTIES ===")
    print(summary.round(4).to_string(index=False))
    print(f"\nEDA documents: {len(data)} of {len(df)}")
    print("NOTE: fit text vectorizers and LSA on TRAIN data only in later experiments.")
    return data, representations


def plot_representation_spaces(
    data: pd.DataFrame,
    representations: dict[str, object],
    output_dir: str = "output",
    random_state: int = 42,
) -> None:
    """Save independent 2D projections of each representation, by label/domain.

    SVD for sparse vectors, PCA for dense vectors. Axes from separate
    representations have different meanings: do not compare coordinates.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not representations:
        raise ValueError("No representations to plot")
    n = len(data)
    if any(matrix.shape[0] != n for matrix in representations.values()):
        raise ValueError("Representation rows do not align with data rows")

    projections = {}
    for name, matrix in representations.items():
        if sparse.issparse(matrix):
            reducer = TruncatedSVD(n_components=2, random_state=random_state)
        else:
            reducer = PCA(n_components=2, random_state=random_state)
        projections[name] = reducer.fit_transform(matrix)

    for group_col in ["label", "domain"]:
        groups = data[group_col].astype(str).to_numpy()
        categories = sorted(np.unique(groups))
        colors = plt.get_cmap("tab10")
        ncols = 2
        nrows = int(np.ceil(len(representations) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(13, 5.2 * nrows), squeeze=False)

        for ax, (name, xy) in zip(axes.ravel(), projections.items()):
            for i, category in enumerate(categories):
                mask = groups == category
                ax.scatter(
                    xy[mask, 0], xy[mask, 1],
                    s=14, alpha=0.65, label=category, color=colors(i % 10),
                    rasterized=True,
                )
            ax.set_title(name)
            ax.set_xlabel("2D projection - component 1")
            ax.set_ylabel("2D projection - component 2")
            ax.legend(title=group_col, fontsize=8, markerscale=1.4)

        for ax in axes.ravel()[len(representations):]:
            ax.axis("off")
        fig.suptitle(
            f"Document representations - colored by {group_col} (EDA)",
            fontsize=14,
        )
        fig.tight_layout()
        filename = out / f"05_representation_2d_by_{group_col}.png"
        fig.savefig(filename, dpi=180, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {filename}")

    # Heatmaps: the SAME documents in the SAME order for every representation.
    # Sort a random subset by domain, then label, to reveal block structure.
    rng = np.random.default_rng(random_state)
    chosen = rng.choice(n, size=min(n, 60), replace=False)
    chosen = np.array(sorted(
        chosen,
        key=lambda i: (str(data.iloc[i]["domain"]), str(data.iloc[i]["label"]))
    ))
    subset_domains = data.iloc[chosen]["domain"].astype(str).to_numpy()
    breakpoints = np.flatnonzero(subset_domains[:-1] != subset_domains[1:]) + 0.5

    ncols = 2
    nrows = int(np.ceil(len(representations) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 5.2 * nrows), squeeze=False, constrained_layout=True)
    for ax, (name, matrix) in zip(axes.ravel(), representations.items()):
        similarities = cosine_similarity(matrix[chosen], matrix[chosen])
        im = ax.imshow(similarities, cmap="viridis", vmin=-0.1, vmax=1, interpolation="nearest")
        ax.set_title(name)
        ax.set_xlabel("Documents")
        ax.set_ylabel("Documents")
        ax.set_xticks([])
        ax.set_yticks([])
        for boundary in breakpoints:
            ax.axhline(boundary, color="white", alpha=0.85, linewidth=1)
            ax.axvline(boundary, color="white", alpha=0.85, linewidth=1)
    for ax in axes.ravel()[len(representations):]:
        ax.axis("off")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, pad=0.025, fraction=0.03, label="Cosine similarity")
    fig.suptitle("Pairwise cosine similarity - same 60 documents (sorted by domain, then label)", fontsize=14)
    filename = out / "05_pairwise_similarity_heatmaps.png"
    fig.savefig(filename, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {filename}")


def analyze_representation_similarities(
    data: pd.DataFrame,
    representations: dict[str, object],
    output_dir: str = "output",
    n_pairs: int = 20_000,
    random_state: int = 42,
    neighbors_per_query: int = 3,
) -> pd.DataFrame:
    """Compare cosine similarities using the SAME sampled document pairs.

    Group labels are used ONLY to interpret distances, never to learn vectors.
    Also export nearest neighbors to facilitate qualitative error/bias analysis.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = len(data)
    if n < 3:
        raise ValueError("At least 3 documents required")
    if n_pairs < 100:
        raise ValueError("n_pairs must be at least 100")

    rng = np.random.default_rng(random_state)
    # Fixed document pairs reused for every representation.
    idx_left = rng.integers(0, n, size=n_pairs)
    idx_right = rng.integers(0, n, size=n_pairs)
    not_self = idx_left != idx_right
    idx_left, idx_right = idx_left[not_self], idx_right[not_self]

    label = data["label"].astype(str).to_numpy()
    domain = data["domain"].astype(str).to_numpy()
    label_same = label[idx_left] == label[idx_right]
    domain_same = domain[idx_left] == domain[idx_right]

    metrics = []
    all_neighbors = []
    target_labels = sorted(data["label"].astype(str).unique())[:2]
    query_indices = [
        int(np.flatnonzero(label == target)[0]) for target in target_labels
    ]

    for name, matrix in representations.items():
        if matrix.shape[0] != n:
            raise ValueError(f"{name}: inconsistent number of rows")
        # L2 normalization makes dot products equal cosine similarity.
        matrix_norm = normalize(matrix, norm="l2")
        if sparse.issparse(matrix_norm):
            similarities = np.asarray(
                matrix_norm[idx_left].multiply(matrix_norm[idx_right]).sum(axis=1)
            ).ravel()
        else:
            similarities = np.einsum(
                "ij,ij->i", matrix_norm[idx_left], matrix_norm[idx_right]
            )

        label_in = float(similarities[label_same].mean()) if label_same.any() else np.nan
        label_out = float(similarities[~label_same].mean()) if (~label_same).any() else np.nan
        domain_in = float(similarities[domain_same].mean()) if domain_same.any() else np.nan
        domain_out = float(similarities[~domain_same].mean()) if (~domain_same).any() else np.nan

        metrics.append({
            "representation": name,
            "label_same_mean": label_in,
            "label_different_mean": label_out,
            "label_gap": label_in - label_out,
            "domain_same_mean": domain_in,
            "domain_different_mean": domain_out,
            "domain_gap": domain_in - domain_out,
            "n_pairs_compared": len(similarities),
        })

        # Qualitative neighbor examples (no use of labels in selection/ranking).
        for query_index in query_indices:
            scores = cosine_similarity(matrix_norm[query_index:query_index + 1], matrix_norm).ravel()
            scores[query_index] = -np.inf  # exclude the query itself
            neighbor_indices = np.argsort(scores)[::-1][:neighbors_per_query]
            for rank, neighbor_index in enumerate(neighbor_indices, start=1):
                all_neighbors.append({
                    "representation": name,
                    "query_row": query_index,
                    "query_label": label[query_index],
                    "query_domain": domain[query_index],
                    "query_text": data.iloc[query_index]["text_content"],
                    "rank": rank,
                    "neighbor_row": int(neighbor_index),
                    "neighbor_label": label[neighbor_index],
                    "neighbor_domain": domain[neighbor_index],
                    "cosine_similarity": float(scores[neighbor_index]),
                    "neighbor_text": data.iloc[neighbor_index]["text_content"],
                })

    results = pd.DataFrame(metrics)
    results.to_csv(out / "06_representation_similarity.csv", index=False)
    pd.DataFrame(all_neighbors).to_csv(out / "07_nearest_neighbors.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.9))
    positions = np.arange(len(results))
    width = 0.36
    for ax, dimension in zip(axes, ("label", "domain")):
        ax.bar(
            positions - width / 2, results[f"{dimension}_same_mean"],
            width=width, label=f"Same {dimension}",
        )
        ax.bar(
            positions + width / 2, results[f"{dimension}_different_mean"],
            width=width, label=f"Different {dimension}",
        )
        ax.set_xticks(positions, results["representation"])
        ax.tick_params(axis="x", rotation=15)
        ax.set_title(f"Cosine similarity: {dimension}")
        ax.set_ylabel("Mean cosine similarity")
        ax.legend()
        ax.axhline(0, linewidth=0.7, color="gray")
    fig.suptitle("Fixed random document pairs; compare same-vs-different gaps")
    fig.tight_layout()
    filename = out / "06_representation_similarity.png"
    fig.savefig(filename, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {filename}")
    print("\n=== SIMILARITY COMPARISON ===")
    print(results.round(4).to_string(index=False))
    return results


def main() -> None:
    # Use the data-loading function from your existing eda_text_mining.py file.
    from eda_text_mining import loading_data

    df = loading_data(download_dataset=False)
    data, representations = build_document_representations(
        df,
        sample_size=800,      # set None to analyze all 2,000 texts
        include_sentence_bert=True,
    )
    plot_representation_spaces(data, representations)
    analyze_representation_similarities(data, representations)


if __name__ == "__main__":
    main()
