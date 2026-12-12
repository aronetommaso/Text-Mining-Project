"""Prepare English Quotes, export text representations and evaluate their neighborhoods."""

import argparse
from collections import Counter
from importlib.metadata import version
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from author import load_data, save_figure
from quote_preclustering_metrics import BASELINE, UMAP_OPTIONS, fit_umap
from quote_preprocessing import run_preprocessing
from quote_refinement import prepare_quotes
from quote_representation_figures import save_step2_figures
from quote_representations import (Artifacts, FAMILY_DIRS, GLOVE_DEFAULT, build_family, load_corpus,
                                  sha256_file, verify_minilm_snapshot, write_json, write_methodology)
from quote_similarity import BASELINE_DRAWS, ROOT, SEED, align_main_metadata, cosine_block, load_inputs, rank_matrix, read_matrix
from quote_similarity_metadata import K_VALUES, baseline_comparison, baseline_draws, macro_metrics, neighborhood_metrics


OUTPUT = ROOT / "RepresentationWorkflow"
DOC2VEC = "D01"
DOC_SETTINGS = dict(dimensions=100, epochs=40, negatives=5, batch_size=1024, learning_rate=.01, seed=42)
MAPS = {
    "R03": "Unfiltered TF-IDF", "R04": "Filtered TF-IDF", "R09": "Filtered TF-IDF + bigrams",
    "R11": "LSA (100 dimensions)", "R17": "Mean GloVe", DOC2VEC: "Doc2Vec (PV-DBOW)", "R21": "Sentence-BERT",
}
RETRIEVAL_LABELS = {
    "R02": "Raw term\nfrequency",
    "R03": "Unfiltered\nTF-IDF",
    "R04": "Filtered\nTF-IDF",
    "R09": "Filtered TF-IDF\nwith bigrams",
    "R11": "LSA (100\ndimensions)",
    "R17": "Mean GloVe\n(filtered)",
    "R20": "Sentence-BERT\n(truncated)",
    "R21": "Sentence-BERT\n(chunked)",
}
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#886701", "#26435C", "#56A4BC", "#8A6145")
THEMES = ("love", "books", "death")


def train_doc2vec(documents, *, dimensions=100, epochs=40, negatives=5, batch_size=1024, learning_rate=.01, seed=42):
    """Fit a CPU paragraph-vector bag-of-words objective with negative sampling."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    vocabulary = Counter(token for doc in documents for token in doc)
    if len(vocabulary) < 2:
        raise ValueError("Doc2Vec needs at least two distinct tokens for negative sampling.")
    words = sorted(vocabulary)
    word_index = {word: i for i, word in enumerate(words)}
    lengths = np.array([len(doc) for doc in documents])
    doc_ids = torch.from_numpy(np.repeat(np.arange(len(documents)), lengths))
    word_ids = torch.tensor([word_index[token] for doc in documents for token in doc], dtype=torch.long)
    distribution = torch.tensor([vocabulary[word] ** .75 for word in words], dtype=torch.float32)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    losses = []
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            docs = nn.Embedding(len(documents), dimensions, sparse=True, device="cpu")
            targets = nn.Embedding(len(words), dimensions, sparse=True, device="cpu")
            nn.init.uniform_(docs.weight, -.5 / dimensions, .5 / dimensions)
            nn.init.zeros_(targets.weight)
            optimizer = torch.optim.SparseAdam([*docs.parameters(), *targets.parameters()], lr=learning_rate)
            for epoch in range(1, epochs + 1):
                total = 0.
                for batch in torch.randperm(len(word_ids), generator=generator).split(batch_size):
                    positive = word_ids[batch]
                    negative = torch.multinomial(distribution, len(batch) * negatives,
                                                replacement=True, generator=generator).reshape(len(batch), negatives)
                    # Reject the observed word from its own negative set.
                    collision = negative.eq(positive[:, None])
                    while collision.any():
                        negative[collision] = torch.multinomial(distribution, int(collision.sum()),
                                                                replacement=True, generator=generator)
                        collision = negative.eq(positive[:, None])
                    vectors = docs(doc_ids[batch])
                    positive_score = (vectors * targets(positive)).sum(dim=1)
                    negative_scores = (vectors[:, None] * targets(negative)).sum(dim=2)
                    loss = -(F.logsigmoid(positive_score) + F.logsigmoid(-negative_scores).sum(dim=1)).mean()
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    total += loss.item() * len(batch)
                losses.append(dict(epoch=epoch, mean_negative_sampling_loss=total / len(word_ids)))
            matrix = docs.weight.detach().numpy().copy()
    finally:
        torch.set_num_threads(previous_threads)
    matrix[lengths == 0] = 0
    return normalize(matrix), pd.DataFrame(losses), pd.DataFrame(
        dict(feature_index=np.arange(len(words)), token=words, occurrences=[vocabulary[word] for word in words])
    )


def stage_existing(staged, origin):
    """Copy the existing complete representation package without writing to its source."""
    for name in ("DataPreparation", "Preprocessing", "Representation/Step2"):
        copytree(origin / name, staged / name, dirs_exist_ok=True)


def build_base(staged, args, previous):
    prepared, preprocessing, step2 = staged / "DataPreparation", staged / "Preprocessing", staged / "Representation/Step2"
    candidates = (ROOT, previous)
    if not (args.rebuild or args.quotes_input or args.glove or args.minilm_dir):
        for origin in candidates:
            manifest = origin / "Representation/Step2/representation_manifest.csv"
            required = [origin / name for name in (
                "DataPreparation/quotes_clean.jsonl", "DataPreparation/quotes_authors.jsonl",
                "Preprocessing/preprocessing_variants.jsonl", "Preprocessing/preprocessing_summary.csv",
                "Preprocessing/preprocessing_row_index.csv",
            )]
            if manifest.is_file() and all(path.is_file() for path in required):
                stage_existing(staged, origin)
                print(f"Copied existing Steps 1 and 2 artifacts from {origin}", flush=True)
                return load_inputs(step2, prepared, preprocessing)

    if args.quotes_input is None and (ROOT / "DataPreparation/quotes_clean.jsonl").is_file() \
            and (ROOT / "DataPreparation/quotes_authors.jsonl").is_file():
        copytree(ROOT / "DataPreparation", prepared)
    else:
        raw = load_data(args.quotes_input)
        # The project's own raw JSONL already contains an index from its earlier audit.
        prepare_quotes(raw.drop(columns="quote_id", errors="ignore"), prepared)
    run_preprocessing(prepared, preprocessing)
    artifacts = Artifacts(step2, load_corpus(prepared, preprocessing))
    for family in FAMILY_DIRS:
        build_family(artifacts, family, args.glove or GLOVE_DEFAULT, args.minilm_dir, reuse=False)
    artifacts.publish()
    write_methodology(artifacts)
    save_step2_figures(step2)
    return load_inputs(step2, prepared, preprocessing)


def export_catalog(root, inputs, dense_csv):
    docdir = root / "Doc2Vec"
    (docdir / "figures").mkdir(parents=True)
    print("Training Doc2Vec on the saved filtered quotation tokens.", flush=True)
    matrix, loss, vocabulary = train_doc2vec(inputs.corpus.tokens["p5"], **DOC_SETTINGS)
    np.save(docdir / "vectors.npy", matrix, allow_pickle=False)
    loss.to_csv(docdir / "training_loss.csv", index=False)
    vocabulary.to_csv(docdir / "vocabulary.csv", index=False)
    write_json(docdir / "model_metadata.json", dict(
        architecture="PV-DBOW", objective="Negative sampling", negative_distribution="Unigram count to power 0.75",
        token_variant="P5", normalization="L2", training_population="Aligned English Quotes", **DOC_SETTINGS,
    ))
    inputs.corpus.index.to_csv(root / "row_index.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(loss.epoch, loss.mean_negative_sampling_loss, color=PALETTE[0])
    ax.set(title="Doc2Vec training loss", xlabel="Epoch", ylabel="Mean negative sampling loss")
    save_figure(fig, docdir / "figures", "doc2vec_training_loss")
    catalog = inputs.manifest.reset_index().copy()
    for field in ("matrix_file", "vocabulary_file", "l2_companion_file", "model_metadata_file"):
        catalog[field] = catalog[field].map(lambda path: f"Step2/{path}" if path else "")
    drow = dict(representation_id=DOC2VEC, name=MAPS[DOC2VEC], family="Doc2Vec", preprocessing_variant="P5",
                input_identity=inputs.identity["step2_input_identity"], dimensions=DOC_SETTINGS["dimensions"],
                feature_weighting="Paragraph vectors learned by word prediction", normalization="L2",
                model_source="PyTorch implementation of PV-DBOW", random_state=DOC_SETTINGS["seed"],
                matrix_file="Doc2Vec/vectors.npy", matrix_sha256=sha256_file(docdir / "vectors.npy"),
                model_metadata_file="Doc2Vec/model_metadata.json")
    catalog = pd.concat([catalog, pd.DataFrame([drow])], ignore_index=True)
    catalog["row_index_file"] = "row_index.csv"
    catalog["row_index_sha256"] = sha256_file(root / "row_index.csv")
    catalog["storage_format"] = catalog.matrix_file.map(lambda name: "SciPy sparse NPZ" if name.endswith(".npz") else "NumPy NPY")
    catalog["dense_csv_file"] = ""
    if dense_csv:
        (root / "DenseCSV").mkdir()
        for i, row in catalog.loc[catalog.storage_format.eq("NumPy NPY")].iterrows():
            values = np.load(root / row.matrix_file, allow_pickle=False)
            frame = pd.DataFrame(values, columns=[f"component_{k+1:03d}" for k in range(values.shape[1])])
            frame.insert(0, "canonical_quote_id", inputs.corpus.index.canonical_quote_id)
            relative = f"DenseCSV/{row.representation_id}.csv.gz"
            frame.to_csv(root / relative, index=False, float_format="%.9g",
                         compression={"method": "gzip", "mtime": 0})
            catalog.at[i, "dense_csv_file"] = relative
    catalog.to_csv(root / "representation_catalog.csv", index=False)
    return matrix


def saved_umap(inputs, valid_ids):
    step4 = ROOT / "PreClustering/Step4"
    manifest = step4 / "analysis_manifest.json"
    if not manifest.is_file():
        return {}
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    name = "projection_coordinates.csv"
    path = step4 / name
    if saved["settings"].get("step2_files") != inputs.identity["step2_files"] or not path.is_file() \
            or saved["outputs"].get(name) != sha256_file(path):
        return {}
    points = pd.read_csv(path).query("method == 'UMAP' and trial == 'Baseline'")
    return {rid: group[["x", "y"]].to_numpy() for rid, group in points.groupby("representation_id")
            if np.array_equal(group.canonical_quote_id, valid_ids)}


def plot_maps(output, points, author, tags):
    screened = pd.Series(author)
    names = screened.loc[screened.ne("")].value_counts().head(8).index.tolist()

    def panels(title):
        fig, axes = plt.subplots(2, 4, figsize=(13.6, 6), layout="constrained")
        fig.suptitle(title, fontsize=14)
        axes.flat[-1].set_axis_off()
        for ax, name in zip(axes.flat, MAPS.values()):
            ax.set(title=name, xticks=[], yticks=[])
        return fig, axes.flat

    def scatter(ax, values, active, color, size=9):
        ax.scatter(values[active, 0], values[active, 1], color=color, s=size, linewidths=0, alpha=.72)

    fig, axes = panels("Quotation representations colored by screened author")
    for ax, values in zip(axes, points.values()):
        scatter(ax, values, ~np.isin(author, names), "#BECBD5", 5)
        for label, color in zip(names, PALETTE):
            scatter(ax, values, author == label, color)
    handles = [Line2D([], [], marker="o", linestyle="", color=color, label=label) for label, color in zip(names, PALETTE)]
    handles.append(Line2D([], [], marker="o", linestyle="", color="#BECBD5", label="Other or unscreened"))
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False, fontsize=9)
    save_figure(fig, output, "umap_by_author")

    for theme in THEMES:
        active = np.array([theme in member for member in tags])
        if not active.any():
            continue
        fig, axes = panels(f"Quotations tagged {theme} ({active.sum():,} quotes)")
        for ax, values in zip(axes, points.values()):
            scatter(ax, values, ~active, "#BECBD5", 5)
            scatter(ax, values, active, PALETTE[1])
        save_figure(fig, output, f"umap_theme_{theme}")


def export_umap(root, inputs, doc2vec, reuse):
    out = root / "UMAP"
    (out / "figures").mkdir(parents=True)
    aligned = inputs.corpus.index
    blocked = set(inputs.zero.representation_row) | set(inputs.low.representation_row)
    blocked.update(np.flatnonzero(~doc2vec.any(axis=1)).tolist())
    good = ~aligned.representation_row.isin(blocked)
    main = aligned.loc[good].reset_index(drop=True)
    if len(main) < 4:
        raise ValueError("At least four common nonzero quotation representations are needed for UMAP.")
    ids = main.canonical_quote_id.to_numpy()
    authors = inputs.corpus.authors
    screened = authors.loc[~authors.canonical_quote_id.duplicated(keep=False)].set_index("canonical_quote_id")["author"]
    author = main.canonical_quote_id.map(screened).fillna("").to_numpy()
    tags = inputs.corpus.quotes.loc[good, "tags_normalized"].tolist()
    cached = saved_umap(inputs, ids) if reuse else {}
    points, all_rows, provenance = {}, [], []
    for rid in MAPS:
        values = cached.get(rid)
        source = "Verified Step 4 coordinates"
        if values is None:
            matrix = doc2vec if rid == DOC2VEC else read_matrix(inputs.matrix_paths[rid])
            # Metadata is joined only after the fit.
            values = fit_umap(matrix[good.to_numpy()], BASELINE)
            source = "Fitted by the representation workflow"
        points[rid] = values
        provenance.append(dict(representation_id=rid, coordinate_source=source))
        all_rows.append(main.assign(representation_id=rid, x=values[:, 0], y=values[:, 1],
                                    screened_author=author, screened_tags_json=[json.dumps(t, ensure_ascii=False) for t in tags]))
    pd.concat(all_rows, ignore_index=True).to_csv(out / "umap_coordinates.csv", index=False)
    excluded = aligned.loc[~good].copy()
    excluded["zero_representations"] = excluded.representation_row.map(
        inputs.zero.groupby("representation_row").representation_id.agg(" ".join)).fillna("")
    no_tokens = ~doc2vec.any(axis=1)
    empty_doc = no_tokens[excluded.representation_row.to_numpy(dtype=int)]
    excluded.loc[empty_doc, "zero_representations"] = (excluded.loc[empty_doc, "zero_representations"] + " " + DOC2VEC).str.strip()
    excluded["low_energy_representations"] = excluded.representation_row.map(
        inputs.low.groupby("representation_row").representation_id.agg(" ".join)).fillna("")
    excluded.to_csv(out / "excluded_quotes.csv", index=False)
    write_json(out / "projection_metadata.json", dict(n_neighbors=BASELINE[0], min_dist=BASELINE[1], seed=BASELINE[2],
                                                     quotes=len(main), excluded_quotes=len(excluded),
                                                     options=UMAP_OPTIONS, projections=provenance))
    plot_maps(out / "figures", points, author, tags)
    return len(main)


def export_thematic_retrieval(root, inputs):
    """Compare exact cosine neighborhoods on the Step 3 quotation population."""
    index = inputs.corpus.index
    inclusive = np.flatnonzero(~index.representation_row.isin(inputs.zero.representation_row).to_numpy())
    main_positions = np.flatnonzero(~index.representation_row.iloc[inclusive].isin(inputs.low.representation_row).to_numpy())
    main = inclusive[main_positions]
    if len(main) <= max(K_VALUES) or not any(inputs.corpus.quotes.tags_normalized.iloc[main]):
        print("Skipped thematic retrieval: too few quotations with usable metadata.", flush=True)
        return False
    meta, _ = align_main_metadata(inputs, main)
    if not len(meta.cross_queries):
        print("Skipped thematic retrieval: too few screened and tagged cross-author candidates.", flush=True)
        return False
    ids = meta.quotes.canonical_quote_id.to_numpy()
    modes = [
        ("All candidates", np.arange(len(ids)), None),
        ("Cross-author", meta.cross_queries, meta.cross_candidates),
    ]
    k = 10
    observed = []
    for rid in RETRIEVAL_LABELS:
        # Match Step 3 by excluding low-energy LSA vectors after computing cosine scores.
        full = cosine_block(read_matrix(inputs.matrix_paths[rid])[inclusive])
        scores = full[np.ix_(main_positions, main_positions)]
        for mode, queries, pools in modes:
            ranks = rank_matrix(scores, ids, queries, pools, ks=(k,))
            metrics = macro_metrics(neighborhood_metrics(meta, queries, ranks.indexes))
            observed.append(dict(representation_id=rid, mode=mode, k=k, queries=len(queries), **metrics))
    random = baseline_draws(meta, SEED, BASELINE_DRAWS)
    comparison = baseline_comparison(pd.DataFrame(observed), random).query("metric == 'shared_tag_precision'").copy()
    comparison.insert(1, "representation", comparison.representation_id.map(
        {rid: label.replace("\n", " ") for rid, label in RETRIEVAL_LABELS.items()}
    ))

    out = root / "Similarity"
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(out / "thematic_retrieval_summary.csv", index=False, float_format="%.9g")
    positions = np.arange(len(RETRIEVAL_LABELS))
    fig, axes = plt.subplots(1, 2, figsize=(18, 4.85), sharey=True, layout="constrained")
    for ax, (mode, _, _), color in zip(axes, modes, ("#2D5191", "#137D79")):
        rows = comparison[comparison["mode"].eq(mode)].set_index("representation_id").loc[list(RETRIEVAL_LABELS)]
        bars = ax.bar(positions, rows.observed, color=color, label="Exact retrieval", zorder=2)
        mean = ax.axhline(rows.random_mean.iat[0], color="#202D3E", linestyle="--", label="Random mean", zorder=3)
        band = ax.axhspan(rows.random_p05.iat[0], rows.random_p95.iat[0], alpha=.22, color="#7D91A5",
                          label="Random 5th–95th percentiles", zorder=3)
        ax.set(title=mode, ylabel="Macro shared-tag precision@10")
        ax.set_xticks(positions, list(RETRIEVAL_LABELS.values()), fontsize=8.5)
        ax.bar_label(bars, labels=[f"{value:.2%}" if rid in ("R20", "R21") else ""
                                  for rid, value in rows.observed.items()], padding=3, fontsize=9)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.tick_params(axis="y", labelleft=True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(handles=[mean, band, bars], loc="upper left", frameon=False, fontsize=9)
    axes[0].set_ylim(0, comparison.observed.max() * 1.14)
    save_figure(fig, figures, "thematic_retrieval_and_random_reference")
    return True


def settings(args):
    legacy = ROOT / "Representation/Step2/representation_manifest.csv"
    return dict(code_sha256=sha256_file(Path(__file__)), dense_csv=args.dense_csv,
                versions={name: version(name) for name in ("numpy", "pandas", "scipy", "scikit-learn",
                                                          "torch", "umap-learn", "matplotlib")},
                local_quotes=sha256_file(args.quotes_input) if args.quotes_input else None,
                local_glove=sha256_file(args.glove) if args.glove else None,
                local_minilm=verify_minilm_snapshot(args.minilm_dir) if args.minilm_dir else None,
                project_representation_manifest=sha256_file(legacy) if legacy.is_file() else None)


def cache_matches(out, config):
    stamp = out / "workflow_manifest.json"
    if not stamp.is_file():
        return False
    saved = json.loads(stamp.read_text(encoding="utf-8"))
    return saved.get("settings") == config and bool(saved.get("outputs")) and all(
        (out / name).is_file() and sha256_file(out / name) == digest for name, digest in saved["outputs"].items()
    )


def rename_figures(root):
    for path in root.rglob("figures/*.png"):
        stem = path.stem
        prefix, _, suffix = stem.partition("_")
        if prefix.isdecimal() and suffix:
            path.replace(path.with_stem(suffix))


def publish(staged, output, settings_record, inputs, projected):
    outputs = {path.relative_to(staged).as_posix(): sha256_file(path) for path in staged.rglob("*") if path.is_file()}
    stamp = output / "workflow_manifest.json"
    previous = json.loads(stamp.read_text(encoding="utf-8")).get("outputs", {}) if stamp.is_file() else {}
    copytree(staged, output, dirs_exist_ok=True)
    for name in previous.keys() - outputs.keys():
        path = (output / name).resolve()
        if path.is_relative_to(output) and path.is_file() and sha256_file(path) == previous[name]:
            path.unlink()
    write_json(stamp, dict(settings=settings_record, outputs=outputs,
                           corpus_identity=inputs.identity["step2_input_identity"], quotations=len(inputs.corpus.index),
                           projected_quotations=projected, representations=len(inputs.manifest) + 1))


def run(args):
    out = args.output_dir.resolve()
    protected = [ROOT / folder for folder in ("DataPreparation", "Preprocessing", "Representation", "EDA",
                                               "RepresentationAnalysis", "PreClustering", "Clustering", "Final")]
    protected.append(ROOT.parent / "AIhuman")
    if ROOT.resolve().is_relative_to(out) or any(out.is_relative_to(path.resolve()) for path in protected):
        raise ValueError("Use a separate output directory outside the existing research artifacts.")
    config = settings(args)
    if not args.rebuild and cache_matches(out, config):
        print(f"Reused verified English Quotes workflow at {out}")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="representation-workflow-", dir=out.parent) as temp:
        staged = Path(temp)
        with threadpool_limits(limits=4):
            inputs = build_base(staged, args, out)
            doc_matrix = export_catalog(staged / "Representation", inputs, args.dense_csv)
            n = export_umap(staged / "Representation", inputs, doc_matrix, reuse=not args.rebuild)
            retrieval = export_thematic_retrieval(staged / "Representation", inputs)
        rename_figures(staged)
        retrieval_note = (
            "The thematic retrieval figure compares the share of the ten nearest neighbors that share a tag with "
            "the query, averaged across eligible queries. The cross-author panel restricts retrieval to screened "
            "quotations by different authors. The dashed line and shaded band show the mean and 5th–95th percentiles "
            "of 50 uniform random draws from the same candidate pools. Both Sentence-BERT variants are included.\n\n"
            if retrieval else ""
        )
        (staged / "methodology.md").write_text(
            "# English Quotes representation workflow\n\n"
            "TF-IDF is sparse and count-based. LSA derives dense vectors from TF-IDF. GloVe represents quotes "
            "by pooling pretrained word vectors. Sentence-BERT creates contextual document vectors using the existing "
            "MiniLM encoder. Doc2Vec learns one vector per quotation by predicting its filtered tokens with negative "
            "sampling. These Doc2Vec vectors describe the fitted corpus. No inference interface for new documents is exposed.\n\n"
            "The matrix row index uses canonical quotation IDs. Native sparse NPZ and dense NPY files preserve the original "
            "matrices. The CSV catalog links them to the shared row index. When requested, gzip-compressed CSV exports "
            "include the canonical ID and every dense component.\n\n"
            f"Cosine UMAP uses a common population of {n:,} quotations. Zero vectors and previously flagged low-energy "
            "LSA rows are recorded in the exclusion table. Screened author and theme annotations color the plots after "
            "projection. Theme highlights preserve overlapping labels.\n\n" + retrieval_note +
            "[Paragraph Vector](https://proceedings.mlr.press/v32/le14.html)\n",
            encoding="utf-8",
        )
        publish(staged, out, config, inputs, n)
    print(f"Saved English Quotes representations and figures to {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--quotes-input", type=Path, help="Local copy of the English Quotes JSONL or Arrow input.")
    parser.add_argument("--glove", type=Path, help="Local GloVe 50-dimensional text or gzip file for a fresh build.")
    parser.add_argument("--minilm-dir", type=Path, help="Local copy of the pinned MiniLM snapshot.")
    parser.add_argument("--dense-csv", action="store_true", help="Also export dense matrices as gzip-compressed CSVs.")
    parser.add_argument("--rebuild", action="store_true", help="Recompute preprocessing, all representations and UMAP in this package.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
