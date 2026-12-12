# Text-Mining-Project
Project of Text Mining &amp; Search Course

## How to Clone the Repo:

```bash
git clone https://github.com/aronetommaso/Text-Mining-Project.git
```

## Reproduce the analysis

Run these commands from the project root in a Python 3.11 environment.

```powershell
python -m pip install numpy pandas scipy "scikit-learn==1.8.0" matplotlib python-dotenv ftfy wordcloud nltk
python -m pip install "huggingface-hub==0.36.0" "transformers==4.57.3" torch "umap-learn==0.6.0"
python -m nltk.downloader -d .nltk_data averaged_perceptron_tagger_eng wordnet stopwords
```

The project loads NLTK data from `.nltk_data` and the usual NLTK data directories. The project-local folder can be reused when switching Python environments.

Set `DATASET_PATH` in `.env` to the downloaded Kaggle CSV path, or pass `--csv`. The default Quotes input uses the pinned Hugging Face revision. MiniLM is loaded from a pinned Hugging Face snapshot. Pass `--glove` with the GloVe 6B 50-dimensional text file or its gzip equivalent. The default GloVe path is the Gensim cache file `~/gensim-data/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz`. [English Quotes](https://huggingface.co/datasets/Abirate/english_quotes) · [AI vs Human corpus](https://www.kaggle.com/datasets/alitaqishah/ai-vs-human-text-classification-dataset-2026) · [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [GloVe downloads](https://nlp.stanford.edu/projects/glove/)

```powershell
python main.py --glove "C:\path\to\glove.6B.50d.txt"
python main.py --eda-only
python main.py --dataset ai --csv "C:\path\to\ai_vs_human_text_2026.csv"
```

`--eda-only` includes preparation, the group split manifest, and the development leakage diagnostic. The full run also generates the GloVe/MiniLM matrices and the model-token audit. The original EDA entry points remain `python author.py` and `python ai_human.py`. The fixed-k quote pilot is available in the Git history.

`--quotes-input` accepts a local JSONL copy. Install `pyarrow` to load a local Arrow stream or file.

- `output/Authors/EDA` and `output/AIhuman/EDA` store the plots and audit tables.
- `output/Authors/DataPreparation` stores the raw, cleaned, and author-profile quote corpora.
- `output/AIhuman/DataPreparation` stores the deduplicated corpus, template-family assignments, and frozen split. `group_splits.csv` assigns each development text a validation fold.
- Each `Representation` folder stores matrices and a `row_index.csv` that defines their row order. AI vs Human exploratory matrices use development data. Refit learned transformations within each training fold for model evaluation.
- `output/AIhuman/Classification/LeakageDiagnostic` stores the matched-test experiment on development data. The test partition in `group_splits.csv` remains reserved for final evaluation.

## English Quotes preprocessing study

Run the preprocessing study against the two prepared quote corpora.

```powershell
python quote_preprocessing.py
```

On a fresh clone, use `python main.py --dataset quotes --eda-only` once to create `quotes_clean.jsonl` and `quotes_authors.jsonl`. The preprocessing study reads those files from `output/Authors/DataPreparation` and writes its own tables, row index, transformed tokens, methodology, and figures to `output/Authors/Preprocessing`. It can reuse a matching representation index. The study uses prepared text and NLTK's English stopword list, POS tagger, and WordNet from the setup commands above.

P0–P3 reproduce the existing lexical baselines. P4 expands high-confidence contractions. P5 and P6 compare NLTK and scikit-learn stopword filters. P7 evaluates a configurable dialogue-word trial. P8–P10 compare independent morphological transformations against P5. Pass `--domain-stopwords <file.csv>` to replace the trial list. The file needs `term` and `reason` columns with one token per row. A header-only CSV produces a trial with no extra terms.

## English Quotes Step 2 representations

After the quote preparation and preprocessing study, run the representation audit with the Python 3.11 dependencies above.

```powershell
python quote_representations.py
python quote_representations.py --reuse
python quote_representations.py --family sparse
python quote_representations.py --family lsa
python -m unittest discover -s tests
```

The Step 2 entry point consumes the cleaned and screened quote corpora and the Step 1 token export, row index, and summary. `--prepared-dir`, `--preprocessing-dir`, and `--output-dir` support alternate locations. LSA uses the checked P5 and P10 sparse inputs built by the sparse family. `--family glove` and `--family sbert` also run independently. Use `--glove` for a local 50-dimensional GloVe text or gzip file outside the default cache. Use `--minilm-dir` for a local copy of the exact pinned MiniLM snapshot. Otherwise, the default resolver uses the pinned Hugging Face revision.

Outputs go under `output/Authors/Representation/Step2`. The shared manifest lists the 21 representation IDs, matrix paths, checksums, row index, vocabulary tables, and model metadata. The `Sparse`, `LSA`, `GloVe`, and `SentenceBERT` directories contain the family diagnostics. Figures are generated by `quote_representation_figures.py` from those tables. `text_representations.py` supplies the shared GloVe loader and MiniLM encoder. The parent representation directory contains the earlier outputs. `--reuse` verifies complete family artifacts against the input, configuration, local model identity, and saved file hashes.

## English Quotes Step 3 similarity and neighborhoods

Run the standalone similarity audit after Step 2.

```powershell
python quote_similarity.py
python quote_similarity.py --reuse
python -m unittest discover -s tests
```

The audit loads the aligned Step 2 manifest, matrices, vocabulary files, and diagnostics with the prepared quotes and Step 1 tokens. `--step2-dir`, `--prepared-dir`, `--preprocessing-dir`, and `--output-dir` support alternate locations. It uses saved vectors, including R01/R02 L2 companions. The comparison corpus uses their common valid rows and records a separate sensitivity for very low-energy LSA projections.

Results are saved under `output/Authors/RepresentationAnalysis/Step3`. The analysis uses exact unordered cosine pairs and exact top-k rankings with canonical ID tie-breaking. Spearman uses one fixed sample of up to 120,000 unordered pairs. The 50 random reference draws match the query and candidate constraints and draw without replacement. Seed 42 controls sampling. Empty tags are missing metadata, and the cross-author candidate pool uses screened identities and nonempty tags.

The main tables cover similarities, neighborhoods, agreement, metadata comparisons, random baselines, and targeted linguistic checks. `nearest_neighbors.csv.gz` stores up to 20 ranks per quote and representation. See `methodology.md`, `findings.md`, `qualitative_neighbors.md`, and `figures/` for the review. The analysis manifest records input, code, and output hashes for `--reuse`. Figures can also be regenerated directly from the exported tables with `quote_similarity_figures.save_similarity_figures`.

## English Quotes Step 4 pre-clustering exploration

Run Step 4 after the Step 2 representations and Step 3 similarity audit are available.

```powershell
python quote_preclustering.py
python quote_preclustering.py --reuse
python quote_preclustering.py --figures-only
python -m unittest discover -s tests
```

Step 4 validates the saved matrix, corpus and neighbor checksums, then compares six representations on the 2,478 valid Step 3 quotes. It fits linear projections and UMAP on saved text representations. Author, tag, character and length information is added to the fitted maps afterward. The analysis also measures original-space neighborhood distances and graph connectivity and evaluates how well the projections preserve neighbors.

Results are saved under `output/Authors/PreClustering/Step4`. Start with `findings.md`, `methodology.md` and `figures/`. The consolidated tables include the shortlist, geometry, projection coordinates and parameters, projection quality, local density, graph diagnostics and UMAP sensitivity. The analysis manifest records the input, code and result hashes. `--reuse` validates the complete cached run. `--figures-only` redraws figures from the verified analysis tables.

`--step2-dir`, `--step3-dir`, `--prepared-dir`, `--preprocessing-dir` and `--output-dir` support alternate locations. Step 4 uses the saved matrices in place and requires no GloVe or Sentence-BERT model files of its own.

## English Quotes clustering · Steps 5–8

Run the clustering phases in order after the Step 2–4 artifacts are available. Each phase validates the upstream inputs it consumes. The repository's scikit-learn 1.8 dependency supplies DBSCAN and HDBSCAN.

```powershell
python quote_clustering.py --reuse
python author_representations.py --approach direct --reuse
python author_clustering.py --approach direct --reuse
python author_representations.py --approach thematic --reuse
python author_clustering.py --approach thematic --reuse
python clustering_comparison.py --reuse
python -m unittest discover -s tests
```

Quote models use the six original representations on the 2,478 valid quotations. Direct author profiles average valid quotation vectors and normalize the result. Thematic author profiles use the saved quote assignments. The primary author comparison uses a minimum of five valid screened quotations per author. Thresholds 10 and 20 measure sensitivity to author support. For noisy source partitions, the assigned-only thematic profile requires at least five assigned quotations and 50% coverage.

Silhouette selection uses cosine for quote and direct author partitions and Hellinger for thematic author partitions. Density results report both assigned coverage and silhouette on the assigned subset. The default quote centroid search estimates runtime before choosing the full or staged grid. The pilot and both screening and final settings are included in the exported tables.

The quote and author clustering entry points accept `--representation` and `--algorithm` filters. Author clustering also accepts `--threshold 5 10 20`. List multiple representation or algorithm values separated by spaces and quote algorithm names containing spaces. Apply `--figures-only` to quote clustering, author clustering, or comparison to redraw figures from the saved results. `--reuse` validates experiment assignments and supported model artifacts before reuse.

Results go to `output/Authors/Clustering`. Start with `findings.md`, `methodology.md`, and the consolidated experiment, selection, comparison, and stability tables. The quote, direct author, and thematic author directories contain detailed assignments, representations, interpretation tables and figures. The root manifest records completed outputs and their checksums. The generated outputs stay local to each checkout.

## English Quotes final selection and presentation

Run this workflow after the clustering experiments and Step 8 robustness analysis are available.

```powershell
python clustering_final.py --reuse
python clustering_final.py --figures-only
```

The final study validates the saved LSA quotation partition, the direct Sentence-BERT author partition, and the thematic K-Means partition built from the same LSA quotation labels. It reuses their original assignments and adds 20 targeted bootstrap refits for the thematic model. `--reuse` validates the source and output fingerprints. `--figures-only` renders figures from the verified saved analytical tables.

Results go to `output/Authors/Final/`. Open `Reports/final_clustering_selection.md` for the official models, `Reports/storytelling.md` for the research narrative, `Storytelling/Core/index.html` for the 15 core figures, and `Interpretation/QuoteLevel/ClusterCards/atlas.html` for all 30 quote cluster cards. The catalog pairs unnumbered PNG and SVG data figures with explanatory captions and analytical provenance.

## English Quotes preprocessing and representation workflow

Run this single entry point from the repository root to export the matrices and draw the preprocessing, representation, and UMAP figures.

```powershell
python author_representation_workflow.py
```

The workflow uses verified Step 1 and Step 2 artifacts when available. It adds a 100-dimensional Doc2Vec representation trained on the filtered quotation tokens with the PV-DBOW objective and negative sampling. The existing PyTorch dependency supplies training. On a fresh checkout, use the dependency and NLTK setup above, then pass `--glove` with the local GloVe file unless it is at the default path. `--quotes-input` accepts local JSONL or Arrow data with `quote`, `author`, and `tags` columns. `--minilm-dir` selects a local copy of the pinned MiniLM snapshot. `--rebuild` recomputes the package in its own output directory.

The default destination is `output/Authors/RepresentationWorkflow`. In `Representation/`, the `representation_catalog.csv` links each sparse NPZ or dense NPY matrix to the shared `row_index.csv` and, where available, a vocabulary. `--dense-csv` adds compressed CSV copies with canonical quote IDs. Figures are under `Preprocessing/figures`, `Representation/Step2/figures`, `Representation/Doc2Vec/figures`, and `Representation/UMAP/figures`. The UMAP coordinates use a shared valid population, and the same coordinates are used for author and thematic tag overlays.

The thematic retrieval figure is saved as `Representation/Similarity/figures/thematic_retrieval_and_random_reference.png`. It compares shared-tag precision@10 for all candidates and for candidates by different screened authors. The labelled bars include both Sentence-BERT variants, and the score table is in `Representation/Similarity/thematic_retrieval_summary.csv`.

## English Quotes clustering workflow

After exporting the representations, run the second entry point from the repository root.

```powershell
python author_clustering_workflow.py
```

The script reads `output/Authors/RepresentationWorkflow` and writes to `output/Authors/ClusteringWorkflow`. It evaluates average-linkage HAC, Euclidean K-Means, and Spherical K-Means on all exported representations for quotation clustering (K from 2 to 30) and mean-pooled author clustering (K from 2 to 15). Both levels compare models with cosine silhouette. The second author analysis evaluates K-Means with Hellinger silhouette on the distributions of quotations across the selected quotation clusters. The two author analyses use the same cohort, with at least five screened quotations per author.

Start with `report.md` and `selected_configurations.csv`. The `QuoteLevel`, `DirectAuthorLevel`, and `ThematicAuthorLevel` directories contain the sweeps, optimal K by representation and algorithm, cluster diagnostics, selected assignments, UMAP maps, and interpretation. The thematic directory also includes each author's quotation shares, a composition chart, and a theme enrichment heatmap.

The default sweep uses three initializations per centroid fit. Identical runs reuse the results when the inputs, settings, and output checksums match. Pass `--rebuild` for a fresh run or `--input-dir` and `--output-dir` to use different locations. A shorter run for checking the workflow can use a separate output directory.

```powershell
python author_clustering_workflow.py --representations R04 D01 --quote-k-max 4 --author-k-max 4 --starts 1 --output-dir output/Authors/ClusteringWorkflowSmoke
```

### Theme-focused quotation partition

The theme-focused analysis uses truncated Sentence-BERT (R20) with Spherical K-Means and 12 quotation groups. It uses this partition for the quotation UMAP, cluster interpretation, and thematic author profiles.

```powershell
python author_clustering_workflow.py --quote-partition R20 spherical_kmeans 12 --output-dir output/Authors/ClusteringWorkflowThematic
```

`--quote-partition` takes a catalog ID, a method (`average_linkage`, `euclidean_kmeans`, or `spherical_kmeans`), and K from the quotation sweep. The output includes `QuoteLevel/quote_selection_comparison.csv`, which compares the chosen partition with the silhouette reference. The comparison measures how often tagged quotations from different screened authors share a tag within a cluster. A supported theme tag occurs in at least five quotations, covers at least 10% of its cluster, and appears at least twice as frequently as in the full quotation corpus.
