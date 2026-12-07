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
