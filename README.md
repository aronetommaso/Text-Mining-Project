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
python -m nltk.downloader -d .nltk_data averaged_perceptron_tagger_eng wordnet
```

The project loads NLTK data from `.nltk_data` and the usual NLTK data directories. The project-local folder can be reused when switching Python environments.

Set `DATASET_PATH` in `.env` to the downloaded Kaggle CSV path, or pass `--csv`. The default Quotes input uses the pinned Hugging Face revision. MiniLM is loaded from a pinned Hugging Face snapshot. Pass `--glove` with the GloVe 6B 50-dimensional text file or its gzip equivalent. The default GloVe path is the Gensim cache file `~/gensim-data/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz`. [English Quotes](https://huggingface.co/datasets/Abirate/english_quotes) · [AI vs Human corpus](https://www.kaggle.com/datasets/alitaqishah/ai-vs-human-text-classification-dataset-2026) · [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [GloVe downloads](https://nlp.stanford.edu/projects/glove/)

```powershell
python main.py --glove "C:\path\to\glove.6B.50d.txt"
python main.py --eda-only
python main.py --dataset ai --csv "C:\path\to\ai_vs_human_text_2026.csv"
```

`--eda-only` includes preparation, the group split manifest, and the development leakage diagnostic. It skips the GloVe/MiniLM matrices, the model-token audit, and the exploratory clustering pilot. The original EDA entry points remain `python author.py` and `python ai_human.py`.

`--quotes-input` accepts a local JSONL copy. Install `pyarrow` to load a local Arrow stream or file.

- `output/Authors/EDA` and `output/AIhuman/EDA` store the plots and audit tables.
- `output/Authors/DataPreparation` stores the raw, cleaned, and author-profile quote corpora.
- `output/AIhuman/DataPreparation` stores the deduplicated corpus, template-family assignments, and frozen split. `group_splits.csv` assigns each development text a validation fold.
- Each `Representation` folder stores matrices and a `row_index.csv` that defines their row order. AI vs Human exploratory matrices use development data. Refit learned transformations within each training fold for model evaluation.
- `output/AIhuman/Classification/LeakageDiagnostic` stores the matched-test experiment on development data. The test partition in `group_splits.csv` remains reserved for final evaluation.
