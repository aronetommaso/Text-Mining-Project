
"""Run the expanded EDA, data preparation, and exploratory text representations."""

import argparse
from hashlib import sha256
from pathlib import Path

import ai_human
import author
from matplotlib import pyplot as plt
import pandas as pd
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("both", "quotes", "ai"), default="both")
    parser.add_argument("--eda-only", action="store_true", help="Run EDA, preparation, and the development leakage diagnostic.")
    parser.add_argument("--quotes-input", type=Path, help="Use a local Quotes JSONL or Arrow file.")
    parser.add_argument("--csv", type=Path, help="Use a local Kaggle CSV. Defaults to DATASET_PATH.")
    parser.add_argument("--glove", type=Path, help="Use a GloVe 50d text or gzip file.")
    parser.add_argument("--minilm-dir", type=Path, help="Use a local all-MiniLM-L6-v2 snapshot directory.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "output")
    args = parser.parse_args()

    quotes_dir = args.output_root / "Authors"
    ai_dir = args.output_root / "AIhuman"
    use_ai = args.dataset in ("both", "ai")
    use_quotes = args.dataset in ("both", "quotes")
    if use_quotes or not args.eda_only:
        from nltk_resources import require_nltk_resources

        require_nltk_resources(include_wordnet=use_quotes)
    style = {"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
             "font.size": 10, "axes.labelcolor": "#243347", "text.color": "#18283C"}
    with plt.rc_context(style), threadpool_limits(limits=4):
        if use_ai:
            from classification_audit import refine_classification
            from classification_splits import prepare_classification, RAW_THRESHOLD

            csv = ai_human.dataset_path(args.csv)
            raw = pd.read_csv(csv)
            ai_source = (f"[Kaggle {ai_human.DATASET}](https://www.kaggle.com/datasets/{ai_human.DATASET}), "
                         f"`{csv.name}` (SHA-256 `{sha256(csv.read_bytes()).hexdigest()}`).")
            documents, sentences, pairs = ai_human.run_eda(raw, ai_dir / "EDA", ai_source, RAW_THRESHOLD)
            refine_classification(documents, sentences, ai_dir / "EDA")
            ai_clean, split = prepare_classification(raw, documents, pairs, ai_dir / "EDA", ai_dir / "DataPreparation",
                                                     ai_dir / "Classification" / "LeakageDiagnostic")

        if use_quotes:
            from quote_refinement import refine_quotes

            quotes = author.load_data(args.quotes_input)
            quote_source = f"Hugging Face `{author.DATASET}`, revision `{author.REVISION}`, split `train`."
            if args.quotes_input:
                checksum = sha256(args.quotes_input.read_bytes()).hexdigest()
                quote_source = f"`{args.quotes_input.name}` (SHA-256 `{checksum}`)."
            author.run_eda(quotes, quotes_dir / "EDA", quote_source)
            quote_clean, quote_tokens = refine_quotes(quotes, quotes_dir / "EDA", quotes_dir / "DataPreparation")

        if not args.eda_only:
            from text_representations import GLOVE_DEFAULT, MiniLMEncoder, classification_representations, quote_representations

            encoder = MiniLMEncoder(args.minilm_dir)
            if use_ai:
                classification_representations(ai_clean, split, encoder, ai_dir / "Representation")
            if use_quotes:
                quote_representations(quote_clean, quote_tokens, encoder, args.glove or GLOVE_DEFAULT,
                                      quotes_dir / "EDA", quotes_dir / "Representation")
    print(f"Saved the analysis to {args.output_root}")


if __name__ == "__main__":
    main()
