"""Use project-local NLTK data and check resources before running the analysis."""

from pathlib import Path


def configure_nltk_data() -> None:
    from nltk import data

    local_data = str(Path(__file__).resolve().parent / ".nltk_data")
    if local_data not in data.path:
        data.path.insert(0, local_data)


def require_nltk_resources(include_wordnet: bool) -> None:
    try:
        configure_nltk_data()
        from nltk import pos_tag
    except ModuleNotFoundError as error:
        if error.name != "nltk":
            raise
        raise SystemExit("Install NLTK in the active environment with `python -m pip install nltk`.") from None

    missing = []
    try:
        pos_tag(["example"])
    except (LookupError, FileNotFoundError):
        missing.append("averaged_perceptron_tagger_eng")

    if include_wordnet:
        from nltk.corpus import wordnet

        try:
            wordnet.ensure_loaded()
        except (LookupError, FileNotFoundError):
            missing.append("wordnet")

    if missing:
        raise SystemExit(
            f"Missing NLTK resources ({', '.join(missing)}).\n"
            "Run this command from the project directory and rerun the analysis.\n"
            f"  python -m nltk.downloader -d .nltk_data {' '.join(missing)}"
        )
