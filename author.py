"""Explore quote lengths, author coverage, tags, and data quality in English Quotes."""

import argparse
import hashlib
from itertools import combinations
from pathlib import Path
import re
import unicodedata

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd


DATASET = "Abirate/english_quotes"
REVISION = "7b544c4920a8be268b48b403c188acf0a462051b"
OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "Authors" / "EDA"
WORD_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*")
QUOTE_MARKS = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})
ENCODING_MARKERS = re.compile(r"\ufffd|Ã[\u0080-\u00bf]|Â[\u0080-\u00bf]|â[\u0080-\u009f€]|[\u0080-\u009f]|ï»¿|ðŸ")
EDITORIAL_TAG = re.compile(r"misattribut|^(?:attributed|paraphras)|^(?:quote-investigator|source-unknown)$")
PROFILE_THRESHOLDS = (1, 2, 3, 5, 10, 20)
BLUE, TEAL = "#2D5191", "#137D79"


def load_data(input_path: Path | None = None) -> pd.DataFrame:
    """Load the pinned Hugging Face split or a local JSONL/Arrow copy."""
    if input_path is None:
        from huggingface_hub import hf_hub_download

        input_path = Path(hf_hub_download(DATASET, "quotes.jsonl", repo_type="dataset", revision=REVISION))
    if input_path.suffix.lower() == ".arrow":
        import pyarrow as pa
        from pyarrow import ipc

        with input_path.open("rb") as stream:
            try:
                table = ipc.open_stream(stream).read_all()
            except pa.ArrowInvalid:
                stream.seek(0)
                table = ipc.open_file(stream).read_all()
            return table.to_pandas()
    return pd.read_json(input_path, lines=True)


def quote_key(text: str) -> str:
    """Build a comparison key while preserving the original quote in the dataset."""
    text = unicodedata.normalize("NFC", text).translate(QUOTE_MARKS).strip()
    if len(text) >= 2 and text.startswith('"') and text.endswith('"'):
        text = text[1:-1]
    return " ".join(text.casefold().split())


def normalize_tags(values) -> tuple[str, ...]:
    # A Hugging Face sequence can arrive as a NumPy array or a Python list.
    if not isinstance(values, (list, tuple, np.ndarray)):
        return ()
    return tuple(sorted({tag.strip().casefold() for tag in values if isinstance(tag, str) and tag.strip()}))


def save_figure(fig, output: Path, name: str) -> None:
    fig.savefig(output / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_ranked(counts: pd.Series, title: str, xlabel: str, output: Path, name: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 6.8), layout="constrained")
    values = counts.head(20).sort_values(kind="stable")
    if values.empty:
        ax.text(0.5, 0.5, "No records available", ha="center", transform=ax.transAxes)
    else:
        bars = ax.barh(values.index, values, color=BLUE)
        ax.bar_label(bars, padding=4)
        ax.set_xlim(0, values.max() * 1.14)
    ax.set(title=title, xlabel=xlabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save_figure(fig, output, name)


def plot_author_coverage(counts: pd.Series, coverage: pd.DataFrame, output: Path) -> None:
    fig, (distribution, thresholds) = plt.subplots(1, 2, figsize=(12, 4.7), layout="constrained")
    if not counts.empty:
        distribution.hist(counts, bins=np.arange(0.5, counts.max() + 1.5), color=BLUE, log=True)
    distribution.set(title="Distribution of quotes per author", xlabel="Distinct usable quotes",
                     ylabel="Number of authors (log scale)")
    distribution.xaxis.set_major_locator(MaxNLocator(integer=True))
    thresholds.plot(coverage["minimum_quotes"], coverage["author_share"], "o-", color=BLUE,
                    label="All usable quotes")
    thresholds.plot(coverage["minimum_quotes"], coverage["review_free_author_share"], "s--", color=TEAL,
                    label="Excluding flagged quotes")
    thresholds.set(title="Author coverage at candidate thresholds", xlabel="Minimum distinct quotes",
                   ylabel="Share of all eligible authors", ylim=(0, 1.06), xticks=PROFILE_THRESHOLDS)
    thresholds.yaxis.set_major_formatter(PercentFormatter(1))
    thresholds.legend(frameon=False)
    save_figure(fig, output, "02_author_coverage")


def plot_lengths(lengths: pd.DataFrame, output: Path) -> None:
    fig, (hist_ax, box_ax) = plt.subplots(2, 1, figsize=(9, 5.4), sharex=True, layout="constrained",
                                        gridspec_kw={"height_ratios": (3, 1)})
    # Keep the full range visible while giving short quotes readable bins.
    edges = np.geomspace(0.9, lengths["word_tokens"].max() + 1, 29)
    hist_ax.hist(lengths["word_tokens"], bins=edges, color=BLUE, edgecolor="white")
    box_ax.boxplot(lengths["word_tokens"], vert=False, showfliers=True,
                   medianprops={"color": TEAL, "linewidth": 2})
    box_ax.set_xscale("log")
    box_ax.set_yticks([])
    box_ax.set_xlabel("Word tokens per quote (log scale)")
    hist_ax.set(title="Quote length in word tokens", ylabel="Number of quotes")
    save_figure(fig, output, "03_quote_word_lengths")

    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    edges = np.geomspace(0.9, lengths["characters"].max() + 1, 32)
    ax.hist(lengths["characters"], bins=edges, color=TEAL, edgecolor="white")
    ax.set(xscale="log", title="Quote length in characters", xlabel="Characters per quote (log scale)",
           ylabel="Number of quotes")
    save_figure(fig, output, "04_quote_character_lengths")


def plot_tags(tags: pd.Series, frequencies: pd.Series, output: Path) -> None:
    plot_ranked(frequencies, "Most frequent tags after editorial screening", "Number of quotes",
                output, "05_top_tags")
    tag_counts = tags.map(len)
    fig, ax = plt.subplots(figsize=(9, 4.2), layout="constrained")
    ax.hist(tag_counts, bins=np.arange(-0.5, tag_counts.max() + 1.5), color=TEAL, edgecolor="white")
    ax.set(title="Tags per quote after editorial screening", xlabel="Number of distinct tags",
           ylabel="Number of quotes")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save_figure(fig, output, "06_tags_per_quote")

    top_tags = frequencies.head(15).index.tolist()
    cooccurrence = pd.DataFrame(0, index=top_tags, columns=top_tags)
    for quote_tags in tags:
        selected = set(top_tags).intersection(quote_tags)
        for left, right in combinations(selected, 2):
            cooccurrence.loc[left, right] += 1
            cooccurrence.loc[right, left] += 1
    cooccurrence.index.name = "tag"
    cooccurrence.to_csv(output / "tag_cooccurrence_counts.csv")
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    if top_tags:
        matrix = cooccurrence.to_numpy(dtype=float)
        np.fill_diagonal(matrix, np.nan)
        image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, cooccurrence.to_numpy().max()))
        ax.set_xticks(range(len(top_tags)), top_tags, rotation=45, ha="right")
        ax.set_yticks(range(len(top_tags)), top_tags)
        fig.colorbar(image, ax=ax, label="Number of quotes with both tags", shrink=0.8)
    else:
        ax.text(0.5, 0.5, "No tags available after screening", ha="center", transform=ax.transAxes)
        ax.set_axis_off()
    ax.set_title("Co-occurrence of the 15 most frequent screened tags", pad=12)
    save_figure(fig, output, "07_tag_cooccurrence")


def run_eda(df: pd.DataFrame, output: Path, source: str) -> None:
    """Describe the original observations and the coverage of candidate author profiles."""
    missing = {"quote", "author", "tags"} - set(df.columns)
    if missing:
        raise ValueError(f"Missing English Quotes columns: {', '.join(sorted(missing))}")
    output.mkdir(parents=True, exist_ok=True)
    df = df.reset_index(drop=True)

    quotes = df["quote"].astype("string").fillna("").str.strip()
    words = quotes.map(lambda text: len(WORD_PATTERN.findall(text)))
    usable = words.gt(0)
    if not usable.any():
        raise ValueError("No quotes contain word tokens.")
    names = df["author"].astype("string").fillna("").str.rstrip(" ,").str.split().str.join(" ")
    author_keys = names.str.normalize("NFC").str.casefold()
    named = author_keys.ne("")
    tags = df["tags"].map(normalize_tags)
    editorial = tags.map(lambda values: tuple(tag for tag in values if EDITORIAL_TAG.search(tag)))
    screened_tags = tags.map(lambda values: tuple(tag for tag in values if not EDITORIAL_TAG.search(tag)))
    encoding = quotes.str.contains(ENCODING_MARKERS) | names.str.contains(ENCODING_MARKERS)
    attribution = editorial.map(len).gt(0)
    keys = quotes.map(quote_key)
    duplicated = usable & keys.duplicated(keep=False)
    author_counts_by_quote = author_keys[usable & named].groupby(keys).nunique()
    conflicting_quotes = author_counts_by_quote[author_counts_by_quote.gt(1)].index
    conflicting = keys.isin(conflicting_quotes)
    flags = pd.DataFrame({
        "data_row": df.index + 1, "author": df["author"], "empty_quote": quotes.eq(""),
        "no_word_tokens": ~usable, "missing_author": ~named, "no_tags": tags.map(len).eq(0),
        "suspected_encoding_issue": encoding, "duplicate_quote": duplicated,
        "conflicting_authors": conflicting, "editorial_tags": editorial.map(", ".join),
    })
    review = encoding | attribution | conflicting
    issues = ~usable | ~named | flags["no_tags"] | duplicated | review
    flags.loc[issues].to_csv(output / "quote_issues.csv", index=False)
    quality = pd.Series({
        "records": len(df), "usable_quotes": int(usable.sum()), "empty_quotes": int(quotes.eq("").sum()),
        "nonempty_quotes_without_word_tokens": int((quotes.ne("") & ~usable).sum()),
        "missing_or_blank_authors": int((~named).sum()), "null_tag_lists": int(df["tags"].isna().sum()),
        "quotes_without_tags": int(flags["no_tags"].sum()),
        "exact_duplicate_quote_rows_beyond_first": int(df.loc[usable, "quote"].duplicated().sum()),
        "normalized_duplicate_quote_rows_beyond_first": int(keys[usable].duplicated().sum()),
        "normalized_duplicate_quote_groups": int(keys[duplicated].nunique()),
        "quote_groups_with_conflicting_authors": len(conflicting_quotes),
        "suspected_encoding_rows": int(encoding.sum()), "rows_with_editorial_tags": int(attribution.sum()),
    })
    quality.rename("count").to_csv(output / "data_quality_summary.csv", index_label="metric")

    eligible = usable & named
    candidates = pd.DataFrame({"author_key": author_keys, "name": names, "quote_key": keys})
    profiles = candidates.loc[eligible].groupby("author_key").agg(
        author=("name", lambda variants: variants.value_counts().idxmax()),
        quote_rows=("quote_key", "size"), distinct_quotes=("quote_key", "nunique"),
    )
    review_free = candidates.loc[eligible & ~review].groupby("author_key")["quote_key"].nunique()
    profiles["review_free_distinct_quotes"] = review_free.reindex(profiles.index, fill_value=0)
    profiles = profiles.sort_values(["distinct_quotes", "author"], ascending=[False, True])
    profiles.to_csv(output / "quotes_per_author.csv", index=False)
    coverage = pd.DataFrame({
        "minimum_quotes": PROFILE_THRESHOLDS,
        "authors": [profiles["distinct_quotes"].ge(n).sum() for n in PROFILE_THRESHOLDS],
        "review_free_authors": [profiles["review_free_distinct_quotes"].ge(n).sum() for n in PROFILE_THRESHOLDS],
    })
    coverage["author_share"] = coverage["authors"] / max(len(profiles), 1)
    coverage["review_free_author_share"] = coverage["review_free_authors"] / max(len(profiles), 1)
    coverage.to_csv(output / "author_profile_coverage.csv", index=False, float_format="%.4f")

    lengths = pd.DataFrame({"word_tokens": words, "characters": quotes.str.len(),
                            "tags": tags.map(len), "screened_tags": screened_tags.map(len)}).loc[usable]
    lengths.describe().T.to_csv(output / "descriptive_statistics.csv", index_label="measure", float_format="%.2f")
    all_frequencies = tags[usable].explode().value_counts()
    rejected_tags = all_frequencies.index.to_series().str.contains(EDITORIAL_TAG)
    all_frequencies.rename("quote_count").to_frame().assign(editorial_flag=rejected_tags).to_csv(
        output / "tag_frequencies.csv", index_label="tag"
    )
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                         "font.size": 10, "axes.labelcolor": "#243347", "text.color": "#18283C"}):
        top_authors = profiles.set_index("author")["distinct_quotes"]
        plot_ranked(top_authors, "Top 20 authors by distinct usable quotes", "Number of distinct quotes",
                    output, "01_top_authors")
        plot_author_coverage(profiles["distinct_quotes"], coverage, output)
        plot_lengths(lengths, output)
        plot_tags(screened_tags[usable], all_frequencies.loc[~rejected_tags], output)

    five = coverage.loc[coverage["minimum_quotes"].eq(5)].iloc[0]
    singletons = int(profiles["distinct_quotes"].eq(1).sum())
    (output / "eda_notes.md").write_text(
        f"# English Quotes EDA\n\nThe input was {source}\n\n"
        "The [dataset card](https://huggingface.co/datasets/Abirate/english_quotes) describes a Goodreads "
        "collection and lists CC BY 4.0 for the dataset work. The sample reflects Goodreads selection and "
        "attribution practices and gives uneven coverage of authors.\n\n"
        f"Of {len(df):,} records, {usable.sum():,} contain at least one word token. Word counting uses "
        "Unicode letters and numbers, with internal apostrophes. Character counts include spaces and "
        "punctuation after trimming the edges. Corpus plots retain duplicate rows. Author counts use "
        "distinct quote keys per attributed author. Quote comparison keys normalize Unicode, common "
        "curly quotes, outer double quotes, case, and whitespace. Author keys normalize Unicode, case, "
        "whitespace, and trailing commas. Encoding markers are flagged for review.\n\n"
        "Tag plots count each tag at most once per quote. A heuristic flags attribution, paraphrase, "
        "and source tags. Screened tags can still include names or other non-thematic labels. The tag "
        "co-occurrence table counts distinct tag pairs per quote. Quote issue row numbers are one-based "
        "data positions in the input.\n\n"
        f"{singletons:,} of {len(profiles):,} authors have a single distinct quote. At a candidate "
        f"threshold of five quotes, {int(five['authors']):,} authors qualify and "
        f"{int(five['review_free_authors']):,} qualify after excluding rows with suspected encoding issues, "
        "editorial tags, or conflicting author attributions. These thresholds show the trade-off between "
        "coverage and support per author. A future clustering experiment can use quote text and use "
        "author and tag metadata to interpret the clusters.\n",
        encoding="utf-8",
    )
    print(quality.to_string())
    print(f"\nSaved English Quotes EDA to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Local JSONL or Arrow copy of the quotes dataset.")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Where to save the EDA outputs.")
    args = parser.parse_args()
    df = load_data(args.input)
    source = f"Hugging Face `{DATASET}`, revision `{REVISION}`, split `train`."
    if args.input:
        digest = hashlib.sha256(args.input.read_bytes()).hexdigest()
        source = f"`{args.input.name}` (SHA-256 `{digest}`)."
    run_eda(df, args.output_dir, source)


if __name__ == "__main__":
    main()
