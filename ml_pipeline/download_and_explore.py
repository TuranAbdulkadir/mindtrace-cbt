"""Download and explore the Shreevastava & Foltz (2021) Cognitive Distortions dataset.

Defaults to the `corpus` config of `masked-kunsiquat/shreevastava-cognitive-distortions`:
- `corpus` (2,530 rows, 10 human-annotated classes + No Distortion) -> pure Shreevastava et al.
- `default` (3,176 rows, 12 classes) adds 646 Claude-generated synthetic rows for BLAME and DISQUALIFYING_POSITIVE.

Using `corpus` by default prevents synthetic-artifact inflation in baseline metrics.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

DEFAULT_HF_REPO = "masked-kunsiquat/shreevastava-cognitive-distortions"
DATA_DIR = Path(__file__).resolve().parent / "data"


def load_from_hf(repo_id: str, config_name: str = "corpus") -> pd.DataFrame:
    """Load dataset splits from HuggingFace Hub and combine into a single DataFrame."""
    from datasets import load_dataset

    ds = load_dataset(repo_id, config_name) if config_name else load_dataset(repo_id)
    frames = []
    for split_name, split_ds in ds.items():
        df_split = split_ds.to_pandas()
        df_split["_source_split"] = split_name
        frames.append(df_split)
    return pd.concat(frames, ignore_index=True)


def normalize_distortions(val) -> list[str]:
    """Normalize distortion entries (list/ndarray/string) into a clean list of labels."""
    if val is None:
        return []
    if hasattr(val, "tolist"):
        val = val.tolist()
    if isinstance(val, list):
        return [str(x).strip() for x in val if str(x).strip()]
    s = str(val).strip()
    if not s or s in ("[]", "None", "nan"):
        return []
    if s.startswith("[") and s.endswith("]"):
        try:
            parsed = json.loads(s.replace("'", '"'))
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if str(x).strip()]
        except Exception:
            pass
    return [s]


def explore(df: pd.DataFrame, out_csv: Path, config_label: str) -> None:
    """Print dataset diagnostics: shape, duplicates, distortion counts, and NO_DISTORTION rate."""
    cols_lower = {c.lower(): c for c in df.columns}
    text_col = next((cols_lower[c] for c in ["text", "patient question", "question", "input"] if c in cols_lower), "")
    dist_col = next((cols_lower[c] for c in ["distortions", "dominant distortion", "distortion", "label"] if c in cols_lower), "")

    if not text_col or not dist_col:
        raise ValueError(f"Could not infer columns from: {list(df.columns)}")

    df = df.dropna(subset=[text_col]).copy()
    df["text"] = df[text_col].astype(str).str.strip()
    df["distortions_list"] = df[dist_col].apply(normalize_distortions)
    df["has_distortion"] = df["distortions_list"].apply(lambda x: len(x) > 0)

    print(f"\nConfig: '{config_label}' | Columns -> text: '{text_col}' | distortions: '{dist_col}'")
    print(f"Total rows: {len(df)}")
    dup_count = int(df.duplicated(subset=["text"]).sum())
    print(f"Exact duplicate texts: {dup_count}")

    no_dist_count = int((~df["has_distortion"]).sum())
    has_dist_count = int(df["has_distortion"].sum())
    print("\nBinary Gate Distribution:")
    print(f"  NO_DISTORTION (empty label list): {no_dist_count:>5} ({no_dist_count / len(df) * 100:5.1f}%)")
    print(f"  HAS_DISTORTION (>= 1 label):      {has_dist_count:>5} ({has_dist_count / len(df) * 100:5.1f}%)")

    label_counter: Counter[str] = Counter()
    for lst in df["distortions_list"]:
        for lbl in lst:
            label_counter[lbl] += 1

    print(f"\nIndividual Distortion Frequencies ({len(label_counter)} active classes):")
    for lbl, cnt in label_counter.most_common():
        print(f"  {lbl:<28} {cnt:>5}  ({cnt / len(df) * 100:5.1f}%)")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    export_df = pd.DataFrame({
        "text": df["text"],
        "has_distortion": df["has_distortion"].astype(int),
        "distortions_json": df["distortions_list"].apply(json.dumps),
        "primary_label": df["distortions_list"].apply(lambda x: x[0] if x else "NO_DISTORTION"),
    })
    export_df.to_csv(out_csv, index=False, encoding="utf-8")
    print(f"\nSaved normalized dataset to: {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & explore CBT cognitive distortion dataset.")
    parser.add_argument("--dataset", type=str, default=DEFAULT_HF_REPO, help="HuggingFace dataset repo ID.")
    parser.add_argument("--config", type=str, default="corpus", help="HF config ('corpus' for human-only 10 classes, 'default' for 12 classes with synthetic rows).")
    parser.add_argument("--local-csv", type=str, default="", help="Optional local CSV path.")
    args = parser.parse_args()

    out_csv = DATA_DIR / "cognitive_distortions_raw.csv"
    if args.local_csv:
        explore(pd.read_csv(args.local_csv), out_csv, "local_csv")
        return

    df = load_from_hf(args.dataset, args.config)
    explore(df, out_csv, f"{args.dataset}:{args.config}")


if __name__ == "__main__":
    main()
