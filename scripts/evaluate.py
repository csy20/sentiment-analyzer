import argparse
import pathlib
import sys

import joblib
import pandas as pd
from sklearn import metrics


ROOT = pathlib.Path(__file__).resolve().parents[1]

# Ensure project root is importable when running as a script.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import text_utils  # noqa: F401 ensures module available for joblib unpickling
DEFAULT_DATA = ROOT / "data" / "sample_reviews.csv"
DEFAULT_MODEL_PATH = ROOT / "models" / "sentiment_model.joblib"


def load_dataset(path: pathlib.Path):
    df = pd.read_csv(path)
    if {"text", "label"} - set(df.columns):
        missing = ", ".join({"text", "label"} - set(df.columns))
        raise ValueError(f"Dataset must include columns 'text' and 'label'. Missing: {missing}")
    return df["text"], df["label"]


def evaluate(model_path: pathlib.Path, data_path: pathlib.Path) -> None:
    pipeline = joblib.load(model_path)
    texts, labels = load_dataset(data_path)
    predictions = pipeline.predict(texts)

    report = metrics.classification_report(labels, predictions, digits=3)
    print("=== Evaluation on full dataset ===")
    print(report)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained sentiment model on a dataset.")
    parser.add_argument(
        "--model",
        type=pathlib.Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to trained model (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        default=DEFAULT_DATA,
        help=f"Dataset for evaluation (default: {DEFAULT_DATA})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate(model_path=args.model, data_path=args.data)


if __name__ == "__main__":
    main()
