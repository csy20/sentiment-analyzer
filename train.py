import argparse
import pathlib
from typing import Tuple

import joblib
import pandas as pd
from sklearn import metrics
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from text_utils import clean_text


ROOT = pathlib.Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "sample_reviews.csv"
DEFAULT_MODEL_PATH = ROOT / "models" / "sentiment_model.joblib"


def load_dataset(path: pathlib.Path) -> Tuple[pd.Series, pd.Series]:
    df = pd.read_csv(path)
    if {"text", "label"} - set(df.columns):
        missing = ", ".join({"text", "label"} - set(df.columns))
        raise ValueError(f"Dataset must include columns 'text' and 'label'. Missing: {missing}")
    return df["text"], df["label"]


def build_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=clean_text,
                    max_features=5000,
                    ngram_range=(1, 2),
                    min_df=1,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def train_model(
    data_path: pathlib.Path,
    model_path: pathlib.Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> None:
    texts, labels = load_dataset(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    report = metrics.classification_report(y_test, predictions, digits=3)
    accuracy = metrics.accuracy_score(y_test, predictions)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)

    print("=== Evaluation ===")
    print(report)
    print(f"Accuracy: {accuracy:.3f}")
    print(f"Model saved to {model_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the sentiment analysis model.")
    parser.add_argument(
        "--data",
        type=pathlib.Path,
        default=DEFAULT_DATA,
        help=f"Path to CSV dataset (default: {DEFAULT_DATA})",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Where to write the trained model (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data to reserve for evaluation (default: 0.2)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for data splitting (default: 42)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_model(
        data_path=args.data,
        model_path=args.output,
        test_size=args.test_size,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
