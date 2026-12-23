"""
Train a phishing email classifier using TF-IDF text features and URL/keyword features.
Run: python train_model.py
"""
import re
import pickle
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "emails.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


class EmailURLFeatures(BaseEstimator, TransformerMixin):
    """Extract simple numeric indicators from email subject/body text."""
    URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
    IP_URL_RE = re.compile(r"https?://(?:\d{1,3}\.){3}\d{1,3}", re.IGNORECASE)
    KEYWORDS = [
        "urgent", "immediately", "verify", "suspend", "password",
        "prize", "winner", "claim", "bank", "payment", "click",
        "confirm", "limited time", "locked", "expires", "act now",
    ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        values = []
        for text in X:
            text = str(text).lower()
            urls = self.URL_RE.findall(text)
            suspicious_words = sum(text.count(word) for word in self.KEYWORDS)
            ip_urls = len(self.IP_URL_RE.findall(text))
            at_symbols = text.count("@")
            digits = sum(ch.isdigit() for ch in text)
            values.append([
                len(urls),
                ip_urls,
                suspicious_words,
                int("bit.ly" in text or "tinyurl" in text),
                int("https://" not in text and len(urls) > 0),
                at_symbols,
                digits,
                len(text),
            ])
        return values


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH).dropna(subset=["subject", "body", "label"])
    df["email_text"] = df["subject"].astype(str) + " " + df["body"].astype(str)
    df["label"] = df["label"].str.lower().str.strip()

    allowed = {"phishing", "safe"}
    if not set(df["label"].unique()).issubset(allowed):
        raise ValueError("Labels must be either 'phishing' or 'safe'.")

    X = df[["email_text"]]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    features = ColumnTransformer(
        transformers=[
            ("text", TfidfVectorizer(
                lowercase=True, stop_words="english",
                ngram_range=(1, 2), max_features=12000,
                sublinear_tf=True
            ), "email_text"),
            ("url_keywords", make_pipeline(
                EmailURLFeatures(),
                SimpleImputer(strategy="constant", fill_value=0),
                StandardScaler()
            ), "email_text"),
        ],
        remainder="drop",
    )

    model = Pipeline([
        ("features", features),
        ("classifier", LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=42
        )),
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(y_test, predictions, zero_division=0)
    print("\n===== MODEL EVALUATION =====")
    print(f"Accuracy: {accuracy:.2%}")
    print("\nClassification report:\n")
    print(report)

    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=["safe", "phishing"],
        display_labels=["Safe", "Phishing"], cmap="Blues",
        values_format="d", ax=ax
    )
    ax.set_title("Phishing Email Detection - Confusion Matrix")
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    with open(MODEL_DIR / "phishing_model.pkl", "wb") as file:
        pickle.dump(model, file)

    metrics = {
        "accuracy": float(accuracy),
        "classification_report": report,
        "test_samples": int(len(y_test)),
        "dataset_samples": int(len(df)),
        "note": "Metrics are from the included illustrative starter dataset; evaluate on a representative real-world dataset before relying on this model."
    }
    (REPORT_DIR / "metrics.json").write_text(
        __import__("json").dumps(metrics, indent=4), encoding="utf-8"
    )

    print(f"\nModel saved: {MODEL_DIR / 'phishing_model.pkl'}")
    print(f"Confusion matrix saved: {REPORT_DIR / 'confusion_matrix.png'}")
    print(f"Metrics saved: {REPORT_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()
