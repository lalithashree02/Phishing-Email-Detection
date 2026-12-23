"""
Predict whether an email appears to be phishing or safe.
Run after training: python predict_email.py
"""
import pickle
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "phishing_model.pkl"

def main():
    if not MODEL_PATH.exists():
        print("Model not found. First run: python train_model.py")
        return

    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)

    print("=" * 55)
    print("          PHISHING EMAIL DETECTION")
    print("=" * 55)
    subject = input("Enter email subject: ").strip()
    body = input("Paste email body: ").strip()

    sample = pd.DataFrame({
        "email_text": [subject + " " + body]
    })
    prediction = model.predict(sample)[0]
    probabilities = model.predict_proba(sample)[0]
    classes = list(model.classes_)
    confidence = float(probabilities[classes.index(prediction)])

    print("\nPrediction:", "PHISHING" if prediction == "phishing" else "SAFE")
    print(f"Model confidence: {confidence:.1%}")
    print("\nNote: This is a learning model, not a guarantee. Do not open suspicious links based only on this prediction.")

if __name__ == "__main__":
    main()
