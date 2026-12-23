# Phishing Email Detection Model

A beginner-friendly machine-learning mini project using Scikit-learn. It classifies email subject/body text as **Phishing** or **Safe** using TF-IDF text features plus simple URL and suspicious-keyword indicators.

## Project features

- Loads labelled email examples from `data/emails.csv`.
- Extracts textual features using TF-IDF (unigrams and bigrams).
- Extracts simple URL/keyword indicators (URL count, IP-based URLs, urgency terms, short-link indicators, etc.).
- Trains a Logistic Regression classifier.
- Displays accuracy and a classification report.
- Generates a confusion matrix image.
- Provides an interactive script to classify a pasted email.

## Folder structure

```text
Phishing_Email_Detection/
├── data/
│   └── emails.csv
├── models/
│   └── .gitkeep
├── reports/
│   └── .gitkeep
├── train_model.py
├── predict_email.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup in VS Code

Use Python 3.10–3.13 if possible for the smoothest compatibility with common ML packages.

1. Extract the ZIP and open the `Phishing_Email_Detection` folder in VS Code.
2. Open **Terminal → New Terminal**.
3. (Recommended) Create and activate a virtual environment:

   **Windows PowerShell**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If activation is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that terminal and activate again.

4. Install dependencies:
   ```powershell
   python -m pip install -r requirements.txt
   ```

5. Train and evaluate:
   ```powershell
   python train_model.py
   ```

6. Test a sample email:
   ```powershell
   python predict_email.py
   ```

## Output files

After training:
- `models/phishing_model.pkl` — trained model.
- `reports/metrics.json` — accuracy and classification report.
- `reports/confusion_matrix.png` — confusion matrix visualization.

## Dataset note

The included `data/emails.csv` is a small, illustrative starter dataset created for demonstrating the workflow. It is **not** a large, independently collected benchmark dataset. Its evaluation score should not be presented as real-world performance. For a stronger project, replace or expand it with a properly licensed, representative public dataset containing diverse phishing and legitimate emails. Keep the same columns: `subject`, `body`, and `label` (`phishing` or `safe`). Avoid including personal or confidential email content.

## Important limitations

- A high score on a small or repetitive dataset does not mean the model will detect new phishing campaigns reliably.
- The model uses text and simple URL indicators; it does not visit links, inspect attachments, authenticate sender domains, or verify email headers.
- Treat predictions as decision support only. Never click a suspicious link just because the model says Safe.

## Responsible use

Use this project for defensive learning and email security awareness. Do not use it to collect or expose private email content.
