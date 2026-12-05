import json
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from src.preprocessing import load_and_prepare_data


def train_and_evaluate_baselines(csv_path="data/combined_sms_spam_ham.csv", output_dir="outputs"):
    os.makedirs(output_dir, exist_ok=True)
    df = load_and_prepare_data(csv_path)

    x_train, x_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label"],
        test_size=0.2,
        random_state=42,
        stratify=df["label"],
    )

    models = {
        "Naive Bayes (TF-IDF)": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Support Vector Machine (SVM)": LinearSVC(random_state=42),
    }

    results = []

    for name, clf in models.items():
        pipe = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=5000)),
            ("clf", clf),
        ])
        pipe.fit(x_train, y_train)
        preds = pipe.predict(x_test)

        acc = accuracy_score(y_test, preds)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, preds, average="binary")

        results.append({
            "model": name,
            "accuracy": round(float(acc * 100), 2),
            "precision": round(float(prec * 100), 2),
            "recall": round(float(rec * 100), 2),
            "f1_score": round(float(f1 * 100), 2),
            "test_samples": int(len(y_test)),
        })

    with open(os.path.join(output_dir, "baseline_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    train_and_evaluate_baselines()