"""Train the intent classifier and test it on unseen questions."""
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
from sklearn.pipeline import make_pipeline, make_union
from preprocess import preprocess

ROOT = Path(__file__).parent

def load(name):
    return json.loads((ROOT / "data" / name).read_text(encoding="utf-8"))

def main():
    intents = load("intents.json")["intents"]
    x = [p for i in intents for p in i["patterns"]]
    y = [i["tag"] for i in intents for _ in i["patterns"]]
    test = load("test.json")
    tx, ty = [t["text"] for t in test], [t["tag"] for t in test]

    basic = make_pipeline(TfidfVectorizer(), LogisticRegression(C=10, max_iter=2000))
    improved = make_pipeline(
        make_union(TfidfVectorizer(preprocessor=preprocess, ngram_range=(1, 2)),
                   TfidfVectorizer(preprocessor=preprocess, analyzer="char_wb", ngram_range=(2, 4))),
        LogisticRegression(C=10, max_iter=2000))

    lines = [f"Intents: {len(intents)}, training sentences: {len(x)}, test sentences: {len(tx)}"]
    for name, model in (("Basic (TF-IDF words)", basic), ("Improved (stemming + n-grams)", improved)):
        model.fit(x, y)
        lines.append(f"{name} accuracy: {accuracy_score(ty, model.predict(tx)):.3f}")

    pred = improved.predict(tx)
    lines.append("\nWrong predictions:")
    lines += [f"  '{a}' expected {b}, got {c}" for a, b, c in zip(tx, ty, pred) if b != c]
    text = "\n".join(lines)
    print(text)
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "accuracy.txt").write_text(text, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(11, 10))
    ConfusionMatrixDisplay.from_predictions(ty, pred, ax=ax, xticks_rotation=90, colorbar=False)
    plt.tight_layout()
    plt.savefig(ROOT / "outputs" / "confusion_matrix.png", dpi=110)

    (ROOT / "models").mkdir(exist_ok=True)
    joblib.dump(improved, ROOT / "models" / "chatbot.joblib")

if __name__ == "__main__":
    main()
