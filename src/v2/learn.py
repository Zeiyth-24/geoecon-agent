"""Fit a compact lexical classifier from the existing train split only."""
import json
import tempfile
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from .corpus import DATA, HOME
from .local import CATEGORIES

TRAIN = DATA / "lora/train.jsonl"
MODEL = HOME / "wto-word-v1.joblib"


def train():
    rows = {}
    for raw in TRAIN.read_text().splitlines():
        item = json.loads(raw)
        user, = [m["content"] for m in item["messages"] if m["role"] == "user"]
        body = " ".join(user.split("Excerpt:\n", 1)[1].casefold().split())
        rows.setdefault(body, set()).add(item["label"])
    examples = [(text, next(iter(labels))) for text, labels in rows.items() if len(labels) == 1 and text]
    x, y = zip(*examples)
    if set(y) != set(CATEGORIES):
        raise ValueError("Kategori training tidak lengkap")
    clf = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True),
                        LinearSVC(dual=True, random_state=42))
    clf.fit(x,y)
    HOME.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        staged = Path(tmp) / MODEL.name
        joblib.dump(clf, staged, compress=3)
        staged.replace(MODEL)
    return len(x)


if __name__ == "__main__":
    print("Trained on",train(),"unique examples")
