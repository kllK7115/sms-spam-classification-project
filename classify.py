"""Evaluate two spam classifiers after fitting all text features on training only."""

import argparse
import csv
import json
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


def vectorizers(training, use_words):
    options = {}
    if not use_words:
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.normalizers import Lowercase, NFKC, Sequence
        from tokenizers.pre_tokenizers import Whitespace
        from tokenizers.trainers import BpeTrainer

        tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
        tokenizer.normalizer = Sequence([NFKC(), Lowercase()])
        tokenizer.pre_tokenizer = Whitespace()
        tokenizer.train_from_iterator(training, BpeTrainer(
            vocab_size=1000, min_frequency=2, special_tokens=["[UNK]"], show_progress=False
        ))
        options = {"analyzer": lambda text: tokenizer.encode(text).tokens,
                   "vocabulary": tokenizer.get_vocab()}
    return (
        CountVectorizer(**options), CountVectorizer(binary=True, **options),
        TfidfVectorizer(**options),
    )


def metrics(labels, predictions):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", pos_label="spam", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=["ham", "spam"]).ravel()
    return {"accuracy": accuracy_score(labels, predictions), "spam_precision": precision,
            "spam_recall": recall, "spam_f1": f1,
            "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}}


def run(messages, labels, use_words):
    x_train, x_temp, y_train, y_temp = train_test_split(
        messages, labels, test_size=.30, random_state=42, stratify=labels
    )
    x_dev, x_test, y_dev, y_test = train_test_split(
        x_temp, y_temp, test_size=.50, random_state=42, stratify=y_temp
    )
    counts, binary, tfidf = vectorizers(x_train, use_words)
    binary_train = binary.fit_transform(x_train)
    configs = (
        ("naive_bayes", MultinomialNB(alpha=1.0), counts),
        ("logistic_regression", LogisticRegression(max_iter=1000, random_state=42), tfidf),
    )
    development = {}
    for name, model, vectorizer in configs:
        model.fit(vectorizer.fit_transform(x_train), y_train)
        development[name] = metrics(y_dev, model.predict(vectorizer.transform(x_dev)))
    name, model, vectorizer = max(configs, key=lambda config: development[config[0]]["spam_f1"])
    return {
        "tokenizer": "word" if use_words else "bpe",
        "split_sizes": {"train": len(y_train), "development": len(y_dev), "test": len(y_test)},
        "training_feature_counts": {"count": len(counts.vocabulary_),
                                    "binary": binary_train.shape[1],
                                    "tfidf": len(tfidf.vocabulary_)},
        "development": development,
        "selected": name,
        "test": metrics(y_test, model.predict(vectorizer.transform(x_test))),
    }


def read_sms(path):
    messages, labels = [], []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for label, text in csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE):
            if label not in {"ham", "spam"} or not text.strip():
                raise ValueError("Expected nonempty TSV rows with label ham or spam")
            messages.append(text)
            labels.append(label)
    return messages, labels


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--word-baseline", action="store_true", help="skip external BPE tokenizer")
    parser.add_argument("--output", type=Path, default=Path("results/rerun.json"))
    args = parser.parse_args()
    result = run(*read_sms(args.dataset), args.word_baseline)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
