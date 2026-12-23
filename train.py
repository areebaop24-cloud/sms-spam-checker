"""Train and test an SMS spam checker, then save it as model.json for the web page.

Data: UCI SMS Spam Collection, 5,574 real messages labelled spam or ham (ham = normal).
"""
import csv
import json

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from tokens import tokens


def read(path):
    return pd.read_csv(path, sep="\t", names=["label", "text"], quoting=csv.QUOTE_NONE)


# 1. Load the messages. Remove repeats, so the same message
#    cannot be in both the training part and the test part.
raw = read("data/sms.tsv")
data = raw.drop_duplicates("text")
is_spam = (data["label"] == "spam").astype(int)
print(f"{len(raw):,} messages, {len(data):,} after removing repeats, {is_spam.sum()} are spam")

# 2. Keep 20% of the messages for the final test.
X_train, X_test, y_train, y_test = train_test_split(
    data["text"], is_spam, test_size=0.2, stratify=is_spam, random_state=42)

# 3. Compare four models, using only the training part (5-fold cross-validation).
#    F1 is used because only 13% of messages are spam. A model that always
#    says "not spam" gets 87% accuracy but catches nothing.
def build(model):
    words = TfidfVectorizer(tokenizer=tokens, token_pattern=None, ngram_range=(1, 2),
                            max_features=1500, sublinear_tf=True)
    return make_pipeline(words, model)

models = {
    "Always say not spam": DummyClassifier(strategy="most_frequent"),
    "Naive Bayes": MultinomialNB(alpha=0.1),
    "Linear SVM": LinearSVC(),
    "Logistic regression": LogisticRegression(C=30, class_weight="balanced", max_iter=2000),
}
scores = {name: float(cross_val_score(build(m), X_train, y_train, cv=5, scoring="f1").mean())
          for name, m in models.items()}
for name, score in scores.items():
    print(f"  {name:<22} F1 {score:.3f}")

# 4. Test the chosen model once on the 20% it has never seen.
#    Logistic regression gives every word a weight, so each answer can be explained.
final = build(models["Logistic regression"]).fit(X_train, y_train)
guess = final.predict(X_test)
(ok, false_alarm), (missed, caught) = confusion_matrix(y_test, guess).tolist()
test = {"accuracy": float(accuracy_score(y_test, guess)), "precision": float(precision_score(y_test, guess)),
        "recall": float(recall_score(y_test, guess)), "f1": float(f1_score(y_test, guess)),
        "ok": ok, "false_alarm": false_alarm, "missed": missed, "caught": caught}
print("Test:", {k: round(v, 3) for k, v in test.items()})

# 5. A harder test: 20 messages in today's style, written for this project.
new = read("data/new_messages.tsv")
new["score"] = final.predict_proba(new["text"])[:, 1]
new["right"] = (new["score"] >= 0.5) == (new["label"] == "spam")
print(new.groupby("label")["right"].agg(["sum", "count"]))
print(new[["label", "score", "right", "text"]].round(2).to_string())

# 6. Save everything the web page needs.
words, model = final[0], final[1]
names = words.get_feature_names_out()
json.dump({
    "bias": round(float(model.intercept_[0]), 4),
    "words": {w: [round(float(i), 4), round(float(c), 4)] for w, i, c in zip(names, words.idf_, model.coef_[0])},
    "scores": scores, "test": test,
    "new": [{"label": r.label, "text": r.text, "right": bool(r.right)} for r in new.itertuples()],
    "counts": {"raw": len(raw), "unique": len(data), "spam": int(is_spam.sum()), "test": len(y_test)},
}, open("model.json", "w", encoding="utf-8"), ensure_ascii=False)
json.dump([{"text": t, "score": float(s)} for t, s in zip(X_test, final.predict_proba(X_test)[:, 1])],
          open("data/python_scores.json", "w", encoding="utf-8"), ensure_ascii=False)
order = model.coef_[0].argsort()
print("Most spam:", [names[i] for i in order[::-1][:16]]); print("Most normal:", [names[i] for i in order[:16]])
