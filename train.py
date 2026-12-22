import joblib, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             ConfusionMatrixDisplay)
from preprocess import preprocess

BASE = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/"
NAMES = {1: "World", 2: "Sports", 3: "Business", 4: "Sci/Tech"}

def load(file, n=None):
    df = pd.read_csv(BASE + file, names=["label", "title", "desc"])
    if n:
        df = df.sample(n, random_state=42)
    X = (df.title + " " + df.desc).apply(preprocess)
    return X, df.label.map(NAMES)

X_train, y_train = load("train.csv", 30000)
X_test, y_test = load("test.csv")

models = {"Naive Bayes": MultinomialNB(),
          "Logistic Regression": LogisticRegression(max_iter=1000),
          "Linear SVM": LinearSVC()}
results = {}
for name, clf in models.items():
    pipe = Pipeline([("tfidf", TfidfVectorizer(max_features=30000, ngram_range=(1, 2))),
                     ("clf", clf)]).fit(X_train, y_train)
    pred = pipe.predict(X_test)
    results[name] = (f1_score(y_test, pred, average="macro"), pipe, pred)
    print(f"{name:<22} accuracy={accuracy_score(y_test, pred):.4f} macro-F1={results[name][0]:.4f}")

# Logistic Regression is deployed because it also gives class probabilities
_, model, pred = results["Logistic Regression"]
print("\nClassification report (Logistic Regression)\n")
print(classification_report(y_test, pred, digits=3))
ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150)
joblib.dump(model, "model.joblib")
print("Saved model.joblib and confusion_matrix.png")
