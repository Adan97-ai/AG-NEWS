import joblib
from preprocess import preprocess

model = joblib.load("model.joblib")
while True:
    text = input("\nEnter news text (blank to quit): ").strip()
    if not text:
        break
    x = preprocess(text)
    probs = model.predict_proba([x])[0]
    print("Predicted:", model.predict([x])[0], f"({probs.max():.1%})")
