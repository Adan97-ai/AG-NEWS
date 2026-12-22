import joblib, pandas as pd, streamlit as st
from preprocess import preprocess

st.title("News Category Classifier")
st.caption("World · Sports · Business · Sci/Tech")

model = st.cache_resource(joblib.load)("model.joblib")
text = st.text_area("Enter a news headline or article")

if st.button("Classify"):
    x = preprocess(text)
    if model.named_steps["tfidf"].transform([x]).nnz == 0:
        st.warning("No known words found. Please enter meaningful English text.")
    else:
        probs = model.predict_proba([x])[0]
        st.success(f"Predicted category: {model.classes_[probs.argmax()]} ({probs.max():.1%})")
        st.bar_chart(pd.Series(probs, index=model.classes_))
