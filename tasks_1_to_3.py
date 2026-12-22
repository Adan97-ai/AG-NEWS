import pandas as pd
import spacy
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from preprocess import clean, tokens, preprocess, STOP

SAMPLE = ("Apple Inc. announced on Monday that CEO Tim Cook will visit India in March. "
          "The company plans to invest $1 billion in new stores! "
          "Visit https://apple.com for more.")

text = input("Enter text (press Enter for sample): ").strip() or SAMPLE

print("\n=== TASK 1: PREPROCESSING ===")
print("Original:", text)
print("Lowercased:", text.lower())
cleaned = clean(text)
print("Regex + punctuation removal:", cleaned)
toks = word_tokenize(cleaned)
print("Tokens:", toks)
print("Without stop words:", [t for t in toks if t not in STOP])
print("Lemmatized:", tokens(text))

print("\n=== TASK 2: BoW AND TF-IDF ===")
docs = [preprocess(s) for s in text.split(". ") if preprocess(s)]
for name, vec in [("Bag of Words", CountVectorizer()), ("TF-IDF", TfidfVectorizer())]:
    X = vec.fit_transform(docs)
    df = pd.DataFrame(X.toarray(), columns=vec.get_feature_names_out())
    print(f"\n{name}: shape {X.shape} (sentences x vocabulary)")
    print(df.round(3).T.to_string())

print("\n=== TASK 3: POS TAGGING AND NER ===")
nlp = spacy.load("en_core_web_sm")
doc = nlp(text)   # original text: capitals and punctuation help the tagger
print(f"\n{'Token':<20}{'POS':<8}{'Tag':<8}Meaning")
for t in doc:
    print(f"{t.text:<20}{t.pos_:<8}{t.tag_:<8}{spacy.explain(t.tag_)}")
print(f"\n{'Entity':<20}{'Label':<10}Meaning")
for e in doc.ents:
    print(f"{e.text:<20}{e.label_:<10}{spacy.explain(e.label_)}")
