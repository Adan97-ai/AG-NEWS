import re, string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    nltk.download(pkg, quiet=True)

STOP = set(stopwords.words("english"))
LEMMA = WordNetLemmatizer()

def clean(text):
    text = text.lower()                                        # lowercasing
    text = re.sub(r"https?://\S+|www\.\S+|<.*?>", " ", text)   # URLs, HTML
    text = re.sub(f"[{re.escape(string.punctuation)}]", " ", text)  # punctuation
    text = re.sub(r"[^a-z\s]", " ", text)                      # digits, symbols
    return re.sub(r"\s+", " ", text).strip()

def tokens(text):
    return [LEMMA.lemmatize(w) for w in word_tokenize(clean(text))
            if w not in STOP and len(w) > 1]

def preprocess(text):
    return " ".join(tokens(text))
