"""NLP preprocessing: lowercase, tokenize, stem."""
import re
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()

def preprocess(text):
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return " ".join(stemmer.stem(t) for t in tokens)
