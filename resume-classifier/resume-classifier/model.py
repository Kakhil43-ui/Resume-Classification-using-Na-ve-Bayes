"""Text cleaning, TF-IDF + Multinomial Naive Bayes training, evaluation and file reading."""
import io
import re

import numpy as np
import pandas as pd
from docx import Document
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def clean(text):
    """Lowercase and strip links, emails and symbols."""
    text = re.sub(r"http\S+|\S+@\S+", " ", str(text).lower())
    return re.sub(r"[^a-z+#./ ]", " ", text)


def train(df, alpha=0.5):
    """Train on 80% of the data and score on the held-out 20%."""
    df = df.dropna(subset=["resume", "category"]).drop_duplicates("resume")
    x_tr, x_te, y_tr, y_te = train_test_split(
        df.resume, df.category, test_size=0.2, stratify=df.category, random_state=42)
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean, stop_words="english", ngram_range=(1, 2))),
        ("nb", MultinomialNB(alpha=alpha)),
    ]).fit(x_tr, y_tr)
    pred = pipe.predict(x_te)
    labels = list(pipe.classes_)
    return pipe, {
        "accuracy": accuracy_score(y_te, pred),
        "report": pd.DataFrame(classification_report(y_te, pred, output_dict=True, zero_division=0)).T,
        "matrix": pd.DataFrame(confusion_matrix(y_te, pred, labels=labels), index=labels, columns=labels),
    }


def known_terms(pipe, text):
    """How many vocabulary terms the text contains (0 means nothing to judge)."""
    return pipe["tfidf"].transform([text]).nnz


def top_terms(pipe, text, category, n=8):
    """Terms in this text that favour `category` most over the other classes."""
    vec = pipe["tfidf"].transform([text])
    logp = pipe["nb"].feature_log_prob_
    i = list(pipe.classes_).index(category)
    lift = logp[i] - np.delete(logp, i, axis=0).mean(axis=0)
    score = vec.toarray()[0] * lift
    names = pipe["tfidf"].get_feature_names_out()
    return [names[j] for j in score.argsort()[::-1][:n] if score[j] > 0]


def read_file(name, data):
    """Extract text from PDF, DOCX or TXT bytes."""
    if name.lower().endswith(".pdf"):
        return " ".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
    if name.lower().endswith(".docx"):
        doc = Document(io.BytesIO(data))
        cells = [c.text for t in doc.tables for r in t.rows for c in r.cells]
        return " ".join([p.text for p in doc.paragraphs] + cells)
    return data.decode("utf-8", errors="ignore")
