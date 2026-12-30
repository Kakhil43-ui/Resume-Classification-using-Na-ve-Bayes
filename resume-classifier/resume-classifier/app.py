"""
Resume Classification using Naive Bayes (Streamlit)
Trains TF-IDF + Multinomial Naive Bayes on labelled resumes, then classifies pasted text
or uploaded PDF/DOCX/TXT files and shows how well the model did on held-out data.
Run: streamlit run app.py
"""
import pandas as pd
import plotly.express as px
import streamlit as st

import generate_data as gen
import model as m

st.set_page_config(page_title="Resume Classifier", page_icon="📄", layout="wide")
CSV = gen.DATA / "resumes.csv"
if not CSV.exists():
    gen.build()


@st.cache_resource
def fit(df, alpha):
    return m.train(df, alpha)


st.title("Resume classifier")
with st.sidebar:
    own = st.file_uploader("Train on your own CSV (resume, category)", type="csv")
    alpha = st.slider("Naive Bayes smoothing (alpha)", 0.05, 2.0, 0.5)
    threshold = st.slider("Flag for review below (%)", 30, 95, 60)
try:
    df = pd.read_csv(own or CSV)
    pipe, scores = fit(df, alpha)
except (ValueError, KeyError, AttributeError):
    st.error("Training failed. The CSV needs columns resume and category, "
             "with at least two categories and several resumes in each.")
    st.stop()

one, many, perf = st.tabs(["Classify a resume", "Classify many", "Model performance"])

with one:
    up = st.file_uploader("Upload a resume", type=["pdf", "docx", "txt"])
    text = st.text_area("Or paste resume text", (gen.DATA / "sample_resume.txt").read_text(), height=160)
    if up:
        try:
            text = m.read_file(up.name, up.getvalue())
        except Exception:
            st.error("Could not read that file. Try another file or paste the text.")
            text = ""
    if not m.known_terms(pipe, text):
        st.info("No recognisable terms. Paste more text; scanned image PDFs have none to read.")
    else:
        probs = pd.Series(pipe.predict_proba([text])[0], index=pipe.classes_).sort_values()
        best, conf = probs.index[-1], probs.iloc[-1] * 100
        st.subheader(f"{best} ({conf:.1f}% model score)")
        if conf < threshold:
            st.warning("Low score. Have a person review this resume.")
        st.plotly_chart(px.bar(x=probs.values * 100, y=probs.index, orientation="h",
                               labels={"x": "Score (%)", "y": ""}))
        st.write("**Words that pushed toward this category:** "
                 + (", ".join(m.top_terms(pipe, text, best)) or "none stand out"))

with many:
    files = st.file_uploader("Upload several resumes", type=["pdf", "docx", "txt"],
                             accept_multiple_files=True)
    rows = []
    for f in files or []:
        try:
            t = m.read_file(f.name, f.getvalue())
            if not m.known_terms(pipe, t):
                raise ValueError
            p = pipe.predict_proba([t])[0]
            rows.append((f.name, pipe.classes_[p.argmax()], round(p.max() * 100, 1),
                         "Review" if p.max() * 100 < threshold else "OK"))
        except Exception:
            rows.append((f.name, "Unreadable", 0.0, "Review"))
    if rows:
        out = pd.DataFrame(rows, columns=["file", "category", "score_%", "status"])
        st.dataframe(out, hide_index=True)
        st.download_button("Download results", out.to_csv(index=False), "results.csv")

with perf:
    st.metric("Accuracy on held-out resumes", f"{scores['accuracy']:.1%}")
    if not own:
        st.caption("Measured on synthetic data. Real resumes will likely score lower.")
    st.plotly_chart(px.imshow(scores["matrix"], text_auto=True, color_continuous_scale="Teal",
                              labels=dict(x="Predicted", y="Actual")))
    st.dataframe(scores["report"].round(3))
