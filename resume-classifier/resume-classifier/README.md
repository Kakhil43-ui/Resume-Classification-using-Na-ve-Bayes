# Resume Classification using Naive Bayes

## Overview
A local web app that sorts resumes into job categories with TF-IDF and Multinomial Naive Bayes.

## Features
- Classify pasted text or PDF, DOCX and TXT files
- Score per category, plus the words that drove the result
- Batch classification with CSV export and a "review" flag
- Accuracy, confusion matrix and per-class precision and recall
- Train on your own labelled CSV

## Tech Stack
Python 3.9+, Streamlit, scikit-learn, pandas, NumPy, Plotly, pypdf, python-docx

## Project Structure
    app.py              Streamlit interface
    model.py            Cleaning, training, evaluation, file reading
    generate_data.py    Synthetic dataset generator
    data/               resumes.csv (900 rows, 6 categories), sample_resume.txt
    requirements.txt

## Setup and Run
    python -m venv venv
    source venv/bin/activate        # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

## Limitations
- The bundled data is synthetic, so its accuracy does not reflect real-world performance.
- Every resume is assigned to one of the trained categories, even if none fits.
- Scores are not calibrated probabilities.
- Use it to help sort resumes, not to reject candidates without human review.
