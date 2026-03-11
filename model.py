# model.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline

def train_models():
    """
    Train Naive Bayes and SVM models on complaints.csv
    Returns a dictionary of trained models
    """
    data = pd.read_csv("complaints.csv")  # Ensure this CSV has 'text' and 'category' columns

    # Check if 'text' column exists
    if "Text" not in data.columns or "Category" not in data.columns:
        raise ValueError("CSV must have 'Text' and 'Category' columns")

    X = data["Text"]
    y = data["Category"]

    # Train Naive Bayes model
    nb_model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("nb", MultinomialNB())
    ])
    nb_model.fit(X, y)

    # Train SVM model
    svm_model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("svm", LinearSVC())
    ])
    svm_model.fit(X, y)

    return {"Naive Bayes": nb_model, "SVM": svm_model}