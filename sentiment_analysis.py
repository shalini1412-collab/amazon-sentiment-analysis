
import re
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.pipeline import Pipeline


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def train_model(data):
    data = data.dropna(subset=["review", "sentiment"]).copy()
    data["review"] = data["review"].apply(clean_text)
    data["sentiment"] = data["sentiment"].str.lower().str.strip()

    data = data[data["sentiment"].isin(["positive", "negative"])]

    if data["sentiment"].nunique() < 2:
        raise ValueError("Dataset must contain positive and negative reviews.")

    if data["sentiment"].value_counts().min() < 2:
        raise ValueError("At least two reviews per sentiment are required.")

    X = data["review"]
    y = data["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, pos_label="positive")

    return model, accuracy, f1, classification_report(
        y_test, predictions, zero_division=0
    ), len(X_train), len(X_test)


def predict_sentiment(model, review):
    cleaned_review = clean_text(review)
    prediction = model.predict([cleaned_review])[0]
    probability = model.predict_proba([cleaned_review]).max()

    return prediction, probability
