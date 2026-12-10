# Amazon Product Review Sentiment Analysis

## Project Overview
A Machine Learning application that classifies Amazon product reviews as Positive or Negative using Natural Language Processing (NLP).

## Features
- Review text cleaning and preprocessing
- TF-IDF text vectorization
- Logistic Regression classification
- Training and testing dataset split
- Accuracy and F1-score evaluation
- Real-time sentiment prediction
- Interactive Streamlit web dashboard

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit

## Project Structure
```text
amazon-sentiment-analysis/
│
├── app.py
├── sentiment_analysis.py
├── reviews.csv
├── requirements.txt
└── README.md
```

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Machine Learning Workflow
1. Load product review dataset.
2. Clean and preprocess review text.
3. Convert text into numerical features using TF-IDF.
4. Split data into training and testing sets.
5. Train a Logistic Regression model.
6. Evaluate using Accuracy and F1-score.
7. Predict sentiment for new reviews.

## Dataset
A small sample dataset of positive and negative product reviews is included for demonstration.

## Internship Project
Codomax AI/ML Internship — Week 3