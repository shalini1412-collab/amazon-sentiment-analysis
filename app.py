
import streamlit as st
import pandas as pd

from sentiment_analysis import train_model, predict_sentiment

st.set_page_config(
    page_title="Amazon Review Sentiment Analyzer",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Amazon Product Review Sentiment Analyzer")
st.write("Analyze product reviews using Machine Learning.")

@st.cache_data
def load_data():
    return pd.read_csv("reviews.csv")

try:
    data = load_data()

    st.subheader("📊 Dataset Overview")
    col1, col2 = st.columns(2)

    col1.metric("Total Reviews", len(data))
    col2.metric("Sentiment Categories", data["sentiment"].nunique())

    with st.expander("View Review Dataset"):
        st.dataframe(data, use_container_width=True)

    model, accuracy, f1, report, train_count, test_count = train_model(data)

    st.subheader("🤖 Model Performance")

    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", f"{accuracy:.2%}")
    col2.metric("F1 Score", f"{f1:.2%}")
    col3.metric("Training Reviews", train_count)

    st.text("Classification Report")
    st.code(report)

    st.divider()

    st.subheader("🔍 Test a New Product Review")

    review = st.text_area(
        "Enter your product review:",
        placeholder="Example: This product is amazing and works perfectly!"
    )

    if st.button("Analyze Sentiment"):
        if review.strip():
            sentiment, confidence = predict_sentiment(model, review)

            if sentiment == "positive":
                st.success(f"Positive Review 😊 | Confidence: {confidence:.2%}")
            else:
                st.error(f"Negative Review 😞 | Confidence: {confidence:.2%}")
        else:
            st.warning("Please enter a review first.")

except FileNotFoundError:
    st.error("reviews.csv not found. Please add the dataset.")
except Exception as e:
    st.error(f"Error: {e}")
