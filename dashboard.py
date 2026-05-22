import streamlit as st
import pandas as pd
import pickle
import joblib 
import plotly.express as px

# Load trained model
model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")


# Load dataset
df = pd.read_csv("data/cleaned_feedback.csv")

# Page title
st.title("Customer Feedback Sentiment Dashboard")
st.write("Real-time sentiment analysis system")


# Real-time prediction section
st.header("Real-Time Sentiment Prediction")
user_input = st.text_area("Enter customer feedback:")

if st.button("Analyze Sentiment"):

    if user_input.strip() != "":

        # Transform input
        transformed_text = vectorizer.transform([user_input])

        # Predict sentiment
        prediction = model.predict(transformed_text)[0]

        st.success(f"Predicted Sentiment: {prediction}")

