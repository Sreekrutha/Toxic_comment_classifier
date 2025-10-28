import pandas as pd
import numpy as np
import re
import shap
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import requests
import json
import streamlit as st

# Load Dataset
def load_data():
    df = pd.read_csv('toxic_comments.csv')
    return df

# Preprocessing Function
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

# Train Model
def train_model():
    df = load_data()
    df['processed_text'] = df['comment_text'].apply(preprocess_text)
    
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(df['processed_text'])
    y = df['toxicity_level']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))
    
    joblib.dump(model, 'toxic_model.pkl')
    joblib.dump(vectorizer, 'vectorizer.pkl')

    return model, vectorizer

# Load Model
def load_model():
    model = joblib.load('toxic_model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    return model, vectorizer

# Predict Toxicity
def predict_toxicity(text):
    model, vectorizer = load_model()
    text = preprocess_text(text)
    text_vectorized = vectorizer.transform([text])
    prediction = model.predict(text_vectorized)
    return prediction[0]

import shap

def explain_model():
    model, vectorizer = load_model()
    sample_text = ["You are so stupid and annoying!"]  # Example input
    sample_vectorized = vectorizer.transform(sample_text)

    explainer = shap.LinearExplainer(model, sample_vectorized, feature_perturbation="interventional")
    shap_values = explainer.shap_values(sample_vectorized)

    shap.initjs()
    shap.force_plot(explainer.expected_value, shap_values, feature_names=vectorizer.get_feature_names_out())


# Streamlit UI
def main():
    st.title("Toxic Comment Classifier")
    user_input = st.text_area("Enter a comment:")
    if st.button("Analyze"):
        result = predict_toxicity(user_input)
        st.write(f"Toxicity Level: {result}")
        explain_model()

if __name__ == "__main__":
    main()
