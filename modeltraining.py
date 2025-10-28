import pandas as pd
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
def load_data():
    df = pd.read_csv('toxic_comments.csv')  # Ensure you have this dataset
    return df

# Preprocessing function
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

# Train and save model
def train_and_save_model():
    df = load_data()
    df['processed_text'] = df['comment_text'].apply(preprocess_text)
    
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(df['processed_text'])
    y = df['toxicity_level']  # Ensure 'toxicity_level' is a column in your dataset
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = LogisticRegression()
    model.fit(X_train, y_train)
    
    # Save model and vectorizer
    joblib.dump(model, 'toxic_model.pkl')
    joblib.dump(vectorizer, 'vectorizer.pkl')

    print("Model training complete! 'toxic_model.pkl' and 'vectorizer.pkl' saved.")

# Run training
train_and_save_model()
