import pandas as pd
import re
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# -------- TEXT CLEANING FUNCTION --------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text


# -------- LOAD DATA --------
df = pd.read_csv("IMDB Dataset.csv")

# Convert labels to numeric
df["sentiment"] = df["sentiment"].map({"positive": 1, "negative": 0})

# Clean text
df["review"] = df["review"].apply(clean_text)

# -------- TRAIN TEST SPLIT --------
X_train, X_test, y_train, y_test = train_test_split(
    df["review"],
    df["sentiment"],
    test_size=0.2,
    random_state=42
)

# -------- PIPELINE --------
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=10000,
        ngram_range=(1, 2),
        stop_words="english"
    )),
    ("model", LogisticRegression(max_iter=1000))
])

# -------- TRAIN --------
pipeline.fit(X_train, y_train)

# -------- EVALUATE --------
y_pred = pipeline.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -------- SAVE MODEL --------
joblib.dump(pipeline, "models/text_sentiment.pkl")

print("\nModel saved successfully.")
