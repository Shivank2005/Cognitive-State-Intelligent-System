# train.py
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib

# Simple dataset
texts = [
    "I feel great",
    "This is amazing",
    "I am very happy",
    "I feel sad",
    "This is terrible",
    "I am stressed"
]

labels = [1, 1, 1, -1, -1, -1]

model = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", LogisticRegression())
])

model.fit(texts, labels)

joblib.dump(model, "models/text_sentiment.pkl")

print("Text model trained and saved.")
