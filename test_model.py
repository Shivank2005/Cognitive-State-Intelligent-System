import joblib
from sklearn.metrics import accuracy_score

# Load pipeline
model = joblib.load("models/text_sentiment.pkl")

# Test samples
X_test = [
    "I love this project",
    "This is amazing",
    "I hate this",
    "This is terrible"
]

# Expected labels
# 1 = positive
# 0 = negative
y_true = [1, 1, 0, 0]

# Predict directly (pipeline handles vectorization)
y_pred = model.predict(X_test)

print("Predictions:", y_pred)
print("Accuracy:", accuracy_score(y_true, y_pred))
