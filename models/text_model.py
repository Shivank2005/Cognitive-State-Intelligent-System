# models/text_model.py
import joblib
import os

class TextModel:
    def __init__(self, model_path="models/text_sentiment.pkl"):
        if os.path.exists(model_path):
            self.model = joblib.load(model_path)
        else:
            self.model = None

    def predict(self, text):
        if self.model is None:
            raise Exception("Model not trained.")

        prediction = self.model.predict([text])[0]
        prob = max(self.model.predict_proba([text])[0])

        return {
            "text_sentiment_score": int(prediction),
            "confidence": float(prob)
        }


