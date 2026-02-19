# models/cognitive_head.py

class CognitiveHead:
    def evaluate(self, fusion_output):
        score = fusion_output["fusion_score"]

        if score >= 0.5:
            state = "Positive"
        elif score <= -0.5:
            state = "Negative"
        else:
            state = "Neutral"

        confidence = min(abs(score), 1.0)

        return {
            "cognitive_state": state,
            "confidence": round(confidence, 2)
        }

