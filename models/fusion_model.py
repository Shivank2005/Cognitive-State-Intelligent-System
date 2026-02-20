class FusionModel:
    def __init__(self):
        self.base_weights = {
            "face": 0.3,
            "speech": 0.2,
            "text": 0.3,
            "physio": 0.2
        }

    def fuse(self, face=None, speech=None, text=None, physio=None):

        inputs = {
            "face": face,
            "speech": speech,
            "text": text,
            "physio": physio
        }

        available = {k: v for k, v in inputs.items() if v is not None}

        if not available:
            raise ValueError("At least one modality input is required.")

        dynamic_weights = {}
        total_weight = 0

        for key, value in available.items():
            confidence = value.get("confidence", 1.0)
            weight = self.base_weights[key] * confidence
            dynamic_weights[key] = weight
            total_weight += weight

        if total_weight == 0:
            return {"fusion_score": 0, "cognitive_state": "Unknown"}

        fusion_score = 0

        for key, value in available.items():
            normalized_weight = dynamic_weights[key] / total_weight

            if key == "face":
                fusion_score += normalized_weight * value["face_score"]

            elif key == "speech":
                fusion_score += normalized_weight * value["speech_score"]

            elif key == "text":
                fusion_score += normalized_weight * value["text_sentiment_score"]

            elif key == "physio":
                fusion_score -= normalized_weight * value["stress_score"]

        # Cognitive state interpretation
        if fusion_score > 0.4:
            state = "Positive / Engaged"
        elif fusion_score < -0.4:
            state = "Negative / Distressed"
        else:
            state = "Neutral / Stable"

        return {
            "fusion_score": fusion_score,
            "cognitive_state": state
        }
