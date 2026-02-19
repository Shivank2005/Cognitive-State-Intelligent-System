# models/physiological_model.py
import random

class PhysiologicalModel:
    def predict(self, eeg_data=None):
        stress_level = random.uniform(0, 1)

        return {
            "stress_score": stress_level,
            "confidence": 0.9
        }
