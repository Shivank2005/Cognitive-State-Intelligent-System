# models/face_model.py
from deepface import DeepFace
import cv2
import numpy as np

class FaceModel:
    def __init__(self):
        self.cap = None  # Only open webcam when needed

    def _open_camera(self):
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)

    def predict(self, image=None):
        """
        image: PIL.Image, numpy array, or None (webcam capture)
        """
        if image is not None:
            # Convert PIL Image to numpy array for DeepFace
            if hasattr(image, 'convert'):
                frame = cv2.cvtColor(np.array(image.convert('RGB')), cv2.COLOR_RGB2BGR)
            else:
                frame = image
        else:
            # Capture from webcam
            self._open_camera()
            ret, frame = self.cap.read()
            if not ret:
                return None

        try:
            result = DeepFace.analyze(frame, actions=['emotion'], detector_backend='opencv', enforce_detection=False)
            emotion = result[0]['dominant_emotion']
            confidence = float(result[0]['emotion'][emotion]) / 100

            # Map emotion to score
            score_map = {"happy": 1, "neutral": 0, "sad": -1, "angry": -2, "fear": -1}
            return {
                "face_emotion": emotion,
                "face_score": score_map.get(emotion, 0),
                "confidence": confidence
            }
        except:
            return None

    def release(self):
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
