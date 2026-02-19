from models.face_model import FaceModel
from models.speech_model import SpeechModel
from models.text_model import TextModel
from models.physiological_model import PhysiologicalModel
from models.fusion_model import FusionModel
from models.cognitive_head import CognitiveHead
import threading
import time



# ---------- INITIALIZE MODELS ----------
face = FaceModel()
speech = SpeechModel()
text_model = TextModel()
physio = PhysiologicalModel()
fusion = FusionModel()
cognitive = CognitiveHead()

# ---------- GLOBALS ----------
speech_result = None

# ---------- SPEECH THREAD FUNCTION ----------
def capture_speech():
    global speech_result
    speech_result = speech.predict()
    print("🎤 Speech Output:", speech_result)

# Start speech thread
speech_thread = threading.Thread(target=capture_speech)
speech_thread.start()

# ---------- LIVE LOOP ----------
try:
    while True:
        # Face capture (live)
        face_out = face.predict()

        # Physiological input
        physio_out = physio.predict()

        # Speech → Text
        if speech_thread.is_alive():
            speech_text_out = None
        else:
            speech_text_out = None
            if speech_result:
                speech_text_out = text_model.predict(speech_result["speech_text"])

        # Direct text input (optional)
        user_text = None
        if not speech_text_out:
            user_text = input("Enter your text (optional): ")
        direct_text_out = text_model.predict(user_text) if user_text else None

        # Fusion
        fusion_out = fusion.fuse(
            face_out,
            speech_text_out,
            direct_text_out,
            physio_out
        )

        # Evaluate cognitive state
        final_state = cognitive.evaluate(fusion_out)

        # ---------- PRINT RESULTS ----------
        print("\n--- MODEL OUTPUTS ---")
        print("Face:", face_out)
        print("Speech:", speech_result)
        print("Text from speech:", speech_text_out)
        print("Direct Text:", direct_text_out)
        print("Physiological:", physio_out)
        print("\n--- FUSION OUTPUT ---")
        print(fusion_out)
        print("\n--- FINAL COGNITIVE STATE ---")
        print(final_state)

        time.sleep(0.5)  # small delay to reduce CPU usage

except KeyboardInterrupt:
    face.release()
    print("Stopped live inference.")



