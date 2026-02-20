from flask import Flask, render_template, request, jsonify

# Import your models
from models.face_model import FaceModel
from models.speech_model import SpeechModel
from models.text_model import TextModel
from models.fusion_model import FusionModel
from models.cognitive_head import CognitiveHead

face_model = FaceModel()
speech_model = SpeechModel()
text_model = TextModel()
fusion_model = FusionModel()
cognitive_head = CognitiveHead()


app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    text = request.form.get("text")
    stress = request.form.get("stress")

    face_file = request.files.get("face")
    audio_file = request.files.get("audio")

    if not text:
        return jsonify({"error": "No text provided"})

    # ---- Model Outputs ----
    text_output = text_model.predict(text)

    face_output = (
    face_model.predict(face_file)
    if face_file and face_file.filename != ""
    else None
    )
    speech_output = (
    speech_model.predict(audio_file)
    if audio_file and audio_file.filename != ""
    else None
    )
    stress_score = float(stress) if stress else 0.0

    # ---- Fusion ----
    fusion_output = fusion_model.fuse(
        face=face_output,
        speech=speech_output,
        text=text_output,
        physio={"stress_score": stress_score, "confidence": 1.0}
    )

    print("FACE FILE:", face_file)
    print("AUDIO FILE:", audio_file)

    # ---- Return directly (NO cognitive_head) ----
    return jsonify({
        "text": text_output,
        "face": face_output,
        "speech": speech_output,
        "stress": stress_score,
        "fusion": fusion_output
    })



if __name__ == "__main__":
    app.run(debug=True)
