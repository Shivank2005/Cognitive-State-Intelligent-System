# models/speech_model.py

import speech_recognition as sr

class SpeechModel:
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()

    def predict(self):
        with self.microphone as source:
            print("🎤 Listening...")
            self.recognizer.adjust_for_ambient_noise(source)
            audio = self.recognizer.listen(source)

        try:
            text = self.recognizer.recognize_google(audio)
            print("You said:", text)

            return {
                "speech_text": text,
                "confidence": 0.8  # Google API does not return real confidence
            }

        except sr.UnknownValueError:
            print("Could not understand audio.")
            return None

        except sr.RequestError:
            print("Speech recognition service error.")
            return None
