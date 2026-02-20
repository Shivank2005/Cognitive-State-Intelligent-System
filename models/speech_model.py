import speech_recognition as sr

class SpeechModel:
    def __init__(self):
        self.recognizer = sr.Recognizer()

    def predict(self):
        try:
            with sr.Microphone() as source:
                print("🎤 Listening...")
                self.recognizer.adjust_for_ambient_noise(source)
                audio = self.recognizer.listen(source)

            text = self.recognizer.recognize_google(audio)
            print("You said:", text)

            return {
                "speech_text": text,
                "speech_score": 0,  # placeholder for fusion
                "confidence": 0.8
            }

        except sr.UnknownValueError:
            print("Could not understand audio.")
            return None

        except sr.RequestError:
            print("Speech recognition service error.")
            return None
