from models.face_model import FaceModel
import time

face = FaceModel()

try:
    while True:
        face_out = face.predict()
        print("Face Output:", face_out)
        time.sleep(1)

except KeyboardInterrupt:
    face.release()
    print("Stopped.")
