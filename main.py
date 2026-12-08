# Face recognition lock
# pip install opencv-python numpy

import os
import time
import ctypes
import hashlib
import urllib.request

import cv2
import numpy as np

# folder where the models and my face data are saved
FOLDER = "face_data"
os.makedirs(FOLDER, exist_ok=True)

URL = "https://github.com/opencv/opencv_zoo/raw/main/models/"
DETECTOR_FILE = FOLDER + "/yunet.onnx"
RECOGNIZER_FILE = FOLDER + "/sface.onnx"
FACE_FILE = FOLDER + "/my_face.npy"
PIN_FILE = FOLDER + "/pin.txt"

THRESHOLD = 0.40   # higher = stricter matching
SAMPLES = 25       # how many pictures of my face to save


def download_models():
    # models are only downloaded the first time
    if not os.path.exists(DETECTOR_FILE):
        print("Downloading face detector...")
        urllib.request.urlretrieve(
            URL + "face_detection_yunet/face_detection_yunet_2023mar.onnx", DETECTOR_FILE)
    if not os.path.exists(RECOGNIZER_FILE):
        print("Downloading face recognizer (about 37 MB)...")
        urllib.request.urlretrieve(
            URL + "face_recognition_sface/face_recognition_sface_2021dec.onnx", RECOGNIZER_FILE)


download_models()
detector = cv2.FaceDetectorYN.create(DETECTOR_FILE, "", (320, 320), 0.85, 0.3, 5000)
recognizer = cv2.FaceRecognizerSF.create(RECOGNIZER_FILE, "")


def get_faces(frame):
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)
    if faces is None:
        return []
    return list(faces)


def get_features(frame, face):
    # crop + align the face, then turn it into 128 numbers
    aligned = recognizer.alignCrop(frame, face)
    return recognizer.feature(aligned).flatten()


def compare(my_faces, features):
    # cosine similarity: closer to 1 means more similar
    a = my_faces / np.linalg.norm(my_faces, axis=1, keepdims=True)
    b = features / np.linalg.norm(features)
    scores = np.sort(a @ b)
    return scores[-3:].mean()   # average of the 3 best matches


def draw_box(frame, face, color):
    x, y, w, h = [int(i) for i in face[:4]]
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)


def open_camera():
    cam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cam.isOpened():
        print("Camera not working")
        quit()
    return cam


def hash_pin(pin):
    return hashlib.sha256(pin.encode()).hexdigest()


def enroll():
    cam = open_camera()
    saved = []
    last_time = 0
    print("Look at the camera and move your head a little")

    while len(saved) < SAMPLES:
        ok, frame = cam.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        faces = get_faces(frame)

        # only save when exactly one face is visible
        if len(faces) == 1:
            draw_box(frame, faces[0], (0, 255, 0))
            if time.time() - last_time > 0.35:
                saved.append(get_features(frame, faces[0]))
                last_time = time.time()

        cv2.putText(frame, str(len(saved)) + "/" + str(SAMPLES), (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Enroll", frame)
        if cv2.waitKey(1) == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()

    if len(saved) == SAMPLES:
        np.save(FACE_FILE, np.array(saved))
        pin = input("Choose a backup PIN (numbers): ")
        with open(PIN_FILE, "w") as f:
            f.write(hash_pin(pin))   # saving the hash, not the real PIN
        print("Saved!")


def lock_screen():
    if not os.path.exists(FACE_FILE):
        print("Enroll your face first")
        return
    my_faces = np.load(FACE_FILE)
    saved_pin = open(PIN_FILE).read()

    cam = open_camera()
    cv2.namedWindow("LOCKED", cv2.WINDOW_NORMAL)
    cv2.setWindowProperty("LOCKED", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    matches = 0     # how many frames in a row matched me
    pin = ""
    unlocked = False

    while not unlocked:
        ok, frame = cam.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        faces = get_faces(frame)

        if len(faces) > 0:
            score = compare(my_faces, get_features(frame, faces[0]))
            if score >= THRESHOLD:
                matches += 1
                draw_box(frame, faces[0], (0, 255, 0))
            else:
                matches = 0
                draw_box(frame, faces[0], (0, 0, 255))
        else:
            matches = 0

        # need several frames in a row so one lucky frame can't unlock it
        if matches >= 6:
            unlocked = True

        frame = (frame * 0.4).astype(np.uint8)
        cv2.putText(frame, "LOCKED", (50, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        cv2.putText(frame, "Look at the camera or type PIN + ENTER", (50, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, "*" * len(pin), (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.imshow("LOCKED", frame)

        key = cv2.waitKey(1)
        if key >= ord("0") and key <= ord("9"):
            pin += chr(key)
        elif key == 8:          # backspace
            pin = pin[:-1]
        elif key == 13:         # enter
            if hash_pin(pin) == saved_pin:
                unlocked = True
            pin = ""

    cam.release()
    cv2.destroyAllWindows()
    if unlocked:
        print("Unlocked!")


def guard():
    # locks Windows if I leave or a stranger sits down (Windows only)
    if not os.path.exists(FACE_FILE):
        print("Enroll your face first")
        return
    my_faces = np.load(FACE_FILE)
    wait_time = 10   # seconds away before locking

    cam = open_camera()
    last_seen = time.time()
    armed = True     # so it doesn't lock again and again

    print("Guard running. Press q in the window to stop.")
    while True:
        ok, frame = cam.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        me_here = False
        stranger_here = False
        for face in get_faces(frame):
            if compare(my_faces, get_features(frame, face)) >= THRESHOLD:
                me_here = True
                draw_box(frame, face, (0, 255, 0))
            else:
                stranger_here = True
                draw_box(frame, face, (0, 0, 255))

        if me_here:
            last_seen = time.time()
            armed = True
        elif armed and (time.time() - last_seen > wait_time or stranger_here):
            print("Locking...")
            ctypes.windll.user32.LockWorkStation()
            armed = False

        cv2.imshow("Guard", frame)
        if cv2.waitKey(1) == ord("q"):
            break

    cam.release()
    cv2.destroyAllWindows()


# simple menu
while True:
    print("\n1. Enroll my face")
    print("2. Lock screen")
    print("3. Guard (lock Windows when I leave)")
    print("4. Exit")
    choice = input("Choose: ")

    if choice == "1":
        enroll()
    elif choice == "2":
        lock_screen()
    elif choice == "3":
        guard()
    elif choice == "4":
        break
