import cv2
from cvzone.HandTrackingModule import HandDetector
from cvzone.ClassificationModule import Classifier
import numpy as np
import math
import time
from keras.models import load_model
from keras.utils import img_to_array

# Camera and hand detector for sign language
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 60)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
hand_detector = HandDetector(maxHands=1)

# Sign language model + labels
sign_model_path = r"D:\Own Projects\Sign Language\Keras\2\keras_model.h5"
sign_label_path = r"D:\Own Projects\Sign Language\Keras\2\labels.txt"
try:
    sign_classifier = Classifier(sign_model_path, sign_label_path)
except Exception as e:
    print(f"Error initializing sign language classifier: {e}")
    cap.release()
    cv2.destroyAllWindows()
    raise SystemExit(1)

# Face emotion model + cascade
face_classifier = cv2.CascadeClassifier(
    r"D:\Own Projects\Sign Language\Face Emotion\haarcascade_frontalface_default.xml"
)
emotion_model = load_model(r"D:\Own Projects\Sign Language\Face Emotion\model.h5")
emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]

offset = 20
img_size = 300
sign_labels = ["Hello", "Yes", "No", "Help", "Thalaiva", "Thanks"]
target_fps = 60
process_every_n_frames = 2

last_sign = "None"
last_emotion = "None"
frame_count = 0
fps = 0.0
fps_counter = 0
fps_window_start = time.perf_counter()

cv2.namedWindow("Combined Output", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Combined Output", 900, 650)

cv2.namedWindow("Detection Results", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Detection Results", 500, 200)

while True:
    loop_start = time.perf_counter()
    success, frame = cap.read()
    if not success:
        print("Failed to capture image from camera.")
        break

    frame_count += 1
    img_output = frame.copy()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    detected_sign = last_sign
    detected_emotion = last_emotion
    run_inference = frame_count % process_every_n_frames == 0

    # Sign language detection
    hands, _ = hand_detector.findHands(frame)
    if hands:
        hand = hands[0]
        x, y, w, h = hand["bbox"]

        if w > 0 and h > 0:
            y1 = max(0, y - offset)
            y2 = min(frame.shape[0], y + h + offset)
            x1 = max(0, x - offset)
            x2 = min(frame.shape[1], x + w + offset)

            if run_inference:
                img_crop = frame[y1:y2, x1:x2]
                if img_crop.size != 0:
                    img_white = np.ones((img_size, img_size, 3), np.uint8) * 255
                    aspect_ratio = h / w

                    if aspect_ratio > 1:
                        k = img_size / h
                        w_cal = math.ceil(k * w)
                        img_resize = cv2.resize(img_crop, (w_cal, img_size))
                        w_gap = math.ceil((img_size - w_cal) / 2)
                        img_white[:, w_gap:w_cal + w_gap] = img_resize
                    else:
                        k = img_size / w
                        h_cal = math.ceil(k * h)
                        img_resize = cv2.resize(img_crop, (img_size, h_cal))
                        h_gap = math.ceil((img_size - h_cal) / 2)
                        img_white[h_gap:h_cal + h_gap, :] = img_resize

                    _, index = sign_classifier.getPrediction(img_white, draw=False)
                    if 0 <= index < len(sign_labels):
                        detected_sign = sign_labels[index]
                    else:
                        detected_sign = "Unknown"

            cv2.putText(
                img_output,
                detected_sign,
                (x, y - 25),
                cv2.FONT_HERSHEY_COMPLEX,
                1,
                (0, 255, 0),
                2,
            )
            cv2.rectangle(
                img_output,
                (x - offset, y - offset),
                (x + w + offset, y + h + offset),
                (0, 255, 0),
                4,
            )

    # Face emotion detection
    faces = face_classifier.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
    if len(faces) > 0:
        # Use only the largest face to reduce model inference cost per frame.
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        cv2.rectangle(img_output, (x, y), (x + w, y + h), (0, 255, 255), 2)
        if run_inference:
            roi_gray = gray[y:y + h, x:x + w]
            roi_gray = cv2.resize(roi_gray, (48, 48), interpolation=cv2.INTER_AREA)

            if np.sum([roi_gray]) != 0:
                roi = roi_gray.astype("float") / 255.0
                roi = img_to_array(roi)
                roi = np.expand_dims(roi, axis=0)

                prediction = emotion_model.predict(roi, verbose=0)[0]
                detected_emotion = emotion_labels[prediction.argmax()]

        cv2.putText(
            img_output,
            detected_emotion,
            (x, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

    last_sign = detected_sign
    last_emotion = detected_emotion

    fps_counter += 1
    now = time.perf_counter()
    elapsed = now - fps_window_start
    if elapsed >= 0.5:
        fps = fps_counter / elapsed
        fps_counter = 0
        fps_window_start = now

    cv2.putText(
        img_output,
        f"FPS: {fps:.1f}",
        (15, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 0),
        2,
    )

    # Main output window
    cv2.imshow("Sign Language with Facial Emotion Detection", img_output)

    # Text summary window
    result_img = np.zeros((200, 500, 3), dtype=np.uint8)
    cv2.putText(result_img, f"Detected Sign: {detected_sign}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(result_img, f"Detected Emotion: {detected_emotion}", (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(result_img, f"Display FPS: {fps:.1f}", (10, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 255, 180), 2)
    cv2.imshow("Detection Results", result_img)

    # Limit loop to around target FPS if processing is faster than needed.
    remaining = (1.0 / target_fps) - (time.perf_counter() - loop_start)
    if remaining > 0:
        time.sleep(remaining)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
