import cv2
from cvzone.HandTrackingModule import HandDetector
import numpy as np
import os
from skimage.metrics import structural_similarity as ssim

# Initialize webcam with reduced resolution
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # Set width to 640
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)  # Set height to 480

# Initialize HandDetector from cvzone
detector = HandDetector(maxHands=1)

# Parameters
offset = 20
imgSize = 96  # Increased image size for better accuracy
frame_skip = 3  # Process every 3rd frame to reduce lag

# Folders containing images for ASL letters A-E
data_folder = "D:/Own Projects/Sign Language/Data"
labels = ["Hello", "Help", "No", "Smile","Yes","Thalaiva"]

# Preload and preprocess reference images
reference_images = {}
for label in labels:
    folder_path = os.path.join(data_folder, label)
    reference_images[label] = []
    for file in os.listdir(folder_path):
        if file.endswith(".jpg") or file.endswith(".png"):
            img_path = os.path.join(folder_path, file)
            ref_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            ref_img_resized = cv2.resize(ref_img, (imgSize, imgSize))  # Resize once
            reference_images[label].append(ref_img_resized)

# Function to calculate Structural Similarity Index (SSIM)
def calculate_ssim(img1, img2):
    score, _ = ssim(img1, img2, full=True)
    return score

frame_count = 0  # Counter for frame skipping

while True:
    success, img = cap.read()
    if not success:
        break

    imgOutput = img.copy()

    # Skip frames to reduce processing load
    frame_count += 1
    if frame_count % frame_skip != 0:
        continue

    # Detect hands
    hands, img = detector.findHands(img)
    if not hands:
        # If no hand is detected, skip processing
        cv2.imshow('Image', imgOutput)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    hand = hands[0]
    x, y, w, h = hand['bbox']

    # Crop the hand region
    imgCrop = img[y - offset:y + h + offset, x - offset:x + w + offset]

    # Ensure the crop does not go out of bounds
    if imgCrop.size == 0:
        continue

    # Convert cropped image to grayscale and resize
    gray_imgCrop = cv2.cvtColor(imgCrop, cv2.COLOR_BGR2GRAY)
    resized_imgCrop = cv2.resize(gray_imgCrop, (imgSize, imgSize))

    # Compare the cropped image with preloaded reference images using SSIM
    best_match_label = None
    best_match_score = -1  # Use SSIM, so higher is better

    for label, ref_imgs in reference_images.items():
        for ref_img in ref_imgs:
            # Compute Structural Similarity Index (SSIM)
            score = calculate_ssim(resized_imgCrop, ref_img)
            if score > best_match_score:
                best_match_score = score
                best_match_label = label

    # Draw bounding box and label
    cv2.rectangle(imgOutput, (x - offset, y - offset - 70), (x - offset + 400, y - offset + 60 - 50), (0, 255, 0),
                  cv2.FILLED)
    cv2.putText(imgOutput, best_match_label, (x, y - 30), cv2.FONT_HERSHEY_COMPLEX, 2, (0, 0, 0), 2)
    cv2.rectangle(imgOutput, (x - offset, y - offset), (x + w + offset, y + h + offset), (0, 255, 0), 4)

    # Display output
    cv2.imshow('Image', imgOutput)

    # Exit on key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()