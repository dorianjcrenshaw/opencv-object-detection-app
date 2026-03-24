import cv2
import os

# Load a pre-trained Haar cascade for face detection
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

# Input and output paths
input_image = "sample.jpg"
output_image = "output_detected.jpg"

# Read the image
image = cv2.imread(input_image)

if image is None:
    print("Error: Could not read input image.")
    print("Make sure 'sample.jpg' exists in the project folder.")
    exit()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Detect objects (faces)
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

# Draw rectangles around detected faces
for (x, y, w, h) in faces:
    cv2.rectangle(image, (x, y), (x + w, y + h), (255, 0, 0), 2)

# Save output image
cv2.imwrite(output_image, image)

print(f"Detection complete. Output saved as {output_image}")
print(f"Number of faces detected: {len(faces)}")
