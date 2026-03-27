import cv2
import numpy as np

def detect_face(image):
    """
    Detects the first face in the image using Haar Cascade Classifier.
    Returns the cropped face or None if no face is detected.

    Args:
        image (numpy.ndarray): Input image in BGR format.

    Returns:
        numpy.ndarray or None: Cropped face image or None.
    """
    # Load the Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Convert to grayscale for detection
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))

    if len(faces) > 0:
        # Take the first detected face
        x, y, w, h = faces[0]
        face = image[y:y+h, x:x+w]
        return face
    else:
        return None

def preprocess_face(face, target_size=(224, 224)):
    """
    Preprocesses the detected face: resizes, normalizes, and converts to tensor format.

    Args:
        face (numpy.ndarray): Cropped face image.
        target_size (tuple): Target size for resizing (width, height).

    Returns:
        numpy.ndarray: Preprocessed face in CHW format, normalized.
    """
    if face is None:
        return None

    # Resize to target size
    face_resized = cv2.resize(face, target_size)

    # Convert to float and normalize to [0, 1]
    face_normalized = face_resized.astype(np.float32) / 255.0

    # Normalize to [-1, 1] using ImageNet stats (approximate for general use)
    # For better results, use actual model-specific normalization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    face_normalized = (face_normalized - mean) / std

    # Convert to CHW format (Channels, Height, Width)
    face_tensor = np.transpose(face_normalized, (2, 0, 1))

    return face_tensor

def draw_face_box(image, face_coords):
    """
    Draws a bounding box around the detected face.

    Args:
        image (numpy.ndarray): Input image.
        face_coords (tuple): (x, y, w, h) of the face.

    Returns:
        numpy.ndarray: Image with bounding box drawn.
    """
    if face_coords:
        x, y, w, h = face_coords
        cv2.rectangle(image, (x, y), (x+w, y+h), (255, 0, 0), 2)
    return image

# Example usage for testing
if __name__ == "__main__":
    # Load an image
    img = cv2.imread('path_to_image.jpg')
    face = detect_face(img)
    if face is not None:
        processed = preprocess_face(face)
        print("Face detected and preprocessed.")
    else:
        print("No face detected.")