import cv2
import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
import json
import random
import os
import time
from face_preprocessing import detect_face, preprocess_face


def load_model(model_path='emotion_model.pth', num_classes=7):
    """
    Loads the trained ResNet18 model (Algorithm 1) for real-time inference.
    Falls back gracefully if only the new resnet18 checkpoint exists.
    """
    if not os.path.exists(model_path) and os.path.exists('emotion_model_resnet18.pth'):
        model_path = 'emotion_model_resnet18.pth'

    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Sequential(
        torch.nn.Dropout(0.3),
        torch.nn.Linear(model.fc.in_features, num_classes)
    )
    state_dict = torch.load(model_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model

def load_islamic_data(json_path='data/islamic_dataset.json'):
    """
    Loads the Islamic dataset.

    Args:
        json_path (str): Path to the JSON file.

    Returns:
        dict: Islamic data.
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data

def get_random_hadith(islamic_data, emotion):
    """
    Gets a random Hadith for the given emotion.

    Args:
        islamic_data (dict): The Islamic dataset.
        emotion (str): The emotion string.

    Returns:
        str: A random Hadith text.
    """
    hadiths = [h['text'] for h in islamic_data['hadiths'] if h['emotion'] == emotion]
    if hadiths:
        return random.choice(hadiths)
    else:
        return "No reminder available for this emotion."

def predict_emotion(model, face_tensor, device, class_names):
    """
    Predicts the emotion from the face tensor.

    Args:
        model (torch.nn.Module): The trained model.
        face_tensor (numpy.ndarray): Preprocessed face tensor.
        device (torch.device): Device to run on.
        class_names (list): List of emotion names.

    Returns:
        str: Predicted emotion.
    """
    face_tensor = torch.from_numpy(face_tensor).float().unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(face_tensor)
        _, predicted = torch.max(outputs, 1)
        emotion = class_names[predicted.item()]
    return emotion

def wrap_text(text, font, font_scale, thickness, max_width):
    """
    Wraps text to fit within max_width.

    Args:
        text (str): Text to wrap.
        font: OpenCV font.
        font_scale (float): Font scale.
        thickness (int): Thickness.
        max_width (int): Max width in pixels.

    Returns:
        list: List of text lines.
    """
    words = text.split()
    lines = []
    current_line = ""
    for word in words:
        test_line = current_line + " " + word if current_line else word
        (w, h), _ = cv2.getTextSize(test_line, font, font_scale, thickness)
        if w <= max_width:
            current_line = test_line
        else:
            if current_line:
                lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)
    return lines

def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    # Load model
    if not os.path.exists('emotion_model.pth') and not os.path.exists('emotion_model_resnet18.pth'):
        print("Model not found. Please train the model first using model_training.py")
        return
    model = load_model()
    model.to(device)

    # Class names
    class_names = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

    # Load Islamic data
    if not os.path.exists('data/islamic_dataset.json'):
        print("Islamic dataset not found. Please run data_curation.py first.")
        return
    islamic_data = load_islamic_data()

    # Start webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    print("Press 'q' to quit.")

    last_emotion = None
    current_hadith = ""
    last_update_time = 0
    display_duration = 3.0  # Duration in seconds to display a Hadith before allowing a change

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Detect face
        face = detect_face(frame)
        if face is not None:
            # Preprocess
            face_tensor = preprocess_face(face)

            # Predict emotion
            emotion = predict_emotion(model, face_tensor, device, class_names)

            # Get Hadith (with stability logic)
            current_time = time.time()
            if emotion != last_emotion or (current_time - last_update_time) > display_duration:
                current_hadith = get_random_hadith(islamic_data, emotion)
                last_emotion = emotion
                last_update_time = current_time
            
            hadith = current_hadith

            # Draw bounding box (assuming face coords, but since detect_face returns cropped, need coords)
            # For simplicity, since we cropped, perhaps detect again for coords
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            faces = face_cascade.detectMultiScale(gray, 1.1, 4)
            if len(faces) > 0:
                x, y, w, h = faces[0]
                cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)

            # Display emotion
            cv2.putText(frame, f'Emotion: {emotion}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Display Hadith
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            thickness = 1
            max_width = frame.shape[1] - 20
            lines = wrap_text(hadith, font, font_scale, thickness, max_width)
            y_offset = 70
            for line in lines:
                cv2.putText(frame, line, (10, y_offset), font, font_scale, (0, 0, 0), thickness)
                y_offset += 30
        else:
            cv2.putText(frame, 'No face detected', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        # Show frame
        cv2.imshow('Islamic Emotion Recognition', frame)

        # Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()