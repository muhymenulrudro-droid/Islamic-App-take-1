import os
import random
import json
import cv2
import numpy as np
import torch
import torchvision
import gradio as gr
from face_preprocessing import detect_face, preprocess_face


def load_model(model_path='emotion_model.pth', num_classes=7):
    """
    Loads the trained ResNet18 model for inference.
    """
    if not os.path.exists(model_path) and os.path.exists('emotion_model_resnet18.pth'):
        model_path = 'emotion_model_resnet18.pth'

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            'Model checkpoint not found. Please run model_training.py or copy emotion_model.pth / emotion_model_resnet18.pth into the project root.'
        )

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
    Loads the Islamic verse/hadith mapping dataset.
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(
            f'Islamic dataset not found at {json_path}. Please run data_curation.py first.'
        )
    with open(json_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_random_hadith(islamic_data, emotion):
    """
    Returns a random Islamic text for the predicted emotion.
    """
    hadiths = [h['text'] for h in islamic_data.get('hadiths', []) if h.get('emotion') == emotion]
    if hadiths:
        return random.choice(hadiths)
    return 'No verse or Hadith available for this emotion.'


class_names = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = load_model()
model.to(device)
model.eval()
islamic_data = load_islamic_data()


def detect_emotion(frame):
    """
    Gradio callback: detect emotion from webcam frame and return emotion + verse.
    """
    if frame is None:
        return 'No frame received', 'Please allow webcam access and try again.'

    # Gradio sends RGB images; convert to BGR for OpenCV.
    if isinstance(frame, np.ndarray):
        image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    else:
        image = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)

    face = detect_face(image)
    if face is None:
        return 'No face detected', 'Please position your face clearly in the webcam view.'

    face_tensor = preprocess_face(face)
    if face_tensor is None:
        return 'Face preprocessing failed', 'Please try again with a clearer face image.'

    face_tensor = torch.from_numpy(face_tensor).float().unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(face_tensor)
        _, predicted = torch.max(outputs, dim=1)
        emotion = class_names[predicted.item()]

    verse = get_random_hadith(islamic_data, emotion)
    return emotion.capitalize(), verse


def create_interface():
    description = (
        'Live webcam emotion recognition demo. The model predicts one of seven emotions and returns an Islamic hadith or verse based on the detected emotion.'
    )
    inputs = gr.Image(sources='webcam', streaming=True, label='Webcam Input')
    outputs = [
        gr.Textbox(label='Detected Emotion'),
        gr.Textbox(label='Suggested Hadith / Verse')
    ]
    demo = gr.Interface(
        fn=detect_emotion,
        inputs=inputs,
        outputs=outputs,
        title='Islamic Emotion Recognition Demo',
        description=description,
        flagging_mode='never'
    )
    return demo


if __name__ == '__main__':
    print(f'Using device: {device}')
    demo = create_interface()
    demo.launch(share=False)
