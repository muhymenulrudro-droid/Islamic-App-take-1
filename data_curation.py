import os
import requests
import pandas as pd
from PIL import Image
import numpy as np
import json

def download_fer2013():
    """
    Downloads the FER-2013 dataset CSV from a public repository.
    Tries multiple methods (Kaggle API, mirror URLs) for better reproducibility.
    """
    csv_path = 'data/fer2013.csv'
    train_dir = 'data/train'
    test_dir = 'data/test'

    # Skip if processed image folders already exist
    if os.path.exists(train_dir) and os.path.exists(test_dir):
        print("Image dataset (folders) already exist. Skipping download.")
        return

    # Skip if CSV exists
    if os.path.exists(csv_path):
        print(f"Dataset '{csv_path}' already exists. Skipping download.")
        return

    # Method 1: Kaggle API (Recommended if user has API key)
    try:
        import kaggle
        print("Dataset missing. Attempting to download via Kaggle API...")
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files('msambare/fer2013', path='data', unzip=True)
        # Kaggle might extract to 'fer2013.csv' or other folders, adjust if needed
        # We also need 'challenges-in-representation-learning-facial-expression-recognition-challenge'
        # for exactly fer2013.csv format sometimes
        print("Kaggle download successful.")
        return
    except Exception as e:
        print(f"Kaggle API method failed or not configured: {e}")

    # Method 2: Public Mirror URLs
    mirrors = [
        'https://raw.githubusercontent.com/Anand987/FER2013/master/fer2013.csv',
        'https://raw.githubusercontent.com/iamrishab/FER-2013/master/fer2013.csv'  # Original, if it returns
    ]

    for url in mirrors:
        try:
            print(f"Attempting download from: {url}")
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            with open(csv_path, 'wb') as f:
                f.write(response.content)
            print("Download successful.")
            return
        except Exception as e:
            print(f"Mirror failed ({url}): {e}")

    print("\n[CRITICAL ERROR] Failed to download dataset automatically.")
    print("Please download manually:")
    print("1. Visit: https://www.kaggle.com/datasets/msambare/fer2013")
    print("2. Download 'fer2013.csv' and place it in the 'data/' folder.")

def process_fer2013():
    """
    Checks if the image folders already exist (from downloaded dataset).
    If not, processes the FER-2013 CSV file to create image folders for each emotion.
    """
    # Check if train and test folders exist
    train_dir = 'data/train'
    test_dir = 'data/test'
    if os.path.exists(train_dir) and os.path.exists(test_dir):
        print("Image folders already exist. Skipping CSV processing.")
        return

    csv_path = 'data/fer2013.csv'
    if not os.path.exists(csv_path):
        print("FER-2013 CSV not found. Please download it first.")
        return

    df = pd.read_csv(csv_path)
    emotions = ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral']

    # Create directories
    for emotion in emotions:
        os.makedirs(f'data/train/{emotion}', exist_ok=True)
        os.makedirs(f'data/test/{emotion}', exist_ok=True)

    print("Processing images...")
    for index, row in df.iterrows():
        pixels = np.array(row['pixels'].split(), dtype='uint8').reshape(48, 48)
        img = Image.fromarray(pixels).convert('RGB')  # Convert to RGB for model compatibility

        usage = row['Usage']
        emotion = emotions[row['emotion']]

        if usage == 'Training':
            img.save(f'data/train/{emotion}/{index}.png')
        elif usage in ['PublicTest', 'PrivateTest']:
            img.save(f'data/test/{emotion}/{index}.png')

    print("Image processing complete.")

def create_islamic_dataset():
    """
    Creates a JSON file with Islamic texts mapped to emotions.
    Skips if the file already exists to preserve manual edits.
    """
    json_path = 'data/islamic_dataset.json'
    
    if os.path.exists(json_path):
        print(f"Dataset '{json_path}' already exists. Skipping creation to preserve your data.")
        return

    islamic_data = {
        "hadiths": [
            {
                "text": "The Prophet (ﷺ) said: 'The best of you are those who are best to their families, and I am the best of you to my family.' (Sunan Ibn Majah)",
                "emotion": "happy"
            },
            {
                "text": "The Prophet (ﷺ) said: 'Be happy, and hope for what will please you.' (Sahih al-Bukhari)",
                "emotion": "happy"
            },
            {
                "text": "Allah says: 'So by mercy from Allah, [O Muhammad], you were lenient with them.' (Quran 3:159)",
                "emotion": "happy"
            },
            {
                "text": "Allah says: 'And whoever fears Allah - He will make for him a way out and will provide for him from where he does not expect.' (Quran 65:2-3)",
                "emotion": "fear"
            },
            {
                "text": "The Prophet (ﷺ) said: 'Do not be angry.' (Sahih al-Bukhari)",
                "emotion": "angry"
            },
            {
                "text": "The Prophet (ﷺ) said: 'If one of you becomes angry and he is standing, let him sit down.' (Sunan Abi Dawud)",
                "emotion": "angry"
            },
            {
                "text": "Allah says: 'And those who restrain anger and who pardon the people - and Allah loves the doers of good.' (Quran 3:134)",
                "emotion": "angry"
            },
            {
                "text": "Allah says: 'Indeed, those who have believed and done righteous deeds - they will have the Gardens of Paradise as lodging.' (Quran 18:107)",
                "emotion": "happy"
            },
            {
                "text": "The Prophet (ﷺ) said: 'The strong is not the one who overcomes the people by his strength, but the strong is the one who controls himself while in anger.' (Sahih al-Bukhari)",
                "emotion": "angry"
            },
            {
                "text": "Allah says: 'And do not despair of relief from Allah. Indeed, no one despairs of relief from Allah except the disbelieving people.' (Quran 12:87)",
                "emotion": "sad"
            },
            {
                "text": "The Prophet (ﷺ) said: 'Surprise is from Allah, and haste is from Satan.' (Sunan al-Tirmidhi)",
                "emotion": "surprise"
            },
            {
                "text": "Allah says: 'Indeed, Allah is with those who fear Him and those who are doers of good.' (Quran 16:128)",
                "emotion": "fear"
            },
            {
                "text": "The Prophet (ﷺ) said: 'The most beloved of deeds to Allah are those that are done regularly, even if they are small.' (Sahih al-Bukhari)",
                "emotion": "neutral"
            },
            {
                "text": "Allah says: 'And when My servants ask you concerning Me - indeed I am near. I respond to the invocation of the supplicant when he calls upon Me.' (Quran 2:186)",
                "emotion": "happy"
            }
        ]
    }

    with open(json_path, 'w') as f:
        json.dump(islamic_data, f, indent=4)

    print("Islamic dataset created.")

if __name__ == "__main__":
    os.makedirs('data', exist_ok=True)
    download_fer2013()
    process_fer2013()
    create_islamic_dataset()