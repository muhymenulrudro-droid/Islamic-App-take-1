import argparse
import pandas as pd
import json
import os
from transformers import pipeline

def map_emotion(hf_emotion):
    """
    Maps Hugging Face emotion labels to the project's emotion labels.
    HF model outputs: 'anger', 'disgust', 'fear', 'joy', 'neutral', 'sadness', 'surprise'
    Project needs: 'angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise'
    """
    mapping = {
        'joy': 'happy',
        'anger': 'angry',
        'sadness': 'sad'
    }
    return mapping.get(hf_emotion, hf_emotion)

def update_json_dataset(new_data_df, json_path='data/islamic_dataset.json', text_col='text', emotion_col='emotion'):
    """
    Appends the new data to the existing JSON dataset.
    """
    # Create empty structure if file doesn't exist
    if not os.path.exists(json_path):
        data = {"hadiths": []}
    else:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if "hadiths" not in data:
                data["hadiths"] = []
    
    # Iterate through new items and append
    total_added = 0
    for _, row in new_data_df.iterrows():
        text = str(row[text_col]).strip()
        emotion = row[emotion_col]
        
        # Check against duplicates (simple check based on exact text)
        is_duplicate = any(h.get('text') == text for h in data['hadiths'])
        
        if text and not is_duplicate:
            data['hadiths'].append({
                "text": text,
                "emotion": emotion
            })
            total_added += 1

    # Save it back
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
        
    return total_added

def main():
    parser = argparse.ArgumentParser(description="Auto-label Hadiths/Verses with emotions using HuggingFace")
    parser.add_argument('--input', type=str, default='sample_inputs.csv', help="Path to input CSV file")
    parser.add_argument('--output', type=str, default='labeled_outputs.csv', help="Path to save output CSV file")
    parser.add_argument('--text_column', type=str, default='text', help="Column name containing the text")
    args = parser.parse_args()

    input_path = args.input
    output_path = args.output
    text_col = args.text_column

    # Load input data
    if not os.path.exists(input_path):
        print(f"Error: Could not find input file '{input_path}'")
        return

    print(f"Loading data from {input_path}...")
    try:
        df = pd.read_csv(input_path)
    except pd.errors.ParserError:
        print("Malformed CSV detected (likely unquoted commas). Reading as raw lines...")
        with open(input_path, 'r', encoding='utf-8') as f:
            lines = [line.strip().strip('"') for line in f.readlines()]
        header = lines[0] if lines else 'text'
        df = pd.DataFrame({header: lines[1:]})

    if text_col not in df.columns:
        print(f"Error: Column '{text_col}' not found in the CSV. Available columns: {list(df.columns)}")
        print("Please use --text_column to specify the correct column name.")
        return

    # Load HF Pipeline
    print("\nLoading HuggingFace emotion classification model...")
    print("Model: j-hartmann/emotion-english-distilroberta-base (Downloading if necessary, ~328MB)")
    try:
        classifier = pipeline("text-classification", model="j-hartmann/emotion-english-distilroberta-base", model_kwargs={"use_safetensors": True})
    except Exception as e:
        print(f"Failed to load model: {e}")
        return

    # Process texts
    print("\nClassifying texts...")
    texts = df[text_col].astype(str).tolist()
    
    # Run the pipeline
    try:
        results = classifier(texts)
    except Exception as e:
        print(f"Error during classification: {e}")
        return

    # Extract labels and map them to project labels
    project_emotions = []
    hf_emotions = []
    scores = []
    
    for res in results:
        hf_label = res['label']
        hf_emotions.append(hf_label)
        scores.append(res['score'])
        project_emotions.append(map_emotion(hf_label))

    df['hf_emotion'] = hf_emotions
    df['emotion'] = project_emotions
    df['confidence_score'] = scores

    # Save to output CSV
    df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"\nClassification complete! Results saved to '{output_path}'")
    
    # Display preview of results
    print("\nPreview of labeled data:")
    print(df[[text_col, 'emotion']].head())

    # Update JSON dataset
    json_path = 'data/islamic_dataset.json'
    print(f"\nUpdating {json_path}...")
    try:
        added_count = update_json_dataset(df, json_path=json_path, text_col=text_col, emotion_col='emotion')
        print(f"Successfully added {added_count} new unique items to {json_path}")
    except Exception as e:
        print(f"Failed to update JSON dataset: {e}")

if __name__ == "__main__":
    main()
