import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
import os
import re
import string

def clean_text(text):
    if not isinstance(text, str):
        return ""
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Normalize Urdu characters (basic normalization)
    # Unifying variations of Alif, Yeh, Kaf, etc. if needed.
    # For now, we will perform basic cleaning.
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def preprocess_data():
    data_path = 'data/Ax-to-Grind-Urdu-Dataset-main/Combined .csv'
    processed_dir = 'data/processed'
    
    if not os.path.exists(processed_dir):
        os.makedirs(processed_dir)

    print("Loading dataset...")
    df = pd.read_csv(data_path)
    
    # Label Encoding: FAKE -> 0, REAL -> 1 (or derived from data)
    # Let's check unique labels first, assuming 'Label' column exists
    # Based on previous view_file, labels were 'FAKE' (and presumably 'REAL')
    # Label Encoding: FAKE -> 0, TRUE -> 1
    # Check unique labels first, assuming 'Label' column exists
    label_map = {'FAKE': 0, 'TRUE': 1}
    # Handle cases where Label might be lowercase or have space
    df['Label'] = df['Label'].astype(str).str.strip().str.upper()
    df = df[df['Label'].isin(label_map.keys())]
    
    df['label_id'] = df['Label'].map(label_map)
    
    print("Cleaning text...")
    df['cleaned_text'] = df['News Items'].apply(clean_text)
    
    # Tokenizer
    model_name = 'bert-base-multilingual-cased'
    print(f"Loading tokenizer: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    print("Tokenizing...")
    # Tokenize in batch might be faster, but simple apply is easier to read
    # Use max_length=128 for efficiency
    encodings = tokenizer(
        df['cleaned_text'].tolist(),
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors='pt'
    )
    
    labels = torch.tensor(df['label_id'].tolist())
    
    # Create valid split
    # Create valid split with stratification
    print("Splitting data (80% train, 20% test) with stratification...")
    train_idx, test_idx = train_test_split(
        range(len(labels)), 
        test_size=0.2, 
        random_state=42, 
        stratify=df['label_id']
    )

    print("\n--- Train Label Distribution ---")
    print(df.iloc[train_idx]['Label'].value_counts())
    print("\n--- Test Label Distribution ---")
    print(df.iloc[test_idx]['Label'].value_counts())

    
    # Save as dictionary of tensors
    train_data = {
        'input_ids': encodings['input_ids'][train_idx],
        'attention_mask': encodings['attention_mask'][train_idx],
        'labels': labels[train_idx]
    }
    
    test_data = {
        'input_ids': encodings['input_ids'][test_idx],
        'attention_mask': encodings['attention_mask'][test_idx],
        'labels': labels[test_idx]
    }
    
    print(f"Saving processed data to {processed_dir}...")
    torch.save(train_data, os.path.join(processed_dir, 'train_data.pt'))
    torch.save(test_data, os.path.join(processed_dir, 'test_data.pt'))
    print("Done.")

if __name__ == "__main__":
    preprocess_data()
