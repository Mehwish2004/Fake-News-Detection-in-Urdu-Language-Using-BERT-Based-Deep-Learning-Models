from flask import Flask, request, render_template, jsonify
import torch
from transformers import BertForSequenceClassification, AutoTokenizer
import re
import string
import os

app = Flask(__name__)

# Load Model and Tokenizer
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models", "bert_urdu_model")
print(f"Base Directory: {BASE_DIR}")
print(f"Model Directory: {MODEL_DIR}")
print(f"Model Directory Exists: {os.path.exists(MODEL_DIR)}")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print(f"Loading model on {device}...")
try:
    model = BertForSequenceClassification.from_pretrained(
    MODEL_DIR, local_files_only=True
    )
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR, local_files_only=True
    )

    model.to(device)
    model.eval()
    print("Model loaded successfully.")
except Exception as e:
    print(f"FAILED to load model: {e}")
    import traceback
    traceback.print_exc()
    model = None
    tokenizer = None

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = re.sub(r'\s+', ' ', text).strip()
    return text

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model or not tokenizer:
        return render_template('index.html', error="Model failed to load. Check server logs."), 500

    text = request.form.get('text')
    if not text:
        return render_template('index.html', error="Please enter some text.")

    cleaned_text = clean_text(text)
    
    inputs = tokenizer(cleaned_text, return_tensors="pt", truncation=True, max_length=128, padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        confidence = probs[0][pred_idx].item()

    # Mapping: 0 -> Fake, 1 -> Real (Consistent with preprocess_data.py)
    labels = {0: 'Fake News', 1: 'Real News'}
    result = labels.get(pred_idx, "Unknown")

    return render_template('index.html', 
                           original_text=text, 
                           result=result, 
                           confidence=f"{confidence*100:.2f}%")

if __name__ == '__main__':
    app.run(debug=True)
