import os
import torch
from transformers import BertForSequenceClassification, AutoTokenizer
import sys

try:
    import safetensors
    print(f"Safetensors version: {safetensors.__version__}")
except ImportError:
    print("Safetensors NOT installed.")

# Mimic the logic in app.py
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models", "bert_urdu_model")

print(f"Model Dir: {MODEL_DIR}")
if os.path.exists(MODEL_DIR):
    print(f"Files: {os.listdir(MODEL_DIR)}")
else:
    print("Model directory does NOT exist.")

print("Attempting to load model with local_files_only=True...")
try:
    model = BertForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True)
    print("Model loaded successfully.")
except Exception as e:
    print(f"FAILED to load model: {e}")
    import traceback
    traceback.print_exc()

print("Attempting to load tokenizer with local_files_only=True...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    print("Tokenizer loaded successfully.")
except Exception as e:
    print(f"FAILED to load tokenizer: {e}")
    import traceback
    traceback.print_exc()
