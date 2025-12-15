import torch
from torch.utils.data import TensorDataset, DataLoader, SequentialSampler
from transformers import BertForSequenceClassification
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os
import numpy as np

def evaluate_model():
    processed_dir = 'data/processed'
    model_dir = 'models/bert_urdu_model'
    plots_dir = 'plots'
    
    if not os.path.exists(plots_dir):
        os.makedirs(plots_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load Data
    print("Loading test data...")
    try:
        test_data = torch.load(os.path.join(processed_dir, 'test_data.pt'))
    except FileNotFoundError:
        print("Error: Test data not found.")
        return

    test_dataset = TensorDataset(test_data['input_ids'], test_data['attention_mask'], test_data['labels'])
    test_dataloader = DataLoader(test_dataset, sampler=SequentialSampler(test_dataset), batch_size=16)

    # Print Class Counts in Test Set
    labels_tensor = test_data['labels']
    fake_count = (labels_tensor == 0).sum().item()
    real_count = (labels_tensor == 1).sum().item()
    print(f"\n--- Test Set Class Distribution ---")
    print(f"Fake News: {fake_count}")
    print(f"Real News: {real_count}")

    # Load Model
    print(f"Loading model from {model_dir}...")
    try:
        model = BertForSequenceClassification.from_pretrained(model_dir)
    except OSError:
        print(f"Error: Model not found at {model_dir}. Run train.py first.")
        return
        
    model.to(device)
    model.eval()

    print("Evaluating...")
    all_preds = []
    all_labels = []

    for batch in test_dataloader:
        batch = tuple(t.to(device) for t in batch)
        b_input_ids, b_input_mask, b_labels = batch
        
        with torch.no_grad():
            result = model(b_input_ids, 
                           token_type_ids=None, 
                           attention_mask=b_input_mask)
        
        logits = result.logits
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        labels = b_labels.cpu().numpy()
        
        all_preds.extend(preds)
        all_labels.extend(labels)

    # Metrics
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted')
    
    print("\n--- Evaluation Results ---")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Fake', 'Real'], yticklabels=['Fake', 'Real'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(plots_dir, 'confusion_matrix.png'))
    print(f"Confusion matrix saved to {os.path.join(plots_dir, 'confusion_matrix.png')}")

if __name__ == "__main__":
    evaluate_model()
