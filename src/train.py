import torch
from torch.utils.data import TensorDataset, DataLoader, RandomSampler, SequentialSampler
from transformers import BertForSequenceClassification, AutoTokenizer
from torch.optim import AdamW
from tqdm import tqdm
import os

def train_model():
    processed_dir = 'data/processed'
    model_dir = 'models/bert_urdu_model'
    
    if not os.path.exists(processed_dir):
        print("Error: Processed data not found. Run preprocess_data.py first.")
        return

    # Hyperparameters
    epochs = 5
    batch_size = 16
    learning_rate = 2e-5
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    print("Loading data...")
    train_data = torch.load(os.path.join(processed_dir, 'train_data.pt'))
    test_data = torch.load(os.path.join(processed_dir, 'test_data.pt')) # Using test as valid for now

    train_dataset = TensorDataset(train_data['input_ids'], train_data['attention_mask'], train_data['labels'])
    val_dataset = TensorDataset(test_data['input_ids'], test_data['attention_mask'], test_data['labels'])

    train_dataloader = DataLoader(train_dataset, sampler=RandomSampler(train_dataset), batch_size=batch_size)
    val_dataloader = DataLoader(val_dataset, sampler=SequentialSampler(val_dataset), batch_size=batch_size)

    # Model
    model_name = 'bert-base-multilingual-cased'
    print(f"Initializing model: {model_name}...")
    model = BertForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        output_attentions=False,
        output_hidden_states=False,
    )
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=learning_rate)

    # Training Loop
    for epoch_i in range(0, epochs):
        print(f'\n======== Epoch {epoch_i + 1} / {epochs} ========')
        print('Training...')
        model.train()
        total_train_loss = 0

        for step, batch in enumerate(tqdm(train_dataloader)):
            b_input_ids = batch[0].to(device)
            b_input_mask = batch[1].to(device)
            b_labels = batch[2].to(device)

            model.zero_grad()
            
            result = model(b_input_ids, 
                           token_type_ids=None, 
                           attention_mask=b_input_mask, 
                           labels=b_labels)
            
            loss = result.loss
            total_train_loss += loss.item()
            loss.backward()
            optimizer.step()

        avg_train_loss = total_train_loss / len(train_dataloader)
        print(f"  Average training loss: {avg_train_loss:.2f}")

        # Validation
        print("Running Validation...")
        model.eval()
        total_val_loss = 0

        for batch in val_dataloader:
            b_input_ids = batch[0].to(device)
            b_input_mask = batch[1].to(device)
            b_labels = batch[2].to(device)

            with torch.no_grad():
                result = model(b_input_ids, 
                               token_type_ids=None, 
                               attention_mask=b_input_mask, 
                               labels=b_labels)
            
            loss = result.loss
            total_val_loss += loss.item()

        avg_val_loss = total_val_loss / len(val_dataloader)
        print(f"  Average validation loss: {avg_val_loss:.2f}")

    # Save Model
    print(f"Saving model to {model_dir}...")
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
        
    model.save_pretrained(model_dir)
    
    # Save tokenizer as well for easy loading in App
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.save_pretrained(model_dir)
    print("Training complete.")

if __name__ == "__main__":
    train_model()
