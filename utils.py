import json
import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm

class CSVDataLoader:

    def __init__(self, data_path):
        self.data_path = data_path

    def load_data(self):
        df = pd.read_csv(self.data_path)
        return df
    
def merge_attentions():
    dir_output = 'OUTPUT/'
    model_dirs = os.listdir(f'{dir_output}/')
    words_and_attentions_file = 'words_and_attentions.json'
    attentions = {}
    for model_dir in model_dirs:
        if os.path.isdir(f'{dir_output}/{model_dir}'):
            if not os.path.exists(f'{dir_output}{model_dir}/{words_and_attentions_file}'):
                print(f'{dir_output}{model_dir}/{words_and_attentions_file} : not found')
                continue
            with open(f'{dir_output}{model_dir}/{words_and_attentions_file}', 'r') as f:
                words_and_attentions = json.load(f)
            attention = {}
            for epoch_and_batch in words_and_attentions:
                for d in epoch_and_batch:
                    if 'epoch_20' in d:
                        att = epoch_and_batch[d] 
                        for k in att:
                            if k not in attention:
                                attention[k] = [att[k]]
                            else:
                                attention[k].append(att[k])
            attentions[model_dir.replace('_', '/')] = attention

    with open('OUTPUT/attentions.json', 'w') as f:
        json.dump(attentions, f, indent=2)



def get_word_attention(outputs, input_ids, tokenizer):
    attentions = outputs["attentions"]
    last_layer_attention = attentions[-1]  # Last layer's attention
    cls_attention = last_layer_attention[0, :, 0, :] 
    cls_attention_mean = cls_attention.mean(dim=0)  # Shape: (seq_len,)
    tokens = input_ids[0].cpu().numpy()
    words, word_attention = aggregate_attention(tokens, cls_attention_mean.detach().cpu().numpy(), tokenizer)
    word_attention = [float(x) for x in word_attention]
    d  = {}
    for  word, attention in zip(words, word_attention):
        d[word] = attention
    return d
    
def aggregate_attention(input_ids, attention_scores, tokenizer):
    tokens = tokenizer.convert_ids_to_tokens(input_ids)
    words = []
    word_attention = []
    word_attention_sum = 0.0
    word_parts_count = 0

    for token, attention in zip(tokens, attention_scores):
        if not token.startswith("##"):  # Not a subword
            if word_parts_count > 0:  # Process the previous word
                word_attention.append(word_attention_sum / word_parts_count)
            words.append(token)
            word_attention_sum = attention
            word_parts_count = 1
        else:  # Subword token
            word_attention_sum += attention
            word_parts_count += 1

    if word_parts_count > 0:  # Process the last word
        word_attention.append(word_attention_sum / word_parts_count)

    return words, word_attention

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        encodings = self.tokenizer(text, truncation=True, padding="max_length", max_length=self.max_len, return_tensors="pt")
        return {
            "input_ids": encodings["input_ids"].squeeze(0),
            "attention_mask": encodings["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long)
        }
    

def data_from_loader(train_texts, train_labels, val_texts, val_labels, tokenizer, model):
    train_dataset = TextDataset(train_texts, train_labels, tokenizer)
    val_dataset = TextDataset(val_texts, val_labels, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    loss_fn = torch.nn.CrossEntropyLoss()
    return train_loader, val_loader, optimizer, loss_fn

def ids_mask_label(batch, device):
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    labels = batch["label"].to(device)
    return input_ids, attention_mask, labels

def evaluate_step(model, data_loader, device):
    model.eval()
    total_loss = 0
    val_preds = []
    val_labels = []
    with torch.no_grad():
        for batch in tqdm(data_loader, desc="Validation"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs["loss"]
            total_loss += loss.item()

            logits = outputs["logits"]
            preds = torch.argmax(logits, dim=1)
            val_preds.extend(preds.cpu().numpy())
            val_labels.extend(labels.cpu().numpy())

    val_acc = accuracy_score(val_labels, val_preds)
    val_loss = total_loss / len(data_loader) 
    print(f"Accuracy: {val_acc}")
    # print(f"Loss : {val_loss}")
    report = classification_report(val_labels, val_preds, output_dict=True)
    # print(report)
    return val_acc, val_loss, report

