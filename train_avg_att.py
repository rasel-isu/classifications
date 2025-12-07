import json
import os
import torch
from torch.utils.data import DataLoader, Dataset

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pandas as pd
from tqdm import tqdm
from configs import ID_TO_LABEL, LABEL_TO_ID
from modeling import CustomAutoModelForSequenceClassification, CustomBertForSequenceClassification, CustomBertSelfAttention, CustomRobertaForSequenceClassification
from transformers import BertTokenizer, BertForSequenceClassification, RobertaTokenizer, RobertaForSequenceClassification, AutoModelForSequenceClassification

from utils import TextDataset, aggregate_attention, data_from_loader, evaluate_step, get_word_attention, ids_mask_label
from transformers import BertTokenizer, RobertaTokenizer, AutoTokenizer

# epochs = 20
# samples_per_class = 20792
samples_per_class = 20
epochs = 2

random_state=42
batch_size=512
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


output_dir = f"OUTPUT/avg_att_models/"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

df = pd.read_csv("DATASET/preprocessed_reviews.csv")
print(df['label'].value_counts())

balanced_df = df.groupby('label', group_keys=False).apply(lambda x: x.sample(samples_per_class, random_state=random_state))
# Shuffle the data (optional, to mix the classes)
df = balanced_df.sample(frac=1, random_state=random_state).reset_index(drop=True)
print(df['label'].value_counts())

df['label'] = df['label'].map(LABEL_TO_ID)
texts = df['Text'].tolist()
labels = df['label'].tolist()


train_texts, test_texts, train_labels, test_labels = train_test_split(texts, labels, test_size=0.2, random_state=random_state)
test_df = pd.DataFrame({'Text': test_texts, 'label': test_labels})
test_df['label'] = test_df['label'].map(ID_TO_LABEL)

train_texts, val_texts, train_labels, val_labels = train_test_split(train_texts, train_labels, test_size=0.2, random_state=random_state)
num_labels = len(set(train_labels))

pretrained_models = [
            'bert-base-uncased',
            # "finiteautomata/bertweet-base-sentiment-analysis",
            # 'cardiffnlp/twitter-roberta-base-sentiment-latest',
            # 'nlptown/bert-base-multilingual-uncased-sentiment',
            # 'Moritz-Pfeifer/CentralBankRoBERTa-sentiment-classifier',
            # 'cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual',
            # 'lxyuan/distilbert-base-multilingual-cased-sentiments-student',
            # 'cardiffnlp/twitter-roberta-base-sentiment',
            # 'Cloudy1225/stackoverflow-roberta-base-sentiment',
            # 'mrm8488/distilroberta-finetuned-financial-news-sentiment-analysis',
            # 'pysentimiento/robertuito-sentiment-analysis'
            ]


for model_name in pretrained_models:
    words_and_attentions = []
    try:
        tokenizer = BertTokenizer.from_pretrained(model_name)
        # model = CustomBertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels, ignore_mismatched_sizes=True)
        model = BertForSequenceClassification.from_pretrained(model_name, num_labels=num_labels, ignore_mismatched_sizes=True)
    except Exception as e:
        print(f"\n\n\n{model_name}\n")
        print(f"Error loading tokenizer for {model_name}: {e}")
        continue
        # try:
        #     tokenizer = RobertaTokenizer.from_pretrained(model_name)
        #     model = CustomRobertaForSequenceClassification.from_pretrained(model_name, num_labels=num_labels, ignore_mismatched_sizes=True)
        #     # model = RobertaForSequenceClassification.from_pretrained(model_name, num_labels=num_labels, ignore_mismatched_sizes=True)
        # except Exception as e:
        #     try:
        #         tokenizer = AutoTokenizer.from_pretrained(model_name)
        #         model = CustomAutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels, ignore_mismatched_sizes=True)
        #         # model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels, ignore_mismatched_sizes=True)
        #     except Exception as e:
        #         print(f"\n\n\n{model_name}\n")
        #         print(f"Error loading tokenizer for {model_name}: {e}")
        #         continue

    model.config.output_attentions = True
    model.to(device)
    train_dataset = TextDataset(train_texts, train_labels, tokenizer)
    val_dataset = TextDataset(val_texts, val_labels, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    loss_fn = torch.nn.CrossEntropyLoss()
    epochs_and_acc = []
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        bc = 0
        for batch in tqdm(train_loader, desc=f"Training Epoch {epoch + 1}"):
            bc += 1
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            # Replace the attention mechanism
            for layer in model.bert.encoder.layer:
                layer.attention.self = CustomBertSelfAttention(model.config)
            outputs = model(
                        input_ids=input_ids,  # Pass input_ids explicitly
                        attention_mask=attention_mask,
                        labels=labels,
                    )

            words_and_attentions.append({f'epoch_{epoch + 1}_batch_{bc}':get_word_attention(outputs, input_ids, tokenizer)})
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch + 1} Loss: {total_loss / len(train_loader)}")

        train_acc, train_loss, train_report = evaluate_step(model, train_loader, device)
        val_acc, val_loss, val_report = evaluate_step(model, val_loader, device)
        epochs_and_acc.append({
            'epoch': epoch + 1, 
            'train_acc': train_acc, 
            'train_loss': train_loss, 
            'train_report': train_report,
            'val_acc': val_acc, 
            'val_loss': val_loss, 
            'val_report': val_report
            })
        
    report_dir = f"{output_dir}{model_name.replace('/', '_')}/"
    if not os.path.exists(report_dir):  
        os.makedirs(report_dir)
    
    with open(f"{report_dir}words_and_attentions.json", "w") as f:
        json.dump(words_and_attentions, f, indent=2)
    with open(f"{report_dir}epochs_and_acc.json", "w") as f:
        json.dump(epochs_and_acc, f, indent=2)

    model.save_pretrained(f"{report_dir}l")
    tokenizer.save_pretrained(f"{report_dir}")

    test_dataset = TextDataset(test_texts, test_labels, tokenizer)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_df[model_name] = all_preds
    test_df[model_name] = test_df[model_name].map(ID_TO_LABEL)
    report = classification_report(all_labels, all_preds)
    print(report)
    with open(f"{report_dir}classification_report.txt", "w") as f:
        f.write(report)

test_df.to_csv(f"{output_dir}test_predictions.csv", index=False)

