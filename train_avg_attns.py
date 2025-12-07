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

from utils import aggregate_attention, data_from_loader, evaluate_step, get_word_attention, ids_mask_label, merge_attentions
from transformers import BertTokenizer, RobertaTokenizer, AutoTokenizer
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from torch.utils.data import DataLoader, Dataset
from torch.nn import CrossEntropyLoss
from utils import get_average_word_attention


# Define your custom attention function
def average_word_attention(word, value):
    avg = get_average_word_attention(word, value)
    return torch.tensor(avg, dtype=torch.float32)

# Define a simple Dataset class
class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        encoded = self.tokenizer(
            text, 
            max_length=self.max_length, 
            padding="max_length", 
            truncation=True, 
            return_tensors="pt"
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }

# Subclass the model to include labels and modify attention
class CustomAttentionModel(torch.nn.Module):
    def __init__(self, model_name, num_labels):
        super(CustomAttentionModel, self).__init__()
        self.model = AutoModel.from_pretrained(model_name, output_attentions=True)
        self.num_labels = num_labels
        self.classifier = torch.nn.Linear(self.model.config.hidden_size, num_labels)
        self.loss_fn = CrossEntropyLoss()
    
    def forward(self, input_ids, attention_mask, labels=None):
        # Get the outputs, including attention values
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
            return_dict=True
        )
        logits = self.classifier(outputs.last_hidden_state[:, 0, :])  # Use [CLS] token for classification
        attentions = outputs.attentions[-1]  # Last layer's attention
        
        # Modify the attentions
        batch_size, num_heads, seq_len, _ = attentions.size()
        modified_attentions = attentions.clone()  # Clone to avoid in-place modification
        for b in range(batch_size):
            for i in range(seq_len):
                token_id = input_ids[b, i].item()
                token = tokenizer.decode([token_id])
                custom_value = average_word_attention(token, attentions[b, :, i, :].mean().item())
                modified_attentions[b, :, i, :] = custom_value  # Update the clone
        
        # Replace attentions with the modified version (if needed downstream)
        attentions = modified_attentions

        # If labels are provided, compute the loss
        loss = None
        if labels is not None:
            loss = self.loss_fn(logits, labels)
        
        return {"loss": loss, "logits": logits, "attentions": attentions}
    
    def save_pretrained(self, save_directory):
        """
        Save the pretrained model and additional components to a directory.
        """
        self.model.save_pretrained(save_directory)  # Save the base model
        torch.save(self.classifier.state_dict(), f"{save_directory}/classifier.pth")  # Save the classifier weights

    @classmethod
    def from_pretrained(cls, model_name, save_directory, num_labels):
        """
        Load the pretrained model and additional components from a directory.
        """
        instance = cls(model_name, num_labels)
        instance.model = AutoModel.from_pretrained(save_directory)  # Load the base model
        instance.classifier.load_state_dict(torch.load(f"{save_directory}/classifier.pth"))  # Load classifier weights
        return instance


epochs = 20
samples_per_class = 10000
# samples_per_class = 20
# epochs = 2

random_state=42
batch_size=512
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
output_dir = f"OUTPUT/"
df = pd.read_csv("DATASET/preprocessed_reviews_3_cls_score.csv")
output_dir = f"OUTPUT/"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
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

merge_attentions()

for model_name in pretrained_models:
    words_and_attentions = []
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = CustomAttentionModel(model_name, num_labels)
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
            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            # words_and_attentions.append({f'epoch_{epoch + 1}_batch_{bc}':get_word_attention(outputs, input_ids, tokenizer)})
            loss = outputs["loss"]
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
            logits = outputs["logits"]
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

