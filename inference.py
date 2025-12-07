import json
import os
import torch
from torch.utils.data import DataLoader, Dataset

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pandas as pd
from tqdm import tqdm
from configs import ID_TO_LABEL, LABEL_TO_ID
from t import predict_sentiment
from utils import merge_attentions
from transformers import AutoTokenizer
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer
from torch.utils.data import DataLoader, Dataset
from torch.nn import CrossEntropyLoss

with open('OUTPUT/attentions.json', 'r') as f:
    models_and_attentions = json.load(f)

def get_average_word_attention(word, attention):
    pretrained_models = [
            'bert-base-uncased',
            'nlptown/bert-base-multilingual-uncased-sentiment',
            'lxyuan/distilbert-base-multilingual-cased-sentiments-student',
            ]
    avg_attention = []
    for model in models_and_attentions:

        if model not in pretrained_models:
            print(f"Skipping {model} as it is not a pre-trained model")
            continue

        models_attentions = models_and_attentions[model]

        if word in models_attentions:
            avg_attention+= models_attentions[word]
    if avg_attention:
        final_attention = sum(avg_attention) / len(avg_attention)
        final_attention = final_attention + attention
    else:
        final_attention = attention
    return final_attention


# Define your custom attention function
def average_word_attention(word, value):
    # avg = get_average_word_attention(word, value)
    return torch.tensor(value, dtype=torch.float32)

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
        self.model = AutoModel.from_pretrained(f'OUTPUT/old/bert-base-uncased/m', output_attentions=True)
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


# epochs = 20
# samples_per_class = 20000
samples_per_class = 30
epochs = 2

random_state=42
batch_size=512
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

df = pd.read_csv("DATASET/preprocessed_reviews_3_cls_score.csv")
report_dir = 'OUTPUT/pred/'
if not os.path.exists(report_dir):
    os.makedirs(report_dir)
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

all_preds = []
all_labels = []
predictions = []
word_scores = []
for sentence, label in tqdm(zip(test_texts, test_labels)):
    prd_cls, prediction, word_score = predict_sentiment(sentence, label)
    word_scores.append(word_score)
    predictions.append(prediction)
    all_preds.append(prd_cls)
    all_labels.append(label)

report = classification_report(all_labels, all_preds)
print(report)
with open(f"{report_dir}classification_report.txt", "w") as f:
    f.write(report)

output_file = f"{report_dir}word_importances.json"
with open(output_file, "w") as f:
    json.dump(word_scores, f, indent=4)

print(f"Word importances saved to {output_file}")
ped_df = pd.DataFrame(predictions)
extended_df = pd.concat([test_df, ped_df], axis=1)
extended_df.to_csv(f"{report_dir}test_predictions.csv", index=False)

