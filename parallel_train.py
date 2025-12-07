import json
import torch
from torch.utils.data import DataLoader, Dataset

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd
from tqdm import tqdm
from configs import LABEL_TO_ID
from modeling import CustomBertForSequenceClassification, Modeling
from utils import TextDataset, aggregate_attention, data_from_loader, get_word_attention, ids_mask_label

df = pd.read_csv("DATASET/preprocessed_reviews.csv").sample(900, random_state=42)
df['label'] = df['label'].map(LABEL_TO_ID)
texts = df['Text'].tolist()
labels = df['label'].tolist()

train_texts, test_texts, train_labels, test_labels = train_test_split(texts, labels, test_size=0.2, random_state=42)
train_texts, val_texts, train_labels, val_labels = train_test_split(train_texts, train_labels, test_size=0.2, random_state=42)

modeling = Modeling()
models = modeling.get_models()
m1, m2, m3 = models
loaders = []
for model in models:
    model_name, tokenizer, model, custom_model = model
    loaders.append(data_from_loader(train_texts, train_labels, val_texts, val_labels, tokenizer, model))

epochs = 2
for epoch in range(epochs):
    words_and_attentions = []
    m1[2].train()
    m2[2].train()
    m3[2].train()  

    total_loss1, total_loss2, total_loss3 = 0, 0, 0
    total_losses = [0,0,0]
    for batch1, batch2, batch3 in zip(loaders[0][0], loaders[1][0], loaders[2][0]):
        for loader in loaders:
            loader[2].zero_grad()

        ids_mask_label_list = []
        for b in [batch1, batch2, batch3]:
            ids_mask_label_list.append(ids_mask_label(b, modeling.device))

        # Forward pass
        outputs_list = []
        for ids_mask_label in ids_mask_label_list:
            input_ids, attention_mask, labels = ids_mask_label
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            words_and_attentions.append(get_word_attention(outputs, input_ids, tokenizer))
            outputs_list.append(outputs)

        # Compute loss
        for outputs, loader, total_loss in zip(outputs_list, loaders, total_losses):
            loss = outputs["loss"]
            loss.backward()
            loader[2].step()
            total_loss += loss.item()

    for total_loss in total_losses:
        print(f"Epoch {epoch + 1} Loss: {total_loss / len(loaders[0][0])}")

#     # Validation
#     model.eval()
#     val_preds = []
#     val_labels = []
#     with torch.no_grad():
#         for batch in val_loader:
#             input_ids = batch["input_ids"].to(device)
#             attention_mask = batch["attention_mask"].to(device)
#             labels = batch["label"].to(device)

#             outputs = model(input_ids, attention_mask=attention_mask)
#             logits = outputs.logits
#             preds = torch.argmax(logits, dim=1)


#             val_preds.extend(preds.cpu().numpy())
#             val_labels.extend(labels.cpu().numpy())

#     val_acc = accuracy_score(val_labels, val_preds)
#     print(f"Validation Accuracy: {val_acc}")

# # Save the model
# with open("OUTPUT/texts.json", "w") as f:
#     json.dump(texts, f, indent=2)

# with open(f"OUTPUT/{pretrained_model.replace('/', '_')}_words_and_attentions.json", "w") as f:
#     json.dump(words_and_attentions, f, indent=2)

# model.save_pretrained("OUTPUT/finetuned_model")
# tokenizer.save_pretrained("OUTPUT/finetuned_model")
