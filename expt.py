import torch
from transformers import BertTokenizer, BertForSequenceClassification
from captum.attr import IntegratedGradients, visualization

# Load pre-trained BERT model and tokenizer
model_name = "bert-base-uncased"
tokenizer = BertTokenizer.from_pretrained(model_name)
model = BertForSequenceClassification.from_pretrained(model_name)
model.eval()  # Set the model to evaluation mode

# Input text and preprocessing
text = "It is important to understand which words contribute to the model's decision."
inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
input_ids = inputs["input_ids"]
attention_mask = inputs["attention_mask"]

# Define a helper function for predictions
def predict(inputs, attention_mask=None):
    outputs = model(**inputs)
    return torch.softmax(outputs.logits, dim=1)

# Define a helper function for baseline (all zeros)
def construct_baseline(input_ids):
    return torch.zeros_like(input_ids)

# Initialize Integrated Gradients
ig = IntegratedGradients(predict)

# Compute attributions
baseline = construct_baseline(input_ids)
attributions = ig.attribute(inputs=input_ids, baselines=baseline, additional_forward_args={"attention_mask": attention_mask})

# Summarize attributions for each token
attribution_scores = attributions.sum(dim=-1).squeeze(0).detach().numpy()

# Decode tokens and visualize word importance
tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze().tolist())
word_importances = list(zip(tokens, attribution_scores))

print("Word Importance Scores:")
for word, score in word_importances:
    print(f"{word}: {score}")