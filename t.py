import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

import torch
import torch.nn.functional as F
from captum.attr import IntegratedGradients

def align_attention_shapes(computed_attention, custom_attention):
    """
    Aligns the shape of custom_attention to match computed_attention for element-wise summation.

    Args:
        computed_attention (torch.Tensor): Tensor of shape [batch_size, num_heads, seq_len, seq_len].
        custom_attention (torch.Tensor): Tensor to align.

    Returns:
        torch.Tensor: Aligned custom_attention with the same shape as computed_attention.
    """
    # Extract shapes
    batch_size, num_heads, seq_len, _ = computed_attention.shape
    custom_batch_size, custom_heads, custom_seq_len, _ = custom_attention.shape

    # Ensure batch sizes are aligned
    if custom_batch_size != batch_size:
        if custom_batch_size == 1:  # Broadcast single batch
            custom_attention = custom_attention.expand(batch_size, -1, -1, -1)
        else:
            raise ValueError(f"Batch size mismatch: {custom_batch_size} != {batch_size}")

    # Align number of heads
    if custom_heads != num_heads:
        if custom_heads == 1:  # Broadcast single head
            custom_attention = custom_attention.expand(-1, num_heads, -1, -1)
        else:
            raise ValueError(f"Number of heads mismatch: {custom_heads} != {num_heads}")

    # Align sequence lengths
    if custom_seq_len < seq_len:
        # Pad smaller tensor to match seq_len
        pad_size = seq_len - custom_seq_len
        custom_attention = F.pad(custom_attention, (0, pad_size, 0, pad_size), value=0)
    elif custom_seq_len > seq_len:
        # Truncate larger tensor to match seq_len
        custom_attention = custom_attention[..., :seq_len, :seq_len]

    return custom_attention

# Custom model class to inject attention
class CustomAttentionModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, custom_attention=None):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
            return_dict=True
        )
        attentions = outputs.attentions[-1]  # Extract computed attention

        # Replace with custom attention if provided
        if custom_attention is not None:
            # attentions = custom_attention
            custom_attention = align_attention_shapes(attentions, custom_attention)  # Align shapes
            attentions = attentions + custom_attention  # Element-wise summation

        logits = outputs.logits  # Directly use the logits for classification
        return {"logits": logits, "attentions": attentions}


def predict_sentiment(sentence, target_class):
    prediction = {}
    attentions_list = []
    logits_list = []
    max_seq_len = 0  # Track the maximum sequence length
    paths = [
        "OUTPUT/bert-base-uncased/", 
        "OUTPUT/nlptown_bert-base-multilingual-uncased-sentiment/",
        "OUTPUT/lxyuan_distilbert-base-multilingual-cased-sentiments-student/"
        ]  # Add more models as needed

    for p in paths:
        model = AutoModelForSequenceClassification.from_pretrained(p, output_attentions=True).eval()
        tokenizer = AutoTokenizer.from_pretrained(p)  # Match tokenizer to model
        inputs = tokenizer(sentence, return_tensors="pt", padding=True, truncation=True)
        with torch.no_grad():
            outputs = model(**inputs)
            attentions = outputs.attentions[-1]  # Last layer's attention
            logits = outputs.logits  # Directly use the logits for classification
            attentions_list.append(attentions)
            logits_list.append(logits)
            c = torch.argmax(logits, dim=-1).item()
            print(f"Predicted Class for {p}: {c}")
            prediction[p.replace("OUTPUT/", "")] = c

            
        # Update the maximum sequence length
        max_seq_len = max(max_seq_len, attentions.size(-1))

    # Pad or truncate attention tensors to the maximum sequence length
    padded_attentions = []
    for attention in attentions_list:
        # Calculate the current sequence length
        seq_len = attention.size(-1)

        if seq_len < max_seq_len:
            # Pad smaller tensors to the right
            pad_size = max_seq_len - seq_len
            padded_attention = F.pad(
                attention,
                (0, pad_size, 0, pad_size),  # Pad on the last two dimensions
                value=0  # Use 0 as the padding value
            )
        elif seq_len > max_seq_len:
            # Truncate larger tensors to the maximum length
            padded_attention = attention[..., :max_seq_len, :max_seq_len]
        else:
            padded_attention = attention

        padded_attentions.append(padded_attention)

    # Stack and calculate average attention
    padded_attention_stack = torch.stack(padded_attentions)
    avg_attention = torch.mean(padded_attention_stack, dim=0)

    # Average logits for initial prediction (optional)
    avg_logits = torch.mean(torch.stack(logits_list), dim=0)
    avg_class = torch.argmax(avg_logits, dim=-1)
    print(f"Initial Predicted Class (average logits): {avg_class.item()}")
    prediction['average_logits'] = avg_class.item()

    # Initialize custom model
    base_model_name = paths[0]
    base_model = AutoModelForSequenceClassification.from_pretrained(base_model_name, output_attentions=True).eval()
    base_tokenizer = AutoTokenizer.from_pretrained(base_model_name)  # Match tokenizer to base model
    inputs = base_tokenizer(sentence, return_tensors="pt", padding=True, truncation=True)

    with torch.no_grad():
        custom_model = CustomAttentionModel(base_model)
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        outputs = custom_model(
            input_ids=input_ids,
            attention_mask=inputs["attention_mask"],
            custom_attention=avg_attention
        )
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        
        # ig = IntegratedGradients(base_model)
        # attributions = ig.attribute(input_ids, target=target_class, additional_forward_args=(attention_mask,))
        # tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
        # scores = attributions[0].sum(dim=-1).detach().numpy()
        # word_scores = {token: float(score) for token, score in zip(tokens, scores) if token != '[PAD]'}

        
        final_logits = outputs["logits"]
        final_class = torch.argmax(final_logits, dim=-1)
        print(f"Final Predicted Class (with average attention): {final_class.item()}")
        prediction['average_attention'] = final_class.item()

    print("*" * 100)
    return final_class.item(), prediction, word_scores