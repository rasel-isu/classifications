from transformers.models.bert.modeling_bert import BertForSequenceClassification, BertSelfAttention, BertConfig
from transformers.models.roberta.modeling_roberta import RobertaSelfAttention
from transformers import AutoTokenizer, AutoModelForSequenceClassification

import torch
import torch.nn.functional as F
from transformers import BertTokenizer, BertForSequenceClassification, RobertaTokenizer, RobertaForSequenceClassification, XLMRobertaForSequenceClassification

# from utils import get_average_word_attention

# # Custom Self-Attention class
# class CustomBertSelfAttention(BertSelfAttention):
#     def forward(
#         self,
#         hidden_states,
#         attention_mask=None,
#         head_mask=None,
#         encoder_hidden_states=None,
#         encoder_attention_mask=None,
#         past_key_value=None,
#         output_attentions=False,
#     ):
#         # Standard self-attention computations
#         mixed_query_layer = self.query(hidden_states)

#         if self.is_decoder:
#             key_layer = self.transpose_for_scores(self.key(hidden_states))
#             value_layer = self.transpose_for_scores(self.value(hidden_states))
#         else:
#             key_layer = self.transpose_for_scores(self.key(hidden_states))
#             value_layer = self.transpose_for_scores(self.value(hidden_states))

#         query_layer = self.transpose_for_scores(mixed_query_layer)

#         attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2)) / self.attention_head_size**0.5
#         if attention_mask is not None:
#             attention_scores += attention_mask

#         # Modify attention 
#         attention_probs = F.softmax(attention_scores, dim=-1)
#         attention_probs = attention_probs * 2  # Modify attention here
#         attention_probs = self.dropout(attention_probs)

#         # Apply head mask if present
#         if head_mask is not None:
#             attention_probs = attention_probs * head_mask

#         context_layer = torch.matmul(attention_probs, value_layer)

#         context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
#         new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
#         context_layer = context_layer.view(new_context_layer_shape)

#         outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)
#         return outputs

class CustomBertSelfAttention(BertSelfAttention):
    def forward(
        self,
        hidden_states,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        output_attentions=False,
        input_ids=None,  # Pass input IDs for token decoding
        tokenizer=None,  # Pass tokenizer for decoding tokens
    ):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Move hidden_states and model parameters to the same device
        hidden_states = hidden_states.to(device)
        self.query = self.query.to(device)
        self.key = self.key.to(device)
        self.value = self.value.to(device)

        # Standard self-attention computations
        mixed_query_layer = self.query(hidden_states)

        if self.is_decoder:
            key_layer = self.transpose_for_scores(self.key(hidden_states))
            value_layer = self.transpose_for_scores(self.value(hidden_states))
        else:
            key_layer = self.transpose_for_scores(self.key(hidden_states))
            value_layer = self.transpose_for_scores(self.value(hidden_states))

        query_layer = self.transpose_for_scores(mixed_query_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2)) / self.attention_head_size**0.5
        if attention_mask is not None:
            attention_scores += attention_mask

        # Apply softmax to calculate attention probabilities
        attention_probs = F.softmax(attention_scores, dim=-1)

        # Apply custom logic to modify attention
        if input_ids is not None:
            print("Modifying attention with custom function...")
        if input_ids is not None and tokenizer is not None:
            attention_probs = self.modify_attention_with_custom_function(
                attention_probs, input_ids, tokenizer
            )

        attention_probs = self.dropout(attention_probs)

        # Apply head mask if present
        if head_mask is not None:
            attention_probs = attention_probs * head_mask

        context_layer = torch.matmul(attention_probs, value_layer)

        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(new_context_layer_shape)

        outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)
        return outputs

    def modify_attention_with_custom_function(self, attention_probs, input_ids, tokenizer):
        """
        Modify attention scores using the custom `average_word_attention` function.
        """
        batch_size, num_heads, seq_len, _ = attention_probs.size()

        # Decode input IDs into tokens
        tokens = [
            tokenizer.convert_ids_to_tokens(input_ids[b].cpu().tolist())
            for b in range(batch_size)
        ]

        # Iterate over batch and sequence length
        for b in range(batch_size):
            for s in range(seq_len):
                token = tokens[b][s]  # Get token string
                for h in range(num_heads):
                    # Apply the custom function to modify attention
                    attention_probs[b, h, s, :] = get_average_word_attention(
                        token, attention_probs[b, h, s, :].mean().item()
                    )

        return attention_probs

# Custom Bert Model for Sequence Classification
class CustomBertForSequenceClassification(BertForSequenceClassification):
    def __init__(self, config):
        super().__init__(config)
        for layer in self.bert.encoder.layer:
            layer.attention.self = CustomBertSelfAttention(config)

            

class CustomRobertaSelfAttention(RobertaSelfAttention):
    def forward(
        self,
        hidden_states,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        output_attentions=False,
    ):
        # Standard self-attention computations
        mixed_query_layer = self.query(hidden_states)

        if self.is_decoder:
            key_layer = self.transpose_for_scores(self.key(hidden_states))
            value_layer = self.transpose_for_scores(self.value(hidden_states))
        else:
            key_layer = self.transpose_for_scores(self.key(hidden_states))
            value_layer = self.transpose_for_scores(self.value(hidden_states))

        query_layer = self.transpose_for_scores(mixed_query_layer)

        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2)) / self.attention_head_size**0.5
        if attention_mask is not None:
            attention_scores += attention_mask

        # Modify attention by multiplying by 2
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = attention_probs * 2  # Modify attention here
        attention_probs = self.dropout(attention_probs)

        # Apply head mask if present
        if head_mask is not None:
            attention_probs = attention_probs * head_mask

        context_layer = torch.matmul(attention_probs, value_layer)

        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(new_context_layer_shape)

        outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)
        return outputs

class CustomRobertaForSequenceClassification(RobertaForSequenceClassification):
    def __init__(self, config):
        super().__init__(config)
        for layer in self.bert.encoder.layer:
            layer.attention.self = CustomRobertaSelfAttention(config)

class CustomAutoModelForSequenceClassification(AutoModelForSequenceClassification):
    def __init__(self, config):
        super().__init__(config)
        for layer in self.bert.encoder.layer:
            layer.attention.self = CustomRobertaSelfAttention(config)

class Modeling():
    def __init__(self, model_name, num_labels):
        self.model_name = model_name
        self.num_labels = num_labels
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_model_and_tokenizer(self, model_name):
        tokenizer = BertTokenizer.from_pretrained(model_name)
        model = BertForSequenceClassification.from_pretrained(model_name, num_labels=len(set(self.num_labels)))
        custom_model = CustomBertForSequenceClassification.from_pretrained(model_name, num_labels=len(set(self.num_labels)))
        model.config.output_attentions = True
        model.to(self.device)
        custom_model.to(self.device)
        return tokenizer, model, custom_model
    
    def models(self):
        pretrained_models = [
            'bert-base-uncased',
            'nlptown/bert-base-multilingual-uncased-sentiment',
            "finiteautomata/bertweet-base-sentiment-analysis"
            ]
        models = []
        for model_name in pretrained_models:
            tokenizer, model, custom_model = self.load_model_and_tokenizer(model_name)
            models.append(model_name, tokenizer, model, custom_model)
        return models

        
