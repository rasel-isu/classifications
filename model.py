"""
Model architecture for sentiment classification
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoConfig
from config import Config


class SentimentClassifier(nn.Module):
    """
    Sentiment Classification Model using pre-trained transformer
    """
    
    def __init__(self, model_name, num_labels, dropout=0.3, cache_dir=''):
        super(SentimentClassifier, self).__init__()
        
        self.bert = AutoModel.from_pretrained(model_name,cache_dir=cache_dir)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

        self.bert_config = AutoConfig.from_pretrained(model_name,cache_dir=cache_dir)
        self.config = self.bert_config

    def forward(self, input_ids, attention_mask):
        """
        Forward pass
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            
        Returns:
            logits: Classification logits
        """
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Use [CLS] token representation
        pooled_output = outputs.last_hidden_state[:, 0, :]
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        return logits


def create_model(config):
    """
    Create and initialize the model
    
    Args:
        config: Configuration object
        
    Returns:
        model: Initialized model
    """
    print(f"Creating model: {config.MODEL_NAME}")
    model = SentimentClassifier(
        model_name=config.MODEL_NAME,
        num_labels=config.NUM_LABELS,
        cache_dir=config.MODEL_CACHE,
    )
    
    return model
