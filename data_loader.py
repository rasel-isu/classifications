"""
Data loading and preprocessing module
"""
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoTokenizer
from config import Config


class IMDBDataset(Dataset):
    """Custom Dataset for IMDB reviews"""
    
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long),
            'idx':idx,
        }


def load_imdb_data(config, add_aug_data=False, use_aug_only=False):
    """
    Load and prepare IMDB dataset
    
    Args:
        config: Configuration object
        
    Returns:
        train_loader, test_loader, tokenizer
    """
    print("Loading dataset...")

    if config.DATASET_NAME == "cardiffnlp/tweet_eval":
        dataset = load_dataset(config.DATASET_NAME, "sentiment")
    else:
        dataset = load_dataset(config.DATASET_NAME)

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME, cache_dir=config.MODEL_CACHE)

    if use_aug_only:
        df = pd.read_csv(config.AUG_DATA_PATH)
        aug_texts = df['augmented_text'].tolist()
        train_texts = aug_texts
        aug_labels = df['label'].tolist()
        train_labels = aug_labels

    else:
        train_texts = dataset[config.TRAIN_SPLIT][config.TEXT_COL_NAME]
        train_labels = dataset[config.TRAIN_SPLIT][config.LABEL_COL_NAME]
        if add_aug_data:
            df = pd.read_csv(config.AUG_DATA_PATH)
            aug_texts = df['augmented_text'].tolist()
            train_texts+=aug_texts
            aug_labels = df['label'].tolist()
            train_labels+=aug_labels
        
    print(f"Train samples: {len(train_texts)}")
    # train_texts, train_labels = train_texts[:200], train_labels[:200]
    train_dataset = IMDBDataset(train_texts, train_labels, tokenizer, config.MAX_LENGTH)
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.TRAIN_BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )


    test_texts = dataset[config.TEST_SPLIT][config.TEXT_COL_NAME]
    test_labels = dataset[config.TEST_SPLIT][config.LABEL_COL_NAME]


    print(f"Test samples: {len(test_texts)}")
    test_dataset = IMDBDataset(test_texts, test_labels, tokenizer, config.MAX_LENGTH)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.VAL_BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )


    
    
    return train_loader, test_loader, tokenizer
