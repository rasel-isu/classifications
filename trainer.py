"""
Training and evaluation functions
"""

import torch
from torch import log_softmax
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import classification_report, accuracy_score
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import AutoTokenizer

from data_loader import IMDBDataset

def train_epoch(model, train_loader, optimizer, criterion, device, epoch, total_epochs):
    """
    Train model for one epoch
    
    Args:
        model: Model to train
        train_loader: Training data loader
        optimizer: Optimizer
        criterion: Loss function
        device: Device to use
        epoch: Current epoch number
        total_epochs: Total number of epochs
        
    Returns:
        avg_loss: Average training loss
        accuracy: Training accuracy
    """
    model.train()
    total_loss = 0
    correct_predictions = 0
    total_samples = 0
    
    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch}/{total_epochs} [Train]')
    
    for batch in progress_bar:
        # Move batch to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        # Zero gradients
        optimizer.zero_grad()
        
        # Forward pass
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Update weights
        optimizer.step()
        
        # Calculate accuracy
        predictions = torch.argmax(logits, dim=1)
        correct_predictions += (predictions == labels).sum().item()
        total_samples += labels.size(0)
        total_loss += loss.item()
        
        # Update progress bar
        current_loss = total_loss / (progress_bar.n + 1)
        current_acc = correct_predictions / total_samples
        progress_bar.set_postfix({
            'loss': f'{current_loss:.4f}',
            'acc': f'{current_acc:.4f}'
        })
    
    avg_loss = total_loss / len(train_loader)
    accuracy = correct_predictions / total_samples
    
    return avg_loss, accuracy


def evaluate(model, test_loader, criterion, device, epoch=None, total_epochs=None, mode='Test'):
    """
    Evaluate model on test/validation set
    
    Args:
        model: Model to evaluate
        test_loader: Test data loader
        criterion: Loss function
        device: Device to use
        epoch: Current epoch (optional)
        total_epochs: Total epochs (optional)
        mode: 'Test' or 'Val'
        
    Returns:
        avg_loss: Average test loss
        accuracy: Test accuracy
        all_predictions: All predictions
        all_labels: All true labels
    """
    model.eval()
    total_loss = 0
    all_predictions = []
    all_labels = []
    
    desc = f'Epoch {epoch}/{total_epochs} [{mode}]' if epoch else f'{mode}'

    progress_bar = tqdm(test_loader, desc=desc)
    
    with torch.no_grad():
        for batch in progress_bar:
            # Move batch to device
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            
            
            # Forward pass
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            
            
            # Get predictions
            predictions = torch.argmax(logits, dim=1)


            
            # Store predictions and labels
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            total_loss += loss.item()
            
            # Update progress bar
            current_loss = total_loss / (progress_bar.n + 1)
            progress_bar.set_postfix({'loss': f'{current_loss:.4f}'})
    
    avg_loss = total_loss / len(test_loader)
    accuracy = accuracy_score(all_labels, all_predictions)
    
    return avg_loss, accuracy, all_predictions, all_labels

def evaluate_test_set(split_name, model, config, device):
    
    dataset = load_dataset(config.DATASET_NAME)
    test_texts = dataset[split_name][config.TEXT_COL_NAME]
    test_labels = dataset[split_name][config.LABEL_COL_NAME]
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME, cache_dir=config.MODEL_CACHE)
    test_dataset = IMDBDataset(test_texts, test_labels, tokenizer, config.MAX_LENGTH)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.VAL_BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    model.eval()
    all_logits = []
    all_predictions = []
    all_labels = []
    texts = []
    progress_bar = tqdm(test_loader, desc='testing..')
    with torch.no_grad():
        for batch in progress_bar:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            logits = model(input_ids, attention_mask)
            all_logits.extend(log_softmax(logits, dim=1).cpu().tolist())
            predictions = torch.argmax(logits, dim=1)
            all_predictions.extend([int(p) for p in predictions.cpu()])
            all_labels.extend([int(l) for l in labels.cpu()])
            idx_list = batch['idx'].cpu().numpy().tolist()
            for idx in idx_list:
                text = str(test_dataset.texts[idx])
                texts.append(text)
    accuracy = accuracy_score(all_labels, all_predictions)
    report = print_classification_report(all_labels, all_predictions)

    # save incorrect
    if len(texts) != len(all_labels) and len(texts) != len(all_predictions):
        raise ValueError(f'texts : {len(texts)}, labels : {len(all_labels)}, predictions : {len(all_predictions)}')
    incorrect_pred = []
    all_data = []
    for text, label, pred in zip(texts, all_labels, all_predictions):
        d = {'text':text, 'label':label, 'prediction':pred, 'logits':all_logits}
        all_data.append(d)
        if label != pred:
            incorrect_pred.append(d)

    pd.DataFrame(all_data).to_csv(f'{config.MODEL_SAVE_PATH}/prediction_{split_name}.csv')
    pd.DataFrame(incorrect_pred).to_csv(f'{config.MODEL_SAVE_PATH}/incorrect_prediction_{split_name}.csv')

    return report, accuracy, all_predictions, all_labels

def print_classification_report(y_true, y_pred):
    """
    Print detailed classification report
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
    """
    print("\n" + "="*70)
    print("CLASSIFICATION REPORT")
    print("="*70)
    
    target_names = ['Negative', 'Positive']
    report = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    print(report)
    print("="*70 + "\n")
    return report
