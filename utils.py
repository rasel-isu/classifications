"""
Utility functions for saving models and plotting results
"""

import os
import torch
import matplotlib.pyplot as plt
import numpy as np


def save_model(model, tokenizer, save_path):
    """
    Save model and tokenizer
    
    Args:
        model: Model to save
        tokenizer: Tokenizer to save
        save_path: Path to save the model
    """
    os.makedirs(save_path, exist_ok=True)
    
    # Save model state
    model_path = os.path.join(save_path, 'model.pt')
    torch.save(model.state_dict(), model_path)
    
    # Save tokenizer
    tokenizer.save_pretrained(save_path)
    
    print(f"Model saved to: {save_path}")


def load_model(model, save_path, device):
    """
    Load saved model
    
    Args:
        model: Model architecture
        save_path: Path to load the model from
        device: Device to load the model to
        
    Returns:
        model: Loaded model
    """
    model_path = os.path.join(save_path, 'model.pt')
    model.load_state_dict(torch.load(model_path, map_location=device))
    print(f"Model loaded from: {save_path}")
    return model


def plot_training_history(train_losses, test_losses, train_accs, test_accs, save_path):
    """
    Plot and save training history
    
    Args:
        train_losses: List of training losses
        test_losses: List of test losses
        train_accs: List of training accuracies
        test_accs: List of test accuracies
        save_path: Path to save the plot
    """
    os.makedirs(save_path, exist_ok=True)
    
    epochs = range(1, len(train_losses) + 1)
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Plot losses
    ax1.plot(epochs, train_losses, 'b-o', label='Training Loss', linewidth=2, markersize=8)
    ax1.plot(epochs, test_losses, 'r-s', label='Test Loss', linewidth=2, markersize=8)
    ax1.set_title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(epochs)
    
    # Plot accuracies
    ax2.plot(epochs, train_accs, 'b-o', label='Training Accuracy', linewidth=2, markersize=8)
    ax2.plot(epochs, test_accs, 'r-s', label='Test Accuracy', linewidth=2, markersize=8)
    ax2.set_title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy', fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(epochs)
    ax2.set_ylim([0, 1])
    
    plt.tight_layout()
    
    # Save plot
    plot_file = os.path.join(save_path, 'training_history.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to: {plot_file}")
    
    plt.close()


def set_seed(seed):
    """
    Set random seed for reproducibility
    
    Args:
        seed: Random seed value
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    
    # For deterministic behavior (may impact performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def count_parameters(model):
    """
    Count trainable parameters in model
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
