"""
Early stopping implementation to prevent overfitting
"""

import numpy as np


class EarlyStopping:
    """Early stopping to stop training when validation loss doesn't improve"""
    
    def __init__(self, patience=2, delta=0.001, verbose=True):
        """
        Args:
            patience (int): How many epochs to wait after last improvement
            delta (float): Minimum change to qualify as an improvement
            verbose (bool): If True, prints messages
        """
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        
    def __call__(self, val_loss):
        """
        Check if training should stop
        
        Args:
            val_loss: Validation loss for current epoch
            
        Returns:
            bool: True if training should stop
        """
        score = -val_loss
        
        if self.best_score is None:
            self.best_score = score
            self.val_loss_min = val_loss
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.val_loss_min = val_loss
            self.counter = 0
            
        return self.early_stop
