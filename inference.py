"""
Inference script for making predictions with trained model
"""

import torch
from transformers import AutoTokenizer
from model import SentimentClassifier
from config import Config
import os


class SentimentPredictor:
    """Class for making sentiment predictions"""
    
    def __init__(self, model_path, device=None):
        """
        Initialize predictor
        
        Args:
            model_path: Path to saved model
            device: Device to use (None for auto-detection)
        """
        self.device = device if device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Load model
        self.model = SentimentClassifier(Config.MODEL_NAME, Config.NUM_LABELS)
        model_state_path = os.path.join(model_path, 'model.pt')
        self.model.load_state_dict(torch.load(model_state_path, map_location=self.device))
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.labels = ['Negative', 'Positive']
        
    def predict(self, text):
        """
        Predict sentiment for a single text
        
        Args:
            text: Input text
            
        Returns:
            label: Predicted label
            confidence: Prediction confidence
        """
        # Tokenize
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=Config.MAX_LENGTH,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        # Predict
        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            probabilities = torch.softmax(logits, dim=1)
            confidence, prediction = torch.max(probabilities, dim=1)
        
        label = self.labels[prediction.item()]
        confidence = confidence.item()
        
        return label, confidence
    
    def predict_batch(self, texts):
        """
        Predict sentiment for multiple texts
        
        Args:
            texts: List of input texts
            
        Returns:
            results: List of (label, confidence) tuples
        """
        results = []
        for text in texts:
            label, confidence = self.predict(text)
            results.append((label, confidence))
        return results


def main():
    """Demo inference"""
    
    # Example reviews
    reviews = [
        "This movie was absolutely fantastic! The acting was superb and the plot kept me engaged throughout.",
        "Terrible waste of time. Poor acting, weak storyline, and boring cinematography.",
        "An okay movie, nothing special but not terrible either.",
        "Best film I've seen this year! Highly recommend to everyone.",
        "I fell asleep halfway through. Very disappointing and dull."
    ]
    
    # Initialize predictor
    print("Loading model...")
    predictor = SentimentPredictor(Config.MODEL_SAVE_PATH)
    print("Model loaded successfully!\n")
    
    # Make predictions
    print("Making predictions...\n")
    print("="*80)
    
    for i, review in enumerate(reviews, 1):
        label, confidence = predictor.predict(review)
        
        print(f"\nReview {i}:")
        print(f"Text: {review}")
        print(f"Prediction: {label}")
        print(f"Confidence: {confidence:.4f}")
        print("-"*80)
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
