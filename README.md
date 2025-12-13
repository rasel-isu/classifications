# IMDB Sentiment Analysis with PyTorch

A complete PyTorch implementation for sentiment analysis on the IMDB movie review dataset using transformer models.

## 🌟 Features

- ✅ Custom training and testing loops (no Pytorch Trainer)
- ✅ Best model selection from Hugging Face (DistilBERT)
- ✅ Early stopping to prevent overfitting
- ✅ Classification report with detailed metrics
- ✅ Training history visualization (loss and accuracy plots)
- ✅ Model checkpointing and saving
- ✅ Reproducible results with seed setting

## 📊 Dataset

**Dataset**: `stanfordnlp/imdb`
- **Training samples**: 25,000 movie reviews
- **Test samples**: 25,000 movie reviews
- **Classes**: 2 (Negative, Positive)

## 🤖 Model

**Model**: DistilBERT (distilbert-base-uncased)
- Fast and efficient transformer model
- 66M parameters
- Excellent performance on text classification tasks
- 40% smaller and 60% faster than BERT-base

## 📁 Project Files

```
├── config.py              # Configuration and hyperparameters
├── data_loader.py         # Dataset loading and preprocessing
├── model.py               # Model architecture
├── trainer.py             # Training and evaluation functions
├── early_stopping.py      # Early stopping implementation
├── utils.py               # Utility functions (plotting, saving)
├── main.py                # Main training script
├── inference.py           # Inference script
├── requirements.txt       # Project dependencies
└── README.md             # This file
```

## 🚀 Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

## 💻 Usage

Run the training script:
```bash
python main.py
```

The script will:
1. Load the IMDB dataset
2. Initialize the DistilBERT model
3. Train for up to 5 epochs (with early stopping)
4. Save the best model based on test accuracy
5. Generate training history plots
6. Print detailed classification report

## ⚙️ Configuration

Edit `config.py` to modify:
- `MODEL_NAME`: Change the pre-trained model
- `BATCH_SIZE`: Adjust batch size (default: 16)
- `LEARNING_RATE`: Learning rate (default: 2e-5)
- `NUM_EPOCHS`: Maximum training epochs (default: 5)
- `EARLY_STOPPING_PATIENCE`: Early stopping patience (default: 2)
- `MAX_LENGTH`: Maximum sequence length (default: 512)

## 📈 Outputs

### Saved Model
- Location: `saved_models/best_model/`
- Contains: Model weights and tokenizer

### Training Plots
- Location: `plots/training_history.png`
- Shows: Loss and accuracy curves for training and testing

### Classification Report
Detailed metrics including:
- Precision
- Recall
- F1-score
- Support

## 🎯 Expected Performance

With DistilBERT, you can expect:
- **Test Accuracy**: ~92-93%
- **Training time**: ~10-15 minutes per epoch (on GPU)

## 🔧 Key Components

### Custom Training Loop
```python
def train_epoch(model, train_loader, optimizer, criterion, device, epoch, total_epochs):
    # Custom training implementation
    # Gradient clipping, progress bars, metrics tracking
```

### Custom Evaluation Loop
```python
def evaluate(model, test_loader, criterion, device, epoch=None, total_epochs=None, mode='Test'):
    # Custom evaluation implementation
    # No gradient computation, prediction collection
```

### Early Stopping
```python
early_stopping = EarlyStopping(
    patience=2,      # Stop after 2 epochs without improvement
    delta=0.001,     # Minimum improvement threshold
    verbose=True
)
```

## 📊 Making Predictions

After training, use the inference script:

```bash
python inference.py
```

Or use programmatically:
```python
from inference import SentimentPredictor

predictor = SentimentPredictor('saved_models/best_model/')
label, confidence = predictor.predict("This movie is amazing!")
print(f"Sentiment: {label}, Confidence: {confidence:.2f}")
```

## 🛠️ Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers
- Datasets
- scikit-learn
- matplotlib
- tqdm

## 📝 License

This project is for educational purposes.

## 🙏 Acknowledgments

- Stanford NLP Group for the IMDB dataset
- Hugging Face for transformers library
- DistilBERT authors for the efficient model
