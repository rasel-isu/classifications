import os

class Config:

    # def __init__(self, start_training_init_model, use_aug_only):
    #     self.start_training_init_model = start_training_init_model
    #     self.use_aug_only = use_aug_only
        
        
    # Data settings
    DATASET_CACHE = 'DATASET/'
    DATASET_NAME = "stanfordnlp/imdb"
    # DATASET_NAME = "sh0416/mr"
    # DATASET_NAME = "cardiffnlp/tweet_eval"
    # DATASET_NAME = "stanfordnlp/sst2"

    if DATASET_NAME == "stanfordnlp/sst2":
        TEXT_COL_NAME = 'sentence'
    else:
        TEXT_COL_NAME = 'text'

    LABEL_COL_NAME = 'label'
    


    MAX_LENGTH = 256
    TRAIN_SPLIT = "train"
    TEST_SPLIT = "test"
    
    # Model settings - Using DistilBERT for efficiency and performance
    MODEL_CACHE = 'OUTPUT/MODELS/'
    # MODEL_NAME = "distilbert-base-uncased"  # Fast, accurate, and efficient
    MODEL_NAME = "microsoft/deberta-v3-large"
    NUM_LABELS = 2
    
    # Training settings
    TRAIN_BATCH_SIZE = 128
    VAL_BATCH_SIZE = 256
    LEARNING_RATE = 2e-5
    NUM_EPOCHS = 50
    WEIGHT_DECAY = 0.01
    WARMUP_STEPS = 500
    
    # Early stopping
    EARLY_STOPPING_PATIENCE = 3
    EARLY_STOPPING_DELTA = 0.000
    
    # Paths
    
    exp_path = f"{DATASET_NAME.replace('/', '_')}"
    os.makedirs(f"OUTPUT/saved_models/{exp_path}/", exist_ok=True)
    INITIAL_MODEL_PATH = f"OUTPUT/saved_models/{exp_path}/best_model_init_model"
    MODEL_SAVE_PATH = f"OUTPUT/saved_models/{exp_path}/best_model"
    PLOTS_SAVE_PATH = f"OUTPUT/saved_models/{exp_path}/best_model"
    AUG_DATA_PATH = f"OUTPUT/saved_models/{exp_path}/best_model_init_model/incorrect_prediction_train_augmented_10_.csv"
    TEACHER_MODEL_PATH = 'OUTPUT/saved_models/stanfordnlp_imdb/best_model_deberta-v3-large'

    
    # Device
    DEVICE = "cuda" if __name__ == "__main__" else "cpu"
    
    # Logging
    LOG_INTERVAL = 100
    
    # Random seed for reproducibility
    RANDOM_SEED = 42
