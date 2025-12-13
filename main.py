"""
Main training script for IMDB sentiment analysis
"""

from copy import deepcopy
import torch
import torch.nn as nn
import os

from config import Config
from data_loader import load_imdb_data
from model import create_model
from trainer import evaluate_test_set, train_epoch, evaluate, print_classification_report
from early_stopping import EarlyStopping
from utils import save_model, plot_training_history, set_seed, count_parameters
from peft import get_peft_model, LoraConfig, TaskType


def main(start_training_init_model, use_aug_only):
    """Main training function"""

    set_seed(Config.RANDOM_SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"\n{'='*70}")
    print(f"Using device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*70}\n")
    
    # Load data
    if start_training_init_model:
        train_loader, test_loader, tokenizer = load_imdb_data(Config, add_aug_data=False)
    elif use_aug_only:
        train_loader, test_loader, tokenizer = load_imdb_data(Config, use_aug_only=True)
    else:
        train_loader, test_loader, tokenizer = load_imdb_data(Config, add_aug_data=True)

    # Create model
    model = create_model(Config)
    model = model.to(device)
    model = torch.nn.DataParallel(model)

    if not start_training_init_model:
        print('Loading intially tarined model........')
        model_path = f'{Config.INITIAL_MODEL_PATH}/model.pt'
        state_dict_initial_model = torch.load(model_path)
        model.load_state_dict(state_dict_initial_model)

    # if USE_LORA:
    #     print('Using LORA....')
    #     lora_config = LoraConfig(
    #     r=8,
    #     lora_alpha=16,
    #     target_modules=["q_lin", "v_lin"], 
    #     lora_dropout=0.05,
    #     bias="none",
    #     task_type=TaskType.SEQ_CLS 
    # )
    #     model = get_peft_model(model, lora_config)
    
    # num_params = count_parameters(model)
    # print(f"Total trainable parameters: {num_params:,}\n")



    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Config.LEARNING_RATE,
        weight_decay=Config.WEIGHT_DECAY
    )
    if start_training_init_model:
        Config.EARLY_STOPPING_PATIENCE = 5
    

    early_stopping = EarlyStopping(
        patience=Config.EARLY_STOPPING_PATIENCE,
        delta=Config.EARLY_STOPPING_DELTA,
        verbose=True
    )
    
    # Training history
    train_losses = []
    test_losses = []
    train_accs = []
    test_accs = []
    best_test_acc = 0.0

    print(f"{'='*70}\n")
    

    for epoch in range(1, Config.NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{Config.NUM_EPOCHS}")
        print("-" * 70)
        

        train_loss, train_acc = train_epoch(
            model, train_loader, optimizer, criterion, 
            device, epoch, Config.NUM_EPOCHS
        )
    
        test_loss, test_acc, test_predictions, test_labels = evaluate(
            model, test_loader, criterion, device,
            epoch, Config.NUM_EPOCHS, mode='Test'
        )

        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        

        print(f"\nEpoch {epoch} Results:")
        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
        print(f"  Test Loss:  {test_loss:.4f} | Test Acc:  {test_acc:.4f}")
        
        
        if test_acc > best_test_acc:
            the_best_epoch = epoch
            best_test_acc = test_acc
            print(f"\n✓ New best model! Test Accuracy: {best_test_acc:.4f}")
            save_model(model, tokenizer, Config.MODEL_SAVE_PATH)
            best_model = deepcopy(model)

        if early_stopping(test_loss):
            print(f"\nEarly stopping triggered after epoch {epoch}")
            break
        
        print("-" * 70)



    
    print(f"\n{'='*70}")
    print("Training completed!")
    print(f"Best Test Accuracy: {best_test_acc:.4f}")
    print(f"{'='*70}\n")
    
    # Plot training history
    plot_training_history(
        train_losses, test_losses, train_accs, test_accs,
        Config.PLOTS_SAVE_PATH
    )

    
    best_model = create_model(Config)
    best_model = best_model.to(device)
    best_model = torch.nn.DataParallel(best_model)
    state_dict = torch.load(f'{Config.MODEL_SAVE_PATH}/model.pt')
    best_model.load_state_dict(state_dict)

    # the_best_epoch = 3

    if start_training_init_model:
        report, accuracy, all_predictions, all_labels = evaluate_test_set('train', best_model, Config, device)
        with open(f'{Config.MODEL_SAVE_PATH}/report_on_train_set.txt', 'w') as f:
            f.write(report + f'\n\nbest epoch : {the_best_epoch}')

    report, accuracy, all_predictions, all_labels = evaluate_test_set('test', best_model, Config, device)
    with open(f'{Config.MODEL_SAVE_PATH}/report.txt', 'w') as f:
        f.write(report + f'\n\nbest epoch : {the_best_epoch}')

    print(f"\nModel saved to: {Config.MODEL_SAVE_PATH}")
    print(f"Plots saved to: {Config.PLOTS_SAVE_PATH}")


if __name__ == "__main__":

    # main(start_training_init_model=True, use_aug_only=False)
    
    main(start_training_init_model=False, use_aug_only=False)
    
    # main(start_training_init_model=False, use_aug_only=True)
    
