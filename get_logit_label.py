

import torch
from config import Config
from model import create_model
from trainer import evaluate_test_set
from utils import set_seed

set_seed(Config.RANDOM_SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
best_model = create_model(Config)
best_model = best_model.to(device)
best_model = torch.nn.DataParallel(best_model)
state_dict = torch.load(f'{Config.TEACHER_MODEL_PATH}/model.pt')
best_model.load_state_dict(state_dict)

report, accuracy, all_predictions, all_labels = evaluate_test_set('train', 
                                                                  best_model, 
                                                                  Config, 
                                                                  device)
    