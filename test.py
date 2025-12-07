import json
import os
import pandas as pd

from configs import ID_TO_LABEL


# from utils import average_word_attention

# attention = average_word_attention('recommended', 0.01116020871400833)
# print(attention)


# # store all attention weights in a file
# dir_output = 'OUTPUT/'
# model_dirs = os.listdir(f'{dir_output}/')
# words_and_attentions_file = 'words_and_attentions.json'

# attentions = {}
# for model_dir in model_dirs:
#     if os.path.isdir(f'{dir_output}/{model_dir}'):
#         with open(f'{dir_output}/{model_dir}/{words_and_attentions_file}', 'r') as f:
#             words_and_attentions = json.load(f)

#         attention = {}
#         for epoch_and_batch in words_and_attentions:
#             for d in epoch_and_batch:
#                 if 'epoch_20' in d:
#                     att = epoch_and_batch[d] 
#                     for k in att:
#                         if k not in attention:
#                             attention[k] = [att[k]]
#                         else:
#                             attention[k].append(att[k])

#         attentions[model_dir.replace('_', '/')] = attention

# with open('OUTPUT/attentions.json', 'w') as f:
#     json.dump(attentions, f, indent=2)
        


# # check overfitting
# dir_output = 'OUTPUT/'
# model_dirs = os.listdir(f'{dir_output}/')
# file_epochs_and_acc = 'epochs_and_acc.json'
# for model_dir in model_dirs:
#     if os.path.isdir(f'{dir_output}/{model_dir}'):
#         with open(f'{dir_output}/{model_dir}/{file_epochs_and_acc}', 'r') as f:
#             epochs_and_acc = json.load(f)
#         print(f"Model: {model_dir}")
#         acc = []
#         for epoch in epochs_and_acc:
#             acc.append(round(epoch['val_acc'], 2))
#         print(acc)



# predictions = pd.read_csv('OUTPUT/pred/test_predictions.csv')
# models = [
#             'bert-base-uncased/',
#             'nlptown_bert-base-multilingual-uncased-sentiment/',
#             'lxyuan_distilbert-base-multilingual-cased-sentiments-student/',
#             'average_logits',
#             'average_attention'
#             ]
# for model in models:
#     correct = 0
#     for _, row in predictions.iterrows():
#         label = row['label']
#         dr = row.iloc[2:].to_dict()
#         p = ID_TO_LABEL[dr[model]]
#         if p == label:
#             correct += 1
#     print(f"Accuracy: {correct/len(predictions)}")


# # ensemble accuracy

# predictions = pd.read_csv('OUTPUT/test_predictions.csv')
# pretrained_models = [
#             'bert-base-uncased',
#             'nlptown/bert-base-multilingual-uncased-sentiment',
#             'lxyuan/distilbert-base-multilingual-cased-sentiments-student',
#             ]
# correct = 0
# for _, row in predictions.iterrows():
#     label = row['label']
#     dr = row.iloc[2:].to_dict()
#     for p in dr:
#         if p in pretrained_models:
#             if dr[p] == label:
#                 correct += 1
#                 break
# print(f"Accuracy: {correct/len(predictions)}")