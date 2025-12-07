import re
import pandas as pd
from configs import LABEL_COL, ID_TO_LABEL, TEXT_COL
from utils import CSVDataLoader


class DataCleaner:

    def __init__(self, df, text_col):
        self.df = df
        self.text_col = text_col

    def clean_text(self, sentence):
        sentence = sentence.lower()    
        sentence = re.sub("[^a-zA-Z]"," ",sentence)
        sentence = re.sub(r'@[\w_]+', '', sentence)
        sentence = re.sub(r'http\S+|www\S+|https\S+', '', sentence, flags=re.MULTILINE)
        sentence = re.sub(r'#\w+', '', sentence)
        sentence = re.sub(r'\S*@\S*\s?', '', sentence)
        sentence = re.sub(r'[?|!|\'|"|#]',r'',sentence)
        sentence = re.sub(r'[.|,|)|(|\|/]',r' ',sentence)        
        return sentence

    def clean_data(self):
        self.df = self.df.dropna(subset=[self.text_col])
        self.df = self.df.drop_duplicates(subset=[self.text_col])
        self.df[self.text_col] = self.df[self.text_col].apply(self.clean_text)
        return self.df  
    
class DataPreprocessor:

    def __init__(self, file_path, text_column, label_column):
        self.file_path = file_path
        self.text_col = text_column
        self.label_col = label_column
        self.label_col_new = 'label'
        self.label_map = ID_TO_LABEL
    
    def create_label_from_score(self, score):
        if score > 3:
            return "Positive"
        elif score < 3:
            return "Negative"
        else:
            return "Neutral"

    def convert_label(self, label):
        if self.label_col == 'Score':
            label = self.create_label_from_score(label)
            return label
        else:
            return self.label_map[label]   

    def preprocess_data(self):
        df = CSVDataLoader(self.file_path).load_data()
        df[self.label_col_new] = df[self.label_col].apply(self.convert_label)
        df = DataCleaner(df, self.text_col).clean_data()
        return df[[self.text_col, self.label_col_new]]    


data_preprocessor = DataPreprocessor(file_path='DATASET/Reviews.csv', text_column=TEXT_COL, label_column='Score')
df = data_preprocessor.preprocess_data()
df.to_csv('DATASET/preprocessed_reviews_3_cls_score.csv', index=False)

