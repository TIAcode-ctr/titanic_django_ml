import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

class TitanicModel:
    def __init__(self):
        self.models = {}
        self.le = LabelEncoder()
        self.model_path = os.path.join(os.path.dirname(__file__), 'models')
        os.makedirs(self.model_path, exist_ok=True)

    def preprocess_data(self, data_path='train.csv'):
        train = pd.read_csv(data_path).dropna(axis=0)
        X_train = train[['pclass', 'sex', 'age', 'fare']]
        y_train = train['survived']
        self.le.fit(X_train["sex"].astype(str))
        X_train["sex"] = self.le.transform(X_train["sex"].astype(str))
        return X_train, y_train

    def train_models(self):
        X_train, y_train = self.preprocess_data()
        self.models['RF'] = RandomForestClassifier(n_estimators=100, random_state=46)
        self.models['RF'].fit(X_train, y_train)
        joblib.dump(self.models['RF'], os.path.join(self.model_path, 'RF_model.pkl'))
        joblib.dump(self.le, os.path.join(self.model_path, 'label_encoder.pkl'))

    def load_models(self):
        self.models['RF'] = joblib.load(os.path.join(self.model_path, 'RF_model.pkl'))
        self.le = joblib.load(os.path.join(self.model_path, 'label_encoder.pkl'))

    def predict(self, pclass, sex, age, fare):
        sex_encoded = self.le.transform([str(sex)])[0]
        input_data = np.array([[pclass, sex_encoded, age, fare]])
        proba = self.models['RF'].predict_proba(input_data)[0][1]
        return {'RF': f'Survie: {round(proba*100, 2)}%'}
