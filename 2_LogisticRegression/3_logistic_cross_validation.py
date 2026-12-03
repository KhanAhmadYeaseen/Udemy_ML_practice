import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.model_selection import cross_validate

def load_data():
    credit_data = pd.read_csv("0_data\\credit_data.csv")
    features = credit_data[['income', 'age', 'loan']]
    target = credit_data['default']
    features = features.to_numpy().reshape(-1, 3)
    target = target.to_numpy()

    print("X  : ", features)
    print("y : ", target)
    
    return features, target

def main():
    features, target = load_data()
    model = LogisticRegression()
    preditcted = cross_validate(model, features, target, cv=5)
    print("Test score for 5 fold cross validation : ", end='')
    print(preditcted['test_score'])

main()