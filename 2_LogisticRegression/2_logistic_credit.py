import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score

def load_data():
    credit_data = pd.read_csv("0_data\\credit_data.csv")
    print("\n\nInput dataset\n\n")
    print(credit_data.head())
    print("----------")
    print("Dataset description\n\n")
    print(credit_data.describe())
    print("Dataset correlation\n\n")
    print(credit_data.corr())
    features = credit_data[['income', 'age', 'loan']]
    target = credit_data['default']
    print("Features\n\n")
    print(features.head())
    print("Target\n\n")
    print(target.head())
    return features, target

def tain_test_split(features, target):
    # 30% of the data-set is for testing and 70% of the data-set is for training
    feature_train, feature_test, target_train, target_test = train_test_split(features, target, test_size=0.3)
    #print("Train data : \n\n")
    #print(feature_train.head())
    #print(target_train.head())
    return feature_train, feature_test, target_train, target_test

def main():
    features, target = load_data()
    feature_train, feature_test, target_train, target_test = tain_test_split(features, target)
    model = LogisticRegression()
    model.fit(feature_train, target_train)

    predictions = model.predict(feature_test)

    confusion_matrix_data = confusion_matrix(target_test, predictions)
    print("Confusion matrix")
    print(confusion_matrix_data)
    accuracy_score_data = accuracy_score(target_test, predictions)
    print("Accuracy score of logistic regression : ", accuracy_score_data)

main()