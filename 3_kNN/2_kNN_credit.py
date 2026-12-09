import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn import preprocessing
from sklearn.model_selection import cross_val_score


def load_data():
    credit_data = pd.read_csv("0_data\\credit_data.csv")
    features = credit_data[['income', 'age', 'loan']]
    target = credit_data['default']

    X = np.array(features).reshape(-1, 3)
    y = np.array(target)

    X = preprocessing.MinMaxScaler().fit_transform(X)

    feature_train, feature_test, target_train, target_test = train_test_split(X, y, test_size=0.3)
    
    print(X)
    print(y)
    return feature_train, feature_test, target_train, target_test

def main():
    feature_train, feature_test, target_train, target_test = load_data()
    model = KNeighborsClassifier(n_neighbors=21)
    model.fit(feature_train, target_train)
    predictions = model.predict(feature_test)

    print("Confusion matrix : \n", confusion_matrix(target_test, predictions))
    print("Accuary score    : ", accuracy_score(target_test, predictions))

main()