import pandas as pd
import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score

def load_data():
    credit_data = pd.read_csv("0_data\\credit_data.csv")
    features = np.array(credit_data[['income', 'age', 'loan']]).reshape(-1, 3)
    targets = np.array(credit_data['default'])

    feature_train, feature_test, target_train, target_test = train_test_split(features, targets, test_size=0.3) ; 
    return feature_train, feature_test, target_train, target_test ; 

def main():
    feature_train, feature_test, target_train, target_test = load_data()
    model = GaussianNB()
    model = model.fit(feature_train, target_train)
    predictions = model.predict(feature_test)

    print("Confusion matrix : \n", confusion_matrix(target_test, predictions))
    print("Accuracy score   : ", accuracy_score(target_test, predictions))

main()