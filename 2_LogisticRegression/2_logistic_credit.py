import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error

def load_data():
    credit_data = pd.read_csv("0_data\\credit_data.csv")
    print("\n\nInput dataset\n\n")
    print(credit_data.head())
    print("----------")
    print("Dataset description\n\n")
    print(credit_data.describe())
    print("Dataset correlation\n\n")
    print(credit_data.corr())

def main():
    load_data()

main()