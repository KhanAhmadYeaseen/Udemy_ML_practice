import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


def load_data():
    house_data = pd.read_csv("0_data\\house_prices.csv")
    print("\n\nInput dataset\n\n")
    print(house_data.head())
    print("----------")
    house_size_x = house_data['sqft_living'].to_numpy().reshape(-1, 1)
    house_price_y = house_data['price'].to_numpy()
    #print(house_size_x)
    #print(house_price_y)
    return house_size_x, house_price_y

def main():
    x, y = load_data()
    model = LinearRegression()
    model.fit(x, y)
    y_pred = model.predict(x)

    mse = mean_squared_error(y, y_pred)

    print("The model : ")
    print("Slope : ", model.coef_[0])
    print("Intercept : ", model.intercept_)
    print("Model evaluation on the training data : ")
    print("R^2  : ", model.score(x, y))
    print("RMSE  : ", math.sqrt(mse))

    plt.scatter(x, y, color='green')
    plt.plot(x, y_pred, color='red')
    plt.title("Linear regression")
    plt.xlabel("Size")
    plt.ylabel("Price")
    plt.show()

main()
