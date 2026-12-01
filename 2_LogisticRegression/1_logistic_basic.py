import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import mean_squared_error

x1 = np.array([0, 0.6, 1.1, 1.5, 1.8, 2.5, 3, 3.1, 3.9, 4, 4.9, 5, 5.1])
y1 = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
x2 = np.array([3, 3.8, 4.4, 5.2, 5.5, 6.5, 6, 6.1, 6.9, 7, 7.9, 8, 8.1])
y2 = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
X = np.concatenate((x1, x2)).reshape(-1, 1) 
y = np.concatenate((y1, y2))

# # Plot x1 and x2 
# plt.plot(x1, y1, 'ro', color='blue', label='Class 0')
# plt.plot(x2, y2, 'ro', color='red', label='Class 1')
# plt.xlabel("X")
# plt.ylabel("Y")
# plt.show()

model = LogisticRegression()
model.fit(X, y)

print("b0 :", model.intercept_)
print("b1 :", model.coef_)

model_predictions = model.predict(X)

print("Predictions:", model_predictions)

#Generate test data for plotting the logistic curve
x_test = np.linspace(0, 10, 100).reshape(-1, 1)
x_test_predictions = model.predict_proba(x_test)[:, 1]  # Get probability of class 1

# Plot the logistic curve
plt.plot(x_test, x_test_predictions, color='green', label='Logistic Curve')
plt.scatter(x1, y1, color='blue', label='Class 0')
plt.scatter(x2, y2, color='red', label='Class 1')
plt.xlabel("X")
plt.ylabel("Probability")
plt.title("Logistic Regression using scikit-learn")
plt.legend()
plt.grid(True)
plt.show()

