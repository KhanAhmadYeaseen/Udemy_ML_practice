import numpy as np
import matplotlib.pyplot as plt

# Training data
x = np.array([54,57,62,77,81,93,98])
y = np.array([0.162,0.127,0.864,0.895,0.943,1.206,1.372])


# Initial guesses
b0 = 0.0
b1 = 0.0

learning_rate = 0.00001
epochs = 10000000

n = len(x)

for i in range(epochs):

    # predictions
    y_pred = b0 + b1 * x

    # errors
    error = y - y_pred

    # gradients
    db0 = -(2/n) * np.sum(error)
    db1 = -(2/n) * np.sum(x * error)

    # update parameters
    b0 = b0 - learning_rate * db0
    b1 = b1 - learning_rate * db1

    if i % 100 == 0:
        cost = np.mean(error**2)
        print(f"Iteration {i}: Cost={cost:.4f}")

print("\nFinal parameters:")
print("b0 =", b0)
print("b1 =", b1)

# Plot
plt.scatter(x, y, color='blue', label='Data')
plt.plot(x, y_pred, color='red', label='Gradient Descent Fit')

plt.xlabel("X")
plt.ylabel("Y")
plt.title("Linear Regression using Gradient Descent")
plt.legend()
plt.grid(True)

plt.show()