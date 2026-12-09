import numpy as np
from matplotlib import pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

x_blue = np.array([0.3, 0.5, 1, 1.4, 1.7, 2]).reshape(-1, 1)
y_blue = np.array([1, 4.5, 2.3, 1.9, 8.9, 4.1]).reshape(-1, 1)

x_red = np.array([3.3, 3.5, 4, 4.4, 5.7, 6]).reshape(-1, 1)
y_red = np.array([7, 1.5, 6.3, 1.9, 2.9, 7.1]).reshape(-1, 1)

x_all = np.concatenate((x_blue, x_red))
y_all = np.concatenate((y_blue, y_red))

X = np.vstack((
    np.hstack((x_blue, y_blue)),
    np.hstack((x_red, y_red))
))

y = np.concatenate((
    np.zeros(len(x_blue), dtype=int),
    np.ones(len(x_red), dtype=int)
))
    
#print(X)
#print(y)

target = [[1, 7]]

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)
prediction = model.predict(target)
print("Prediction :", prediction)

plt.scatter(x_blue, y_blue, color='blue', marker='o') 
plt.scatter(x_red, y_red, color='red', marker='o')
plt.scatter(target[0][0], target[0][1], color='green', marker='o') 
plt.show()
