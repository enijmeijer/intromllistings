# Evaluating KNN linear regression with python / Evalueren van KNN lineaire regressie met python

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor


years = np.array([[1],[2],[3],[4],[5],[6],[7],[8],[9],[10]])
heights = np.array([[0.5],[1.6],[2],[2.4],[2.9],[3.2],[4],[4.5],[5.9],[6.5]])

x_train, x_test, y_train, y_test = train_test_split( years, heights, random_state=0)

linreg_model = LinearRegression()
knn_model = KNeighborsRegressor(n_neighbors=2)

linreg_model.fit(x_train, y_train)
knn_model.fit(x_train, y_train)


print("Goodness of fit training set (linear regression): ",linreg_model.score(x_train, y_train))
print("Goodness of fit test set (linear regression): ", linreg_model.score(x_test, y_test))

print("Goodness of fit training set (KNN regression): ",knn_model.score(x_train, y_train))
print("Goodness of fit test set (KNN regression): ", knn_model.score(x_test, y_test))

