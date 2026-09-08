# reading the iris data set & predicting subspecies / het inlezen van de iris dataset & voorspellen van subsoorten

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_iris

iris_dataset = load_iris()

#The dataset is a database and it contains keys and features: / De dataset is een database en bevat keys en features:
print("keys of iris_dataset:\n", iris_dataset.keys() )

# print the names of the different categories of iris flowers that relate to the data: / print de namen van de verschillende categorieën irissen die bij de data horen:
print("Target_names:\n", iris_dataset['target_names'])



X_train, X_test, y_train, y_test = train_test_split( iris_dataset['data'], \
	iris_dataset['target'], random_state=0)

knn = KNeighborsClassifier(n_neighbors=1)

# print 3 rows of the training dataset / print 3 rijen van de trainingsdataset
print(X_train[:3])

# print 3 rows of classes related to the first 3 rows of the training dataset / print 3 klassen die horen bij de eerste 3 rijen van de trainingsdataset
print(y_train[:3])

knn.fit( X_train, y_train)

print( knn.score(X_train, y_train) )
print( knn.score(X_test, y_test) )

# new measurements of features of a flower / nieuwe metingen van kenmerken van een bloem
X_new = np.array([[5.0, 2.9, 1.0, 0.2]])

prediction = knn.predict(X_new)


print("Prediction:", prediction)
print("Predicted target name:", iris_dataset['target_names'][prediction])


