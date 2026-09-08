# K-nearest neighbour regression with 2 neighbors / K-nearest neighbour regressie met 2 buren

import numpy as np
from sklearn.neighbors import KNeighborsRegressor
years   = np.array([[1] ,[2] ,[3] ,[4] ,[5] ,[6] ,[7] ,[8] ,[9] ,[10]])

heights = np.array([0.5 ,1.6 ,2 ,2.4 ,2.9 ,3.2 ,4 ,4.5 ,5.9 ,6.5])

# use only one neighbour / gebruik slechts één buur
clf = KNeighborsRegressor( n_neighbors = 2)
clf.fit( years , heights )

value = clf.predict( np.array( [[4.7]]))
print ( value )

