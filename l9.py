# Training and Validation splitting 

import numpy as np

from sklearn.model_selection import train_test_split

years = np.array([[1] ,[2] ,[3] ,[4] ,[5] ,[6] ,[7] ,[8] ,[9] ,[10]])

heights = np.array([[0.5] ,[1.6] ,[2] ,[2.4] ,[2.9] ,[3.2] ,[4] ,[4.5] ,[5.9] ,[6.5]])

# setting random state to a value makes sure that we get the same results
# every time we run this script ( i.e. a random seed )

x_train, x_test, y_train, y_test = train_test_split( years, heights, random_state=0)

# 75% of years
print ( x_train )

# 25% of years
print ( x_test )

# 75% of heights ( in the same order as years )
print ( y_train )

# 25% of heights ( in the same order as years )
print ( y_test )
