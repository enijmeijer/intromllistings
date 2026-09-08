# Calculating R^2 / Berekenen van R^2

import numpy as np

from sklearn.linear_model import LinearRegression

years   = np.array([[1] ,[2] ,[3] ,[4] ,[5] ,[6] ,[7] ,[8] ,[9] ,[10]])
heights = np.array([[0.5] ,[1.6] ,[2] ,[2.4] ,[2.9] ,[3.2] ,[4] ,[4.5] ,[5.9] ,[6.5]])

model = LinearRegression()
model.fit( years , heights )

print ( model.score( years , heights ) )
