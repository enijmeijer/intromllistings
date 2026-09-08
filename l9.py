# Training and Validation splitting / Training- en validatiesplitsing

import numpy as np

from sklearn.model_selection import train_test_split

years = np.array([[1] ,[2] ,[3] ,[4] ,[5] ,[6] ,[7] ,[8] ,[9] ,[10]])

heights = np.array([[0.5] ,[1.6] ,[2] ,[2.4] ,[2.9] ,[3.2] ,[4] ,[4.5] ,[5.9] ,[6.5]])

# EN: setting random state to a value makes sure that we get the same results
# EN: every time we run this script ( i.e. a random seed )
# NL: het instellen van de random state op een vaste waarde zorgt dat we elke
# NL: keer dat we dit script uitvoeren dezelfde resultaten krijgen (dus een random seed)

x_train, x_test, y_train, y_test = train_test_split( years, heights, random_state=0)

# 75% of years / 75% van de jaren
print ( x_train )

# 25% of years / 25% van de jaren
print ( x_test )

# 75% of heights ( in the same order as years ) / 75% van de hoogten (in dezelfde volgorde als jaren)
print ( y_train )

# 25% of heights ( in the same order as years ) / 25% van de hoogten (in dezelfde volgorde als jaren)
print ( y_test )
