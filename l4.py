# Lineair regression with scikit-learn / Lineaire regressie met scikit-learn

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


jaren = np.array([[1] ,[2] ,[3] ,[4] ,[5] ,[6] ,[7] ,[8] ,[9] ,[10]])
hoogten = np.array ([0.5 ,1.6 ,2 ,2.4 ,2.9 ,3.2 ,4 ,4.5 ,5.9 ,6.5])
model = LinearRegression()

model.fit( jaren , hoogten )

print ( "De coefficienten ( de matrix A ) " )
print ( model.intercept_ )
print ( model.coef_ )
print ( "Berekende waarden " )
berekende_hoogten = model.predict( jaren )

# create a plot / maak een grafiek
fig , p = plt.subplots (1 ,1)
p.set_xlabel( " jaren " )
p.set_ylabel( " hoogten " )
p.scatter ( jaren , hoogten ) # gemeten data ziet er uit als stippen / measured data appears as dots


p.plot( jaren , berekende_hoogten) # berekende waarden zien er uit als een lijn / calculated values appear as a line
plt.show();
