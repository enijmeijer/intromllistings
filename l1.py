# Linear algebra with Python / Lineaire algebra met Python

import numpy as np


# maak een "jaren vector" / create a "years vector"
Jaren = np.array([[0] ,[2]])


# maak een "hoogten vector" / create a "heights vector"
Hoogten = np.array([2 ,8])


print ( "Jaren ", Jaren )
print ( "Hoogten",Hoogten )

X = np.array([[1 ,0] ,[1 ,2]])
print( " Vierkante matrix X : " )
print( X )

# bepaal de inverse van X / determine the inverse of X
Xinv = np.linalg.inv( X )

# Vermenigvuldig de inverse met de gemeten hoogten : / multiply the inverse by the measured heights:
A = Xinv.dot( Hoogten )

print( " Uitkomst (de coefficienten) : ", A )
