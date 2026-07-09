# Linear algebra with Python

import numpy as np
# maak een " jaren vector "
Jaren = np . array ([[0] ,[2]])
Hoogten = np . array ([2 ,8])
print ( "Jaren ", Jaren )
print ( "Hoogten",Hoogten )

X = np . array ([[1 ,0] ,[1 ,2]])
print ( " Vierkante matrix X : " )
print ( X )
# bepaal de inverse van X
Xinv = np . linalg . inv ( X )
# V e r m e n i g v u l d i g de inverse met de gemeten hoogten :
A = Xinv . dot ( Hoogten )
print ( " Uitkomst (de coefficienten) : ", A )
