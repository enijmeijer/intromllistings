# Creating a plot with matplotlib / Een grafiek maken met matplotlib

import matplotlib.pyplot as plt
import numpy as np

jaren = np.array([[1],[2],[3],[4],[5],[6],[7],[8],[9],[10]])
hoogten = np.array([0.5,1.6,2,2.4,2.9,3.2,4,4.5,5.9,6.5])

print("Jaren:")
print(jaren)
print("Hoogten:")
print(hoogten)

# Bepaal hoeveel ``1'' we moeten toevoegen om de model matrix te krijgen: / Determine how many ``1''s we need to add to get the model matrix:
rijen, kolommen = jaren.shape

# Voeg een kolom met ``1'' toe (hiermee maken we de model matrix) / Add a column of ``1''s (this creates the model matrix)
X = np.c_[np.ones(rijen), jaren]

# Transponeren van X / Transpose X
XT = X.T

# X * A = hoogten

# Het uitvoeren van de berekening: / Performing the calculation:
# X * A = hoogten
# [XT * X] * A = XT * hoogten
# [XT * X]-1 * [XT * X] * A = [XT * X]-1 *  XT * hoogten
# A = [XT * X]-1 * XT * hoogten

# Hierbij is "inv" de inverse van een matrix en "dot" de vermenigvuldiging / Here "inv" is the inverse of a matrix and "dot" is the multiplication

A = np.linalg.inv( XT.dot(X) ).dot( XT.dot( hoogten ) )

print("Berekende coefficienten")
print (A)


# Bereken de hoogten mbv het model en de coefficienten / Calculate the heights using the model and the coefficients
berekende_waarden = X.dot(A)
print("Berekende waarden (hoogten) mbv X*A")
print( berekende_waarden )


# create a plot / maak een grafiek
fig, p = plt.subplots()
p.set_xlabel("jaren")
p.set_ylabel("hoogten")

p.scatter(jaren,hoogten)  # gemeten data ziet er uit als stippen / measured data appears as dots

p.plot(jaren,berekende_waarden)# berekende waarden zien er uit als een lijn / calculated values appear as a line
plt.show()

