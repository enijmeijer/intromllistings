# Polynome regression with Python
# Een kleine bekentenis van de auteur:
# -------------------------------------------------------------
# In het voorbeeld wordt gebruik gemaakt van een model matrix
# waarin de rijen de veelterm bevatten.
# Dit wordt in de wiskunde de "Vandermonde-matrix" genoemd
# Met hogere orde polynomen wordt het algoritme instabiel 
# vanwege afrondingsfouten bij de onderstaande 
# berekening van [XT*X]-1 * XT
# 
# Om de uitleg boek helder en beknopt te houden
# te houden, ben ik in het boek daaraan voorbij gegaan.
# Door gebruik te maken van een zogenaamde psuedo-inverse 
# van de niet-vierkante model matrix kan dit handig
# worden omzeild:
#
# H = X*a
# => [X]-1 * H = [X]-1 * X *a
# => [X]-1 * H = a
# in python wordt dit dan:

# A = np.linalg.pinv( X ).dot( hoogten )
# in plaats van
# A = np.linalg.inv( XT.dot(X) ).dot( XT.dot( hoogten ) )


import numpy as np
import matplotlib.pyplot as plt

jaren = np.array([[1],[2],[3],[4],[5],[6],[7],[8],[9],[10]])
hoogten = np.array([0.5,1.6,2,2.4,2.9,3.2,4,4.5,5.9,6.5])

print("Jaren:")
print(jaren)
print("Hoogten:")
print(hoogten)

# Bepaal hoeveel ``1'' we moeten toevoegen om de model matrix te krijgen:
rijen, kolommen = jaren.shape

# Voeg een kolom met ``1'' toe (hiermee maken we de model matrix)
#X = np.c_[np.ones(rijen), jaren, jaren**2, jaren**3]
#X = np.c_[np.ones(rijen), jaren, jaren**2, jaren**3, jaren**4, jaren**5, jaren**6, jaren**7]
X = np.c_[np.ones(rijen), jaren, jaren**2, jaren**3, jaren**4, jaren**5, jaren**6, jaren**8, jaren**9]

# Transponeren van X
XT = X.T

# X * A = hoogten

# Het uitvoeren van de berekening:
# X * A = hoogten
# [XT * X] * A = XT * hoogten
# [XT * X]-1 * [XT * X] * A = [XT * X]-1 *  XT * hoogten
# A = [XT * X]-1 * XT * jaren

# Hierbij is "inv" de inverse van een matrix en "dot" de vermenigvuldiging
A = np.linalg.inv( XT.dot(X) ).dot( XT.dot( hoogten ) )

print("Berekende co\"effici\"enten")
print (A)

print("Berekende waarden (hoogten) mbv X*A")
print( X.dot( A ) )

# calculate the values by the model and the years
berekende_waarden = X.dot(A)


# create a plot
fig, p = plt.subplots()
p.set_xlabel("jaren")
p.set_ylabel("hoogten")

p.scatter(jaren,hoogten)  # gemeten data ziet er uit als stippen

p.plot(jaren,berekende_waarden)# berekende waarden zien er uit als een lijn
plt.show()
