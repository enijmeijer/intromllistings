#PCA example

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# 1. Zorg voor reproduceerbaarheid
np.random.seed(42)

# Functie om de letters H-E-L-L-O in 2D-coördinaten te genereren
def genereer_hello_punten(aantal_punten=1000):
    # Lijnen/segmenten per letter: ((x_start, y_start), (x_eind, y_eind))
    segmenten = [
        # H
        ((0, 0), (0, 4)), ((2, 0), (2, 4)), ((0, 2), (2, 2)),
        # E
        ((3.5, 0), (3.5, 4)), ((3.5, 4), (5, 4)), ((3.5, 2), (4.5, 2)), ((3.5, 0), (5, 0)),
        # L
        ((6, 0), (6, 4)), ((6, 0), (7.5, 0)),
        # L
        ((8.5, 0), (8.5, 4)), ((8.5, 0), (10, 0)),
        # O
        ((11, 0), (11, 4)), ((13, 0), (13, 4)), ((11, 4), (13, 4)), ((11, 0), (13, 0))
    ]
    
    # Bereken lengtes om punten evenredig te verdelen
    lengtes = [np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2) for p1, p2 in segmenten]
    totaal_lengte = sum(lengtes)
    punten_per_seg = [int(aantal_punten * l / totaal_lengte) for l in lengtes]
    
    alle_punten = []
    for i, (p1, p2) in enumerate(segmenten):
        n = punten_per_seg[i]
        t = np.random.rand(n)
        x = p1[0] + t * (p2[0] - p1[0])
        y = p1[1] + t * (p2[1] - p1[1])
        alle_punten.extend(list(zip(x, y)))
        
    pts = np.array(alle_punten)
    # Centrereren rond (0,0)
    pts[:, 0] -= np.mean(pts[:, 0])
    pts[:, 1] -= np.mean(pts[:, 1])
    return pts

# 2. Genereer de "platte" 2D data en voeg een dunne 3e dimensie toe (ruis)
hello_2d = genereer_hello_punten(1000)
ruis = np.random.normal(0, 0.1, size=(len(hello_2d), 1)) # heel dun vlak
data_vlak = np.hstack((hello_2d, ruis))

# 3. Genereer een willekeurige 3D-rotatiematrix om het vlak in de ruimte te kantelen
# We gebruiken willekeurige hoeken om de data onherkenbaar te maken in 3D
#alfa, beta, gamma = 1.2, 0.5, -0.8
alfa, beta, gamma =0.00, 0.0, 0.0
Rx = np.array([[1, 0, 0], [0, np.cos(alfa), -np.sin(alfa)], [0, np.sin(alfa), np.cos(alfa)]])
Ry = np.array([[np.cos(beta), 0, np.sin(beta)], [0, 1, 0], [-np.sin(beta), 0, np.cos(beta)]])
Rz = np.array([[np.cos(gamma), -np.sin(gamma), 0], [np.sin(gamma), np.cos(gamma), 0], [0, 0, 1]])
R = Rx @ Ry @ Rz

# Transformeer de data naar een schijnbaar chaotische 3D puntenwolk
data_3d = data_vlak @ R.T

# Centrereren (belangrijk voor covariantiematrix)
data_3d_gecentreerd = data_3d - np.mean(data_3d, axis=0)

# 4. Bereken de 3x3 covariantiematrix en vind de eigenwaarden/eigenvectoren
cov_matrix = np.cov(data_3d_gecentreerd.T)
eigenwaarden, eigenvectoren = np.linalg.eig(cov_matrix)

# Sorteer de eigenwaarden en bijbehorende eigenvectoren van groot naar klein
idx = np.argsort(eigenwaarden)[::-1]
eigenwaarden = eigenwaarden[idx]
eigenvectoren = eigenvectoren[:, idx]

print("--- Resultaten Analyse ---")
print(f"Eigenvalue 1 (largest variance): {eigenwaarden[0]:.4f}")
print(f"Eigenvalue 2 (second to large variance): {eigenwaarden[1]:.4f}")
print(f"Eigenvalue 3 (perpendicular to the surface): {eigenwaarden[2]:.4f}")

print( "eigenvectoren : \n", eigenvectoren )

# 5. Projecteer de data naar de nieuwe basis (gevormd door de eigenvectoren)
data_nieuwe_basis = data_3d_gecentreerd @ eigenvectoren

# Neem alleen de eerste twee (grootste) eigenvectoren mee: dit is de eigenlijke
# PCA-projectie naar 2D, waarbij de derde (kleinste) component -- hier vooral
# ruis -- wordt weggegooid.
eigenvectoren_top2 = eigenvectoren[:, :2]
data_2d_projectie = data_3d_gecentreerd @ eigenvectoren_top2

# 6. Terugtransformeren naar de oude basis, maar nu vanuit slechts 2 dimensies.
# Omdat we de derde eigenvector hebben laten vallen, is dit geen exacte inverse
# meer maar een reconstructie: eigenvectoren_top2 @ eigenvectoren_top2.T is de
# projectiematrix op het 2D-vlak, geen identiteitsmatrix.
Z = data_2d_projectie @ eigenvectoren_top2.T
Z = Z + np.mean(data_3d, axis=0)

reconstructiefout = np.max(np.abs(Z - data_3d))
print("\n--- Terugtransformatie naar de oude basis (met 2 componenten) ---")
print(f"Eigenvectoren orthogonaal (V @ V.T == I)? {np.allclose(eigenvectoren @ eigenvectoren.T, np.eye(3))}")
print(f"Maximale reconstructiefout: {reconstructiefout:.2e}")

# Extra check: print de gemiddelde absolute grootte van de componenten in de nieuwe basis
print("\n--- Gemiddelde grootte per component in de nieuwe basis ---")
print(f"Component 1: {np.mean(np.abs(data_nieuwe_basis[:, 0])):.4f}")
print(f"Component 2: {np.mean(np.abs(data_nieuwe_basis[:, 1])):.4f}")
print(f"Component 3: {np.mean(np.abs(data_nieuwe_basis[:, 2])):.4f}  <-- Vrijwel verwaarloosbaar!")

# --- PLOTTEN ---
# Elke grafiek in zijn eigen figuur, zodat ze los als PDF opgeslagen kunnen worden.
output_dir = "."         # pas aan naar bv. "../img" om direct in de boek-map te bewaren
bestandsprefix = "l21"   # bestanden worden l21_1_origineel_3d.pdf, l21_2_projectie_2d.pdf, ...

# Plot 1: De chaotische 3D puntenwolk
fig1 = plt.figure(figsize=(7, 6))
ax1 = fig1.add_subplot(111, projection='3d')
ax1.scatter(data_3d[:, 0], data_3d[:, 1], data_3d[:, 2], c=data_3d[:, 2], cmap='viridis', s=10)
ax1.set_title("1. 3D plot of lab results from April 1, 2019")
ax1.set_xlabel("X-as")
ax1.set_ylabel("Y-as")
ax1.set_zlabel("Z-as")
fig1.tight_layout()
fig1.savefig(f"{output_dir}/{bestandsprefix}_1_origineel_3d.pdf")

# Plot 2: De projectie op de eerste twee eigenvectoren (de nieuwe basis)
fig2 = plt.figure(figsize=(7, 6))
ax2 = fig2.add_subplot(111)
ax2.scatter(data_2d_projectie[:, 0], data_2d_projectie[:, 1], c=data_2d_projectie[:, 0], cmap='viridis', s=10)
ax2.set_title("2. Projected values on the two PCs")
ax2.set_xlabel("New basis 1 (first PC)")
ax2.set_ylabel("New basis 2 (second PC)")
ax2.axis('equal')
ax2.grid(True)
fig2.tight_layout()
fig2.savefig(f"{output_dir}/{bestandsprefix}_2_projectie_2d.pdf")

# Plot 3: teruggetransformeerd vanuit de 2D-basis naar de oorspronkelijke 3D-basis
fig3 = plt.figure(figsize=(7, 6))
ax3 = fig3.add_subplot(111, projection='3d')
ax3.scatter(Z[:, 0], Z[:, 1], Z[:, 2], c=data_3d[:, 2], cmap='viridis', s=10)
ax3.set_title(f"3. Reconstructed data in 3D\nMax. error: {reconstructiefout:.1e}")
ax3.set_xlabel("X-as")
ax3.set_ylabel("Y-as")
ax3.set_zlabel("Z-as")
fig3.tight_layout()
fig3.savefig(f"{output_dir}/{bestandsprefix}_3_reconstructie_3d.pdf")

plt.show()

