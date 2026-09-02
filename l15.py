# PCA example

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# 1. Ensure reproducibility
np.random.seed(42)

# Function to generate the letters H-E-L-L-O in 2D coordinates
def generate_hello_points(num_points=1000):
    # Lines/segments per letter: ((x_start, y_start), (x_end, y_end))
    segments = [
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

    # Compute lengths to distribute points proportionally
    lengths = [np.sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2) for p1, p2 in segments]
    total_length = sum(lengths)
    points_per_seg = [int(num_points * l / total_length) for l in lengths]

    all_points = []
    for i, (p1, p2) in enumerate(segments):
        n = points_per_seg[i]
        t = np.random.rand(n)
        x = p1[0] + t * (p2[0] - p1[0])
        y = p1[1] + t * (p2[1] - p1[1])
        all_points.extend(list(zip(x, y)))

    pts = np.array(all_points)
    # Center around (0,0)
    pts[:, 0] -= np.mean(pts[:, 0])
    pts[:, 1] -= np.mean(pts[:, 1])
    return pts

# 2. Generate the "flat" 2D data and add a thin 3rd dimension (noise)
hello_2d = generate_hello_points(1000)
noise = np.random.normal(0, 0.1, size=(len(hello_2d), 1)) # very thin plane
flat_data = np.hstack((hello_2d, noise))

# 3. Generate a random 3D rotation matrix to tilt the plane in space
# We use random angles to make the data unrecognizable in 3D
#alpha, beta, gamma = 1.2, 0.5, -0.8
alpha, beta, gamma = 0.00, 0.0, 0.0
Rx = np.array([[1, 0, 0], [0, np.cos(alpha), -np.sin(alpha)], [0, np.sin(alpha), np.cos(alpha)]])
Ry = np.array([[np.cos(beta), 0, np.sin(beta)], [0, 1, 0], [-np.sin(beta), 0, np.cos(beta)]])
Rz = np.array([[np.cos(gamma), -np.sin(gamma), 0], [np.sin(gamma), np.cos(gamma), 0], [0, 0, 1]])
R = Rx @ Ry @ Rz

# Transform the data into a seemingly chaotic 3D point cloud
data_3d = flat_data @ R.T

# Centering (important for the covariance matrix)
data_3d_centered = data_3d - np.mean(data_3d, axis=0)

# 4. Compute the 3x3 covariance matrix and find the eigenvalues/eigenvectors
cov_matrix = np.cov(data_3d_centered.T)
# cov_matrix is always symmetric, so use eigh (not eig): it guarantees real
# eigenvalues/eigenvectors and avoids backend-dependent complex128 output
# (np.linalg.eig uses the general LAPACK solver, which can return spurious
# zero imaginary parts depending on the BLAS/LAPACK backend, e.g. Accelerate).
eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

# Sort the eigenvalues and corresponding eigenvectors from large to small
idx = np.argsort(eigenvalues)[::-1]
eigenvalues = eigenvalues[idx]
eigenvectors = eigenvectors[:, idx]

print("--- Analysis Results ---")
print(f"Eigenvalue 1 (largest variance): {eigenvalues[0]:.4f}")
print(f"Eigenvalue 2 (second to large variance): {eigenvalues[1]:.4f}")
print(f"Eigenvalue 3 (perpendicular to the surface): {eigenvalues[2]:.4f}")

print( "Eigenvectors : \n", eigenvectors )

# 5. Project the data onto the new basis (formed by the eigenvectors)
data_new_basis = data_3d_centered @ eigenvectors

# --- PLOTTING ---
fig = plt.figure(figsize=(14, 6))

# Plot 1: The chaotic 3D point cloud
ax1 = fig.add_subplot(121, projection='3d')
ax1.scatter(data_3d[:, 0], data_3d[:, 1], data_3d[:, 2], c=data_3d[:, 2], cmap='viridis', s=10)
ax1.scatter(data_3d[:, 0], data_3d[:, 1], data_3d[:, 2], c=data_3d[:, 2])
ax1.set_title("3D plot of lab results from April 1st, 2019")
ax1.set_xlabel("X-axis")
ax1.set_ylabel("Y-axis")
ax1.set_zlabel("Z-axis")

# Plot 2: The projection onto the first two eigenvectors (the new basis)
ax2 = fig.add_subplot(122)
ax2.scatter(data_new_basis[:, 0], data_new_basis[:, 1], c=data_new_basis[:, 0] )
ax2.set_title("2. Projecting on the new basis\n")
ax2.set_xlabel("New basis 1 (First Eigenvector)")
ax2.set_ylabel("New Basis 2 (Second Eigenvector)")
ax2.axis('equal')
ax2.grid(True)

plt.tight_layout()
plt.show()

# Extra check: print the mean absolute magnitude of the components in the new basis
print("\n--- Mean magnitude per component in the new basis ---")
print(f"Component 1: {np.mean(np.abs(data_new_basis[:, 0])):.4f}")
print(f"Component 2: {np.mean(np.abs(data_new_basis[:, 1])):.4f}")
print(f"Component 3: {np.mean(np.abs(data_new_basis[:, 2])):.4f}  <-- Practically negligible!")
