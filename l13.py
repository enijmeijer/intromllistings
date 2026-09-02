# Example Dense Layer tree heights

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.optimizers import Adagrad
from tensorflow.keras.optimizers import RMSprop
import matplotlib.pyplot as plt

# Load the tree height data
# Synthetische data: jaren en bijbehorende boomhoogtes
X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0], [9.0], [10.0]])  # Input: jaren
y = np.array([[0.5], [1.6], [2.0], [2.4], [2.9], [3.2], [5.0], [6.5], [7.9], [9.5]])   # Output: hoogtes

mean_y = np.mean(y)
std_y  = np.std(y)


# Normaliseer de data (optioneel, maar vaak handig voor betere training)
X = (X - np.mean(X)) / np.std(X)
y = (y - np.mean(y)) / np.std(y)


# Het model met 1 hidden laag (3 neuronen) en 1 output laag
model = Sequential([
    Dense(3, activation='sigmoid', input_shape=(1,)),  # Hidden laag met 3 neuronen en sigmoid activatie
    Dense(1, activation='linear')                     # Output laag (lineair voor regressie)
])



# Compileer het model met MSE als loss functie en SGD als optimizer
model.compile(
    optimizer=SGD(learning_rate=0.01),  # Standard Gradient Descent met learning rate 0.01
    loss='mean_squared_error',          # MSE als loss functie
    metrics=['mse']                      # Metriek om te monitoren
)

model.summary()  # Toon een samenvatting van het model


# Train het model voor 1000 epochs (iteraties)
history = model.fit(
    X, y,
    epochs=1000,
    batch_size=1,  # Batch size = 1 voor SGD
    verbose=0      # Toon progressie
)


# Plot de loss (MSE) per epoch
plt.plot(history.history['loss'])
plt.title('Model Loss (MSE) tijdens training')
plt.xlabel('Epoch')
plt.ylabel('Mean Squared Error (MSE)')
plt.show()

# Voorspel de boomhoogtes voor de input jaren
y_pred = model.predict(X)

# Plot de originele data en de voorspellingen
plt.scatter(X, y, label='Echte data', color='blue')
plt.scatter(X, y_pred, label='Voorspellingen', color='red')
plt.xlabel('Jaren (genormaliseerd)')
plt.ylabel('Hoogte (genormaliseerd)')
plt.legend()
plt.title('Voorspellingen vs Echte Data')
plt.show()

# Denormaliseer de voorspellingen om ze te vergelijken met de originele data
y_pred_denorm = y_pred * std_y + mean_y
print("Voorspelde hoogten (ge-denormaliseerd):", y_pred_denorm.flatten())

