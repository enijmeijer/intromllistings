# Example Dense Layer tree heights / Voorbeeld Dense Layer boomhoogtes

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import SGD
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.optimizers import Adagrad
from tensorflow.keras.optimizers import RMSprop
import matplotlib.pyplot as plt

# Load the tree height data / Laad de boomhoogte data
# Synthetische data: jaren en bijbehorende boomhoogtes / Synthetic data: years and corresponding tree heights
X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0], [6.0], [7.0], [8.0], [9.0], [10.0]])  # Input: jaren / Input: years
y = np.array([[0.5], [1.6], [2.0], [2.4], [2.9], [3.2], [5.0], [6.5], [7.9], [9.5]])   # Output: hoogtes / Output: heights

mean_y = np.mean(y)
std_y  = np.std(y)


# Normaliseer de data (optioneel, maar vaak handig voor betere training) / Normalize the data (optional, but often useful for better training)
X = (X - np.mean(X)) / np.std(X)
y = (y - np.mean(y)) / np.std(y)


# Het model met 1 hidden laag (3 neuronen) en 1 output laag / The model with 1 hidden layer (3 neurons) and 1 output layer
model = Sequential([
    Dense(3, activation='sigmoid', input_shape=(1,)),  # Hidden laag met 3 neuronen en sigmoid activatie / Hidden layer with 3 neurons and sigmoid activation
    Dense(1, activation='linear')                     # Output laag (lineair voor regressie) / Output layer (linear for regression)
])



# Compileer het model met MSE als loss functie en SGD als optimizer / Compile the model with MSE as loss function and SGD as optimizer
model.compile(
    optimizer=SGD(learning_rate=0.01),  # Standard Gradient Descent met learning rate 0.01 / Standard Gradient Descent with learning rate 0.01
    loss='mean_squared_error',          # MSE als loss functie / MSE as loss function
    metrics=['mse']                      # Metriek om te monitoren / Metric to monitor
)

model.summary()  # Toon een samenvatting van het model / Show a summary of the model


# Train het model voor 1000 epochs (iteraties) / Train the model for 1000 epochs (iterations)
history = model.fit(
    X, y,
    epochs=1000,
    batch_size=1,  # Batch size = 1 voor SGD / Batch size = 1 for SGD
    verbose=0      # Toon progressie / Show progress
)


# Plot de loss (MSE) per epoch / Plot the loss (MSE) per epoch
plt.plot(history.history['loss'])
plt.title('Model Loss (MSE) tijdens training')
plt.xlabel('Epoch')
plt.ylabel('Mean Squared Error (MSE)')
plt.show()

# Voorspel de boomhoogtes voor de input jaren / Predict the tree heights for the input years
y_pred = model.predict(X)

# Plot de originele data en de voorspellingen / Plot the original data and the predictions
plt.scatter(X, y, label='Echte data', color='blue')
plt.scatter(X, y_pred, label='Voorspellingen', color='red')
plt.xlabel('Jaren (genormaliseerd)')
plt.ylabel('Hoogte (genormaliseerd)')
plt.legend()
plt.title('Voorspellingen vs Echte Data')
plt.show()

# Denormaliseer de voorspellingen om ze te vergelijken met de originele data / Denormalize the predictions to compare them with the original data
y_pred_denorm = y_pred * std_y + mean_y
print("Voorspelde hoogten (ge-denormaliseerd):", y_pred_denorm.flatten())

