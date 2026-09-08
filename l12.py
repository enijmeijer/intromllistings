# Dense Layer with Python / Dense Layer met Python

import numpy as np
import tensorflow as tf

class MyDenseLayer(tf.keras.layers.Layer):
    def __init__(self, input_dim, output_dim):
        super(MyDenseLayer, self).__init__()

        # initialize weights and bias / initialiseer gewichten en bias
        self.w = self.add_weight([input_dim, output_dim])
        self.b = self.add_weight([1, output_dim])


    def call(self, inputs):
        # forward propagation of the inputs through the layer (matrix multiply inputs by weights and add bias) / forward propagation van de inputs door de laag (matrixvermenigvuldiging van inputs met gewichten en optellen van bias)
        z =  tf.matmul(inputs, self.w) + self.b

        # feed through activation function (sigmoid in this case) / door de activatiefunctie halen (in dit geval sigmoid)
        output =  tf.sigmoid(z)
        return output

# Example usage: / Voorbeeldgebruik:
input_dim = 4  # number of input features / aantal invoerkenmerken
output_dim = 3 # number of output classes (e.g., 3 digits: 0, 1, 2) / aantal uitvoerklassen (bijv. 3 cijfers: 0, 1, 2)
layer = MyDenseLayer(input_dim, output_dim)

# Dummy input data (e.g., 5 samples with 4 features each) / Dummy invoerdata (bijv. 5 samples met elk 4 kenmerken)
X = np.random.rand(5, input_dim).astype(np.float32)
print("Input to the single-layer neural network:\n", X)

# Forward pass / Voorwaartse doorgang
output = layer(X)
print("Output of the Dense Layer:\n", output.numpy())

