# Dense Layer with Python

import numpy as np
import tensorflow as tf

class MyDenseLayer(tf.keras.layers.Layer):
    def __init__(self, input_dim, output_dim):
        super(MyDenseLayer, self).__init__()

        # initialize weights and bias
        self.w = self.add_weight([input_dim, output_dim])
        self.b = self.add_weight([1, output_dim])


    def call(self, inputs):
        # forward propagation of the inputs through the layer (matrix multiply inputs by weights and add bias)
        z =  tf.matmul(inputs, self.w) + self.b

        # feed through activation function (sigmoid in this case)
        output =  tf.sigmoid(z)
        return output

# Example usage:
input_dim = 4  # number of input features
output_dim = 3 # number of output classes (e.g., 3 digits: 0, 1, 2)
layer = MyDenseLayer(input_dim, output_dim)

# Dummy input data (e.g., 5 samples with 4 features each)
X = np.random.rand(5, input_dim).astype(np.float32)
print("Input to the single-layer neural network:\n", X)

# Forward pass
output = layer(X)
print("Output of the Dense Layer:\n", output.numpy())

