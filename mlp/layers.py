import numpy as np
from .activations import Activation
from .initializers import RandomNormal


class Layer:
    """Classe base para camadas."""
    def __init__(self):
        self.input = None
        self.output = None

    def forward(self, input_data):
        raise NotImplementedError

    def backward(self, output_gradient):
        raise NotImplementedError

class Dense(Layer):
    """Camada Densa (Totalmente Conectada)."""
    def __init__(self, input_size, output_size, activation=None, initializer=None):
        super().__init__()
        self.activation = activation
        
        # Usa o inicializador fornecido ou um padrão
        self.initializer = initializer if initializer is not None else RandomNormal()
        self.weights = self.initializer(input_size, output_size)
        
        self.bias = np.zeros((1, output_size))
        self.weights_gradient = None
        self.bias_gradient = None

    def forward(self, input_data):
        """Calcula a saída da camada: A = activation(XW + b)"""
        self.input = input_data
        # Cálculo linear
        linear_output = np.dot(self.input, self.weights) + self.bias
        
        # Aplica a função de ativação, se houver
        self.output = self.activation.forward(linear_output) if self.activation else linear_output
        
        return self.output

    def backward(self, output_gradient):
        """Calcula os gradientes para pesos e bias."""
        # Retropropaga através da função de ativação, se houver
        if self.activation:
            output_gradient = self.activation.backward(output_gradient)

        # Gradiente dos pesos
        self.weights_gradient = np.dot(self.input.T, output_gradient)
        # Gradiente do bias
        self.bias_gradient = np.sum(output_gradient, axis=0, keepdims=True)
        
        # Gradiente de entrada para a camada anterior
        input_gradient = np.dot(output_gradient, self.weights.T)

        return input_gradient