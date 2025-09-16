import numpy as np

class Initializer:
    """Classe base para inicializadores de pesos."""
    def __call__(self, input_size, output_size):
        raise NotImplementedError

class RandomNormal(Initializer):
    """Inicializador que gera tensores com uma distribuição normal."""
    def __init__(self, stddev=0.01):
        self.stddev = stddev

    def __call__(self, input_size, output_size):
        return np.random.randn(input_size, output_size) * self.stddev

class RandomUniform(Initializer):
    """Inicializador que gera tensores com uma distribuição uniforme."""
    def __call__(self, input_size, output_size):
        limit = 1. / np.sqrt(input_size)
        return np.random.uniform(-limit, limit, size=(input_size, output_size))

class Xavier(Initializer):
    """
    Inicializador Xavier (ou Glorot).
    Ideal para camadas com ativações Tanh ou Sigmoid.
    """
    def __call__(self, input_size, output_size):
        # Xavier/Glorot Normal
        stddev = np.sqrt(2. / (input_size + output_size))
        return np.random.randn(input_size, output_size) * stddev

class He(Initializer):
    """
    Inicializador He.
    Ideal para camadas com ativação ReLU e suas variantes.
    """
    def __call__(self, input_size, output_size):
        # He Normal
        stddev = np.sqrt(2. / input_size)
        return np.random.randn(input_size, output_size) * stddev