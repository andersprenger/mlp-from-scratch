import numpy as np

class Activation:
    """Classe base para funções de ativação."""
    def forward(self, input_data):
        self.input = input_data
        raise NotImplementedError

    def backward(self, output_gradient):
        raise NotImplementedError

class Sigmoid(Activation):
    """Função de ativação Sigmoid."""
    def forward(self, input_data):
        self.input = input_data
        self.output = 1 / (1 + np.exp(-input_data))
        return self.output

    def backward(self, output_gradient):
        """Calcula o gradiente da Sigmoid."""
        gradient = self.output * (1 - self.output)
        return output_gradient * gradient

class Tanh(Activation):
    """Função de ativação Tangente Hiperbólica."""
    def forward(self, input_data):
        self.input = input_data
        # Implementando a fórmula fundamental: (e^x - e^-x) / (e^x + e^-x)
        e_pos = np.exp(input_data)
        e_neg = np.exp(-input_data)
        self.output = (e_pos - e_neg) / (e_pos + e_neg)
        return self.output

    def backward(self, output_gradient):
        """Calcula o gradiente da Tanh."""
        gradient = (1 - self.output ** 2)
        return output_gradient * gradient

class ReLU(Activation):
    """Função de ativação ReLU (Rectified Linear Unit)."""
    def forward(self, input_data):
        self.input = input_data
        self.output = np.maximum(0, input_data)
        return self.output

    def backward(self, output_gradient):
        """Calcula o gradiente da ReLU."""
        gradient = (self.input > 0)
        return output_gradient * gradient

class LeakyReLU(Activation):
    """Função de ativação Leaky ReLU."""
    def __init__(self, alpha=0.01):
        self.alpha = alpha

    def forward(self, input_data):
        self.input = input_data
        self.output = np.where(self.input > 0, self.input, self.alpha * self.input)
        return self.output

    def backward(self, output_gradient):
        """Calcula o gradiente da Leaky ReLU."""
        gradient = np.where(self.input > 0, 1, self.alpha)
        return output_gradient * gradient

class Linear(Activation):
    """Função de ativação Linear (identidade)."""
    def forward(self, input_data):
        self.input = input_data
        self.output = input_data
        return self.output

    def backward(self, output_gradient):
        """
        Calcula o gradiente da função Linear.
        A derivada da função identidade é 1, então o gradiente que entra é o mesmo que sai.
        """
        return output_gradient

class Softmax(Activation):
    """
    Função de ativação Softmax.
    Usada para classificação multiclasse, transforma logits em uma distribuição de probabilidade.
    """
    def forward(self, input_data):
        self.input = input_data
        # Subtrai o máximo para estabilidade numérica, evitando overflow com exp()
        exp_values = np.exp(input_data - np.max(input_data, axis=1, keepdims=True))
        # Normaliza para obter as probabilidades
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output = probabilities
        return self.output

    def backward(self, output_gradient):
        """
        Calcula o gradiente da Softmax.
        Esta é uma implementação mais complexa (produto Jacobiano-vetor).
        """
        # Cria um array para armazenar o gradiente de entrada
        input_gradient = np.empty_like(output_gradient)
        for i, (single_output, single_gradient) in enumerate(zip(self.output, output_gradient)):
            s = single_output.reshape(-1, 1)
            jacobian_matrix = np.diagflat(s) - np.dot(s, s.T)
            input_gradient[i] = np.dot(jacobian_matrix, single_gradient)
        return input_gradient