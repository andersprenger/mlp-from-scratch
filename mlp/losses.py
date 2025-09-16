import numpy as np

class Loss:
    """Classe base para funções de perda."""
    def forward(self, y_pred, y_true):
        raise NotImplementedError

    def backward(self, y_pred, y_true):
        raise NotImplementedError

class MeanSquaredError(Loss):
    """Função de custo de Erro Quadrático Médio (MSE)."""
    def forward(self, y_pred, y_true):
        """Calcula a perda."""
        return np.mean(np.power(y_true - y_pred, 2))

    def backward(self, y_pred, y_true):
        """Calcula o gradiente da perda em relação à saída da rede."""
        return 2 * (y_pred - y_true) / y_true.size
    
class BinaryCrossEntropy(Loss):
    """
    Função de custo de Entropia Cruzada Binária (BCE).
    Ideal para problemas de classificação binária.
    """
    def forward(self, y_pred, y_true):
        """
        Calcula a perda. Adiciona um epsilon para evitar log(0).
        """
        epsilon = 1e-15
        y_pred_clipped = np.clip(y_pred, epsilon, 1 - epsilon)
        
        # Fórmula correta da BCE, com a média para o lote
        loss = -np.mean(y_true * np.log(y_pred_clipped) + (1 - y_true) * np.log(1 - y_pred_clipped))
        return loss

    def backward(self, y_pred, y_true):
        """
        Calcula o gradiente da BCE em relação à saída da rede.
        """
        epsilon = 1e-15
        y_pred_clipped = np.clip(y_pred, epsilon, 1 - epsilon)
        
        return (y_pred_clipped - y_true) / (y_pred_clipped * (1 - y_pred_clipped) * y_true.size)