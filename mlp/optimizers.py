import numpy as np

class Optimizer:
    """Classe base para otimizadores."""
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate

    def update_params(self, layer):
        raise NotImplementedError

class SGD(Optimizer):
    """Otimizador de Gradiente Descendente Estocástico."""
    def update_params(self, layer):
        # O SGD só pode atualizar camadas que têm parâmetros (pesos e bias), como a camada Densa.
        if hasattr(layer, 'weights'):
            # A regra de atualização é simples: subtrai o gradiente multiplicado pela taxa de aprendizado.
            # Isso move os pesos na direção oposta ao gradiente, "descendo" a função de custo.
            layer.weights -= self.learning_rate * layer.weights_gradient
            layer.bias -= self.learning_rate * layer.bias_gradient

class Adam(Optimizer):
    """Otimizador Adam."""
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        # learning_rate: O tamanho do passo, assim como no SGD.
        # beta1: Coeficiente de decaimento para a média móvel dos gradientes (momento). Próximo de 1.
        # beta2: Coeficiente de decaimento para a média móvel dos gradientes ao quadrado. Próximo de 1.
        # epsilon: Um valor muito pequeno para evitar divisão por zero na atualização.
        super().__init__(learning_rate)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m = {}  # Dicionário para guardar o 1º momento (média móvel dos gradientes, "momentum")
        self.v = {}  # Dicionário para guardar o 2º momento (média móvel dos gradientes ao quadrado, "RMSprop")
        self.t = 0   # Contador de passos de tempo (épocas), usado para a correção de viés.

    def increment_step(self):
        self.t += 1

    def update_params(self, layer):
        # O Adam, assim como o SGD, só atua em camadas com parâmetros.
        if not hasattr(layer, 'weights'):
            return

        # Usa o ID da camada na memória para garantir que cada camada tenha seus próprios 'm' e 'v'.
        layer_id = id(layer)
        # Se for a primeira vez que vemos esta camada, inicializamos seus momentos 'm' e 'v' com zeros.
        if layer_id not in self.m:
            self.m[layer_id] = {'weights': np.zeros_like(layer.weights), 'bias': np.zeros_like(layer.bias)}
            self.v[layer_id] = {'weights': np.zeros_like(layer.weights), 'bias': np.zeros_like(layer.bias)}

        # Atualização para os PESOS...

        # 1. Calcula a média móvel dos gradientes (1º momento, 'm').
        # É uma combinação do momento anterior com o gradiente atual.
        self.m[layer_id]['weights'] = self.beta1 * self.m[layer_id]['weights'] + (1 - self.beta1) * layer.weights_gradient
        
        # 2. Calcula a média móvel dos gradientes ao quadrado (2º momento, 'v').
        self.v[layer_id]['weights'] = self.beta2 * self.v[layer_id]['weights'] + (1 - self.beta2) * np.power(layer.weights_gradient, 2)
        
        # 3. Corrige o viés (bias) de 'm' e 'v', que são inicializados em zero.
        # Esta correção é importante principalmente no início do treinamento.
        m_hat = self.m[layer_id]['weights'] / (1 - self.beta1 ** self.t)
        v_hat = self.v[layer_id]['weights'] / (1 - self.beta2 ** self.t)
        
        # 4. Atualiza os pesos. A taxa de aprendizado é adaptada para cada peso.
        # A atualização é o momento corrigido (m_hat) dividido pela raiz do segundo momento corrigido (v_hat).
        layer.weights -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)

        # Atualização para o BIAS (mesmo processo dos pesos)...

        # 1. Calcula o 1º momento para o bias.
        self.m[layer_id]['bias'] = self.beta1 * self.m[layer_id]['bias'] + (1 - self.beta1) * layer.bias_gradient
        
        # 2. Calcula o 2º momento para o bias.
        self.v[layer_id]['bias'] = self.beta2 * self.v[layer_id]['bias'] + (1 - self.beta2) * np.power(layer.bias_gradient, 2)

        # 3. Corrige o viés de 'm' e 'v' para o bias.
        m_hat_bias = self.m[layer_id]['bias'] / (1 - self.beta1 ** self.t)
        v_hat_bias = self.v[layer_id]['bias'] / (1 - self.beta2 ** self.t)

        # 4. Atualiza os parâmetros do bias.
        layer.bias -= self.learning_rate * m_hat_bias / (np.sqrt(v_hat_bias) + self.epsilon)
