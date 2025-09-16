from .losses import MeanSquaredError, BinaryCrossEntropy
from .optimizers import Adam
from .serialization import save_model, load_model
from sklearn.metrics import f1_score, r2_score

import numpy as np

class MLP:
    """Classe do Perceptron de Múltiplas Camadas."""
    def __init__(self, layers=None, loss='mse', optimizer=None):
        self.layers = layers if layers is not None else []
        self.loss_history = []
        self.val_loss_history = []
        self.val_metrics_history = {} # Dicionário para métricas como F1-Score
        self.gradient_norms_history = {}  # Dicionário para armazenar normas de gradientes por época

        if loss == 'mse':
            self.loss_function = MeanSquaredError()
        elif loss == 'bce':
            self.loss_function = BinaryCrossEntropy()
        else:
            raise ValueError(f"Função de perda desconhecida: {loss}")
        
        # Se nenhum otimizador for fornecido, usa Adam como padrão.
        self.optimizer = optimizer if optimizer is not None else Adam()

    def predict(self, input_data):
        """Realiza a predição para uma nova entrada (forward pass)."""
        output = input_data
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def train(self, X_train, y_train, epochs, validation_data=None):
        """Treina o modelo."""
        print("Iniciando treinamento...")
        val_loss = None

        for epoch in range(epochs):
            # --- 1. Etapa de Avaliação ---
            # Executa um forward pass nos dados de validação para monitorar o desempenho.
            if validation_data:
                X_val, y_val = validation_data
                val_output = self.predict(X_val)
                val_loss = self.loss_function.forward(val_output, y_val)
                self.val_loss_history.append(val_loss)
                
                # Calcula métricas de validação apropriadas para a tarefa
                if self.loss_function.__class__.__name__ == 'BinaryCrossEntropy':
                    if 'f1' not in self.val_metrics_history:
                        self.val_metrics_history['f1'] = []
                    y_pred_class = (val_output > 0.5).astype(int)
                    f1 = f1_score(y_val, y_pred_class)
                    self.val_metrics_history['f1'].append(f1)
                elif self.loss_function.__class__.__name__ == 'MeanSquaredError':
                    if 'r2' not in self.val_metrics_history:
                        self.val_metrics_history['r2'] = []
                    r2 = r2_score(y_val, val_output)
                    self.val_metrics_history['r2'].append(r2)

            # --- 2. Forward Pass (Treino) ---
            # Propaga os dados de treino pela rede para obter a saída.
            output = self.predict(X_train)

            # --- 3. Cálculo da Perda (Treino) ---
            # Compara a saída do modelo com os valores reais para calcular a perda.
            epoch_loss = self.loss_function.forward(output, y_train)
            self.loss_history.append(epoch_loss)

            # --- 4. Backward Pass (Retropropagação) ---
            # Calcula os gradientes da perda em relação aos parâmetros de cada camada.
            gradient = self.loss_function.backward(output, y_train)
            for layer in reversed(self.layers):
                gradient = layer.backward(gradient)

            # --- 5. Atualização de Pesos ---
            # Incrementa o passo do otimizador (importante para o Adam).
            if hasattr(self.optimizer, 'increment_step'):
                self.optimizer.increment_step()
            # Usa o otimizador para ajustar os pesos e biases com base nos gradientes calculados.
            for layer in self.layers:
                self.optimizer.update_params(layer)

            # --- 6. Logging e Monitoramento ---
            if (epoch + 1) % 5 == 0:
                epoch_norms = []
                for layer in self.layers:
                    if hasattr(layer, 'weights_gradient'):
                        epoch_norms.append(np.linalg.norm(layer.weights_gradient))
                self.gradient_norms_history[epoch + 1] = epoch_norms

                log_message = f"Época {epoch + 1}/{epochs}, Perda: {epoch_loss:.6f}"
                if val_loss is not None:
                    log_message += f", Perda de Validação: {val_loss:.6f}"
                if 'f1' in self.val_metrics_history:
                    log_message += f", F1-Score Val: {self.val_metrics_history['f1'][-1]:.4f}"
                if 'r2' in self.val_metrics_history:
                    log_message += f", R² Score Val: {self.val_metrics_history['r2'][-1]:.4f}"
                print(log_message)

        print("Treinamento concluído.")

    def save(self, filepath):
        save_model(self, filepath)

    def load(self, filepath):
        load_model(self, filepath)