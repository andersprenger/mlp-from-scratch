import matplotlib.pyplot as plt

def plot_loss_history(histories_dict):
    """
    Plota a evolução da função de perda para um ou mais modelos.
    histories_dict: Um dicionário onde a chave é o nome do modelo e o valor é a lista de perdas.
    """
    plt.figure(figsize=(10, 6))
    for name, history in histories_dict.items():
        plt.plot(history, label=name)
    plt.title('Histórico de Perda Durante o Treinamento')
    plt.xlabel('Época')
    plt.ylabel('Perda (Loss)')
    plt.legend()
    plt.grid(True)
    plt.show()

def plot_metrics_history(histories_dict, metric_name='F1-Score'):
    """
    Plota a evolução de uma métrica (ex: F1-Score) para um ou mais modelos.
    histories_dict: Um dicionário onde a chave é o nome do modelo e o valor é a lista da métrica.
    """
    plt.figure(figsize=(10, 6))
    for name, history in histories_dict.items():
        plt.plot(history, label=name)
    plt.title(f'Histórico de {metric_name} Durante o Treinamento')
    plt.xlabel('Época')
    plt.ylabel(metric_name)
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_gradient_flow(gradient_norms_history):
    """
    Plota a magnitude (norma L2) dos gradientes para cada camada em diferentes épocas.
    Isso ajuda a visualizar o problema de vanishing/exploding gradients.
    """
    if not gradient_norms_history:
        print("Nenhum histórico de gradientes para plotar.")
        return

    plt.figure(figsize=(12, 8))
    for epoch, norms in gradient_norms_history.items():
        plt.plot(range(len(norms)), norms, label=f'Época {epoch}', marker='o', linestyle='--')

    plt.title('Fluxo de Gradientes Através das Camadas')
    plt.xlabel('Índice da Camada (da entrada para a saída)')
    plt.ylabel('Norma L2 do Gradiente dos Pesos')
    plt.yscale('log') # Escala logarítmica é crucial para ver grandes diferenças de magnitude
    plt.legend()
    plt.grid(True)
    plt.show()