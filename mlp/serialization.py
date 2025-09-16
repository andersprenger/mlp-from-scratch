import numpy as np
from .layers import Dense
from .optimizers import Adam

def save_model(model, filepath):
    """Salva os parâmetros do modelo e o estado do otimizador em um arquivo .npz."""
    print(f"Salvando modelo em {filepath}...")
    
    save_dict = {}
    # Salva os parâmetros de cada camada
    for i, layer in enumerate(model.layers):
        if isinstance(layer, Dense):
            save_dict[f'layer_{i}_weights'] = layer.weights
            save_dict[f'layer_{i}_bias'] = layer.bias

    # Salva o estado do otimizador Adam
    if isinstance(model.optimizer, Adam):
        save_dict['optimizer_t'] = np.array(model.optimizer.t)
        for i, layer in enumerate(model.layers):
            if isinstance(layer, Dense):
                layer_id = id(layer)
                if layer_id in model.optimizer.m:
                    save_dict[f'optimizer_m_weights_{i}'] = model.optimizer.m[layer_id]['weights']
                    save_dict[f'optimizer_m_bias_{i}'] = model.optimizer.m[layer_id]['bias']
                    save_dict[f'optimizer_v_weights_{i}'] = model.optimizer.v[layer_id]['weights']
                    save_dict[f'optimizer_v_bias_{i}'] = model.optimizer.v[layer_id]['bias']
    
    np.savez(filepath, **save_dict)
    print("Modelo salvo com sucesso.")

def load_model(model, filepath):
    """Carrega os parâmetros do modelo e o estado do otimizador de um arquivo .npz."""
    print(f"Carregando modelo de {filepath}...")
    data = np.load(filepath, allow_pickle=True)

    # Carrega os parâmetros para cada camada
    for i, layer in enumerate(model.layers):
        if isinstance(layer, Dense):
            layer.weights = data[f'layer_{i}_weights']
            layer.bias = data[f'layer_{i}_bias']

    # Carrega o estado do otimizador Adam
    if isinstance(model.optimizer, Adam) and 'optimizer_t' in data:
        model.optimizer.t = int(data['optimizer_t'])
        for i, layer in enumerate(model.layers):
            if isinstance(layer, Dense) and f'optimizer_m_weights_{i}' in data:
                model.optimizer.m[id(layer)] = {'weights': data[f'optimizer_m_weights_{i}'], 'bias': data[f'optimizer_m_bias_{i}']}
                model.optimizer.v[id(layer)] = {'weights': data[f'optimizer_v_weights_{i}'], 'bias': data[f'optimizer_v_bias_{i}']}
    print("Modelo carregado com sucesso.")