import numpy as np

from .layers import EncoderLayer


class TransformerEncoder:
    def __init__(self, d_model: int, d_ff: int, n_layers: int = 6) -> None:
        self.d_model  = d_model
        self.n_layers = n_layers
        # seed distinto por camada garante que os pesos não sejam espelhados
        self.layers = [
            EncoderLayer(d_model, d_ff, seed=i * 7)
            for i in range(n_layers)
        ]

    def forward(self, X: np.ndarray) -> np.ndarray:
        print(f"  [Entrada]  shape = {X.shape}")
        for i, layer in enumerate(self.layers):
            X = layer.forward(X)
            print(f"  [Camada {i + 1}] shape = {X.shape}")
        print(f"  [Saida Z]  shape = {X.shape}")
        return X
