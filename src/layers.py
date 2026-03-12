import numpy as np

from .attention import SelfAttention
from .config import LAYER_NORM_EPS


def layer_norm(X: np.ndarray, eps: float = LAYER_NORM_EPS) -> np.ndarray:
    # normaliza ao longo dos features (axis=-1), não ao longo do batch
    mean = np.mean(X, axis=-1, keepdims=True)
    var  = np.var(X,  axis=-1, keepdims=True)
    return (X - mean) / np.sqrt(var + eps)


class FeedForward:
    def __init__(self, d_model: int, d_ff: int, seed: int = 1) -> None:
        rng = np.random.default_rng(seed)
        scale1 = np.sqrt(2.0 / d_model)
        scale2 = np.sqrt(2.0 / d_ff)

        # W1 expande o espaço (d_model -> d_ff) para capturar não-linearidades
        self.W1 = rng.standard_normal((d_model, d_ff)) * scale1
        self.b1 = np.zeros(d_ff)

        # W2 projeta de volta para d_model, mantendo o shape ao longo do encoder
        self.W2 = rng.standard_normal((d_ff, d_model)) * scale2
        self.b2 = np.zeros(d_model)

    def forward(self, X: np.ndarray) -> np.ndarray:
        hidden = np.maximum(0.0, X @ self.W1 + self.b1)  # ReLU
        return hidden @ self.W2 + self.b2


class EncoderLayer:
    def __init__(self, d_model: int, d_ff: int, seed: int = 0) -> None:
        self.attention = SelfAttention(d_model, seed=seed)
        # seed+1 garante pesos distintos entre atenção e FFN na mesma camada
        self.ffn = FeedForward(d_model, d_ff, seed=seed + 1)

    def forward(self, X: np.ndarray) -> np.ndarray:
        # conexão residual 1: soma X antes da atenção para preservar o sinal original
        X_att   = self.attention.forward(X)
        X_norm1 = layer_norm(X + X_att)

        # conexão residual 2: idem para a FFN
        X_ffn = self.ffn.forward(X_norm1)
        X_out = layer_norm(X_norm1 + X_ffn)

        return X_out
