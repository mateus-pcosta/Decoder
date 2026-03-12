import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    # subtrai o máximo por linha para evitar overflow no np.exp (trick numérico)
    x_shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(x_shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def scaled_dot_product_attention(
    Q: np.ndarray, K: np.ndarray, V: np.ndarray
) -> np.ndarray:
    d_k = Q.shape[-1]

    # transpõe apenas as duas últimas dimensões para preservar o eixo de batch
    scores = Q @ K.transpose(0, 2, 1)

    # divisão por sqrt(d_k) evita que o dot-product cresça com d_k e sature o softmax
    scores = scores / np.sqrt(d_k)

    weights = softmax(scores)
    return weights @ V


class SelfAttention:
    def __init__(self, d_model: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        # inicialização He: mantém variância estável em redes profundas
        scale = np.sqrt(2.0 / d_model)
        self.W_Q = rng.standard_normal((d_model, d_model)) * scale
        self.W_K = rng.standard_normal((d_model, d_model)) * scale
        self.W_V = rng.standard_normal((d_model, d_model)) * scale

    def forward(self, X: np.ndarray) -> np.ndarray:
        Q = X @ self.W_Q
        K = X @ self.W_K
        V = X @ self.W_V
        return scaled_dot_product_attention(Q, K, V)
