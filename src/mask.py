import numpy as np


def create_causal_mask(seq_len: int) -> np.ndarray:
    """
    Cria a máscara causal (Look-Ahead Mask) de shape [seq_len, seq_len].

    - Triângulo inferior + diagonal principal  →  0
    - Triângulo superior                        →  -inf

    Ao somar esta máscara aos scores QK^T antes do Softmax, os tokens futuros
    recebem probabilidade estritamente 0 após o Softmax.
    """
    # cria matriz de -inf
    mask = np.full((seq_len, seq_len), -np.inf)

    # zera a diagonal principal e o triângulo inferior (posições permitidas)
    mask = np.triu(mask, k=1)  # mantém apenas o triângulo superior em -inf

    return mask
