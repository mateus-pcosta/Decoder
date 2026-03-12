import numpy as np

from .attention import softmax


class CrossAttention:
    def __init__(self, d_model: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / d_model)

        # Q vem do decoder, K e V vêm do encoder
        self.W_Q = rng.standard_normal((d_model, d_model)) * scale
        self.W_K = rng.standard_normal((d_model, d_model)) * scale
        self.W_V = rng.standard_normal((d_model, d_model)) * scale

    def forward(
        self,
        encoder_out: np.ndarray,    # [batch, seq_enc, d_model]
        decoder_state: np.ndarray,  # [batch, seq_dec, d_model]
    ) -> np.ndarray:
 
        # projeções
        Q = decoder_state @ self.W_Q   # [batch, seq_dec, d_model]
        K = encoder_out   @ self.W_K   # [batch, seq_enc, d_model]
        V = encoder_out   @ self.W_V   # [batch, seq_enc, d_model]

        d_k = Q.shape[-1]

        # scores: [batch, seq_dec, seq_enc]
        # transpõe apenas as duas últimas dimensões (preserva eixo de batch)
        scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d_k)

        # sem máscara causal: o decoder enxerga toda a frase do encoder
        weights = softmax(scores)        # [batch, seq_dec, seq_enc]
        context = weights @ V            # [batch, seq_dec, d_model]

        return context

# Função funcional (sem estado) 

def cross_attention(
    encoder_out: np.ndarray,    # [batch, seq_enc, d_model]
    decoder_state: np.ndarray,  # [batch, seq_dec, d_model]
) -> np.ndarray:
    rng = np.random.default_rng(42)
    d_model = encoder_out.shape[-1]
    scale = np.sqrt(2.0 / d_model)

    W_Q = rng.standard_normal((d_model, d_model)) * scale
    W_K = rng.standard_normal((d_model, d_model)) * scale
    W_V = rng.standard_normal((d_model, d_model)) * scale

    Q = decoder_state @ W_Q
    K = encoder_out   @ W_K
    V = encoder_out   @ W_V

    d_k = Q.shape[-1]
    scores  = Q @ K.transpose(0, 2, 1) / np.sqrt(d_k)
    weights = softmax(scores)
    return weights @ V
