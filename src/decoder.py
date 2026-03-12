import numpy as np

from .attention import softmax
from .cross_attention import CrossAttention
from .layers import FeedForward, layer_norm
from .mask import create_causal_mask

class MaskedSelfAttention:

    def __init__(self, d_model: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / d_model)
        self.W_Q = rng.standard_normal((d_model, d_model)) * scale
        self.W_K = rng.standard_normal((d_model, d_model)) * scale
        self.W_V = rng.standard_normal((d_model, d_model)) * scale

    def forward(self, X: np.ndarray) -> np.ndarray:
        """X: [batch, seq_len, d_model]"""
        Q = X @ self.W_Q
        K = X @ self.W_K
        V = X @ self.W_V

        d_k = Q.shape[-1]
        seq_len = X.shape[1]

        scores = Q @ K.transpose(0, 2, 1) / np.sqrt(d_k)  # [batch, seq, seq]

        # injeta a máscara causal: soma -inf nas posições futuras
        mask = create_causal_mask(seq_len)   # [seq, seq]
        scores = scores + mask               # broadcast sobre o eixo de batch

        weights = softmax(scores)
        return weights @ V

# Decoder Layer = Masked Self-Attention + Cross-Attention + FFN
class DecoderLayer:
    def __init__(self, d_model: int, d_ff: int, seed: int = 0) -> None:
        self.masked_attn  = MaskedSelfAttention(d_model, seed=seed)
        self.cross_attn   = CrossAttention(d_model, seed=seed + 1)
        self.ffn          = FeedForward(d_model, d_ff, seed=seed + 2)

    def forward(
        self,
        X: np.ndarray,             # [batch, seq_dec, d_model]
        encoder_out: np.ndarray,   # [batch, seq_enc, d_model]
    ) -> np.ndarray:

        # sub-camada 1: Masked Self-Attention + residual + norm
        X = layer_norm(X + self.masked_attn.forward(X))

        # sub-camada 2: Cross-Attention + residual + norm
        X = layer_norm(X + self.cross_attn.forward(encoder_out, X))

        # sub-camada 3: Feed-Forward + residual + norm
        X = layer_norm(X + self.ffn.forward(X))

        return X


# Transformer Decoder (empilha N DecoderLayers)
class TransformerDecoder:
    def __init__(self, d_model: int, d_ff: int, n_layers: int = 6) -> None:
        self.layers = [
            DecoderLayer(d_model, d_ff, seed=i * 7)
            for i in range(n_layers)
        ]

    def forward(
        self,
        X: np.ndarray,           # [batch, seq_dec, d_model]
        encoder_out: np.ndarray, # [batch, seq_enc, d_model]
    ) -> np.ndarray:
        for layer in self.layers:
            X = layer.forward(X, encoder_out)
        return X

# -Geração auto-regressiva (Mock)

# Vocabulário fictício com tokens especiais
VOCAB_SIZE = 10_000
EOS_TOKEN_ID = 1          # índice reservado para <EOS>
EOS_TOKEN = "<EOS>"

MOCK_VOCAB: dict[int, str] = {
    0: "<START>",
    1: "<EOS>",
    2: "o",
    3: "rato",
    4: "roeu",
    5: "a",
    6: "roupa",
    7: "do",
    8: "rei",
    9: "de",
}
# demais ids ficam como "word_N"
for _i in range(10, VOCAB_SIZE):
    MOCK_VOCAB[_i] = f"word_{_i}"


def generate_next_token(
    current_sequence: list[str],
    encoder_out: np.ndarray,
    d_model: int = 64,
    seed: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)   # seed=None → não-determinístico

    seq_dec = len(current_sequence)

    # simulação do embedding da sequência atual 
    decoder_input = rng.standard_normal((1, seq_dec, d_model))

    # forward pass pelo decoder 
    decoder = TransformerDecoder(d_model, d_model * 4, n_layers=2)
    decoder_out = decoder.forward(decoder_input, encoder_out)
    # pega o vetor do último token gerado: [1, d_model]
    last_hidden = decoder_out[:, -1, :]   # [1, d_model]

    # projeção linear para o vocabulário 
    W_out = rng.standard_normal((d_model, VOCAB_SIZE)) * np.sqrt(1.0 / d_model)
    logits = last_hidden @ W_out   # [1, VOCAB_SIZE]

    # softmax → distribuição de probabilidades 
    logits_shifted = logits - np.max(logits)
    probs = np.exp(logits_shifted) / np.sum(np.exp(logits_shifted))

    return probs.squeeze()   # [VOCAB_SIZE]
