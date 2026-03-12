# Hiperparâmetros do Transformer Encoder

# paper original usa 512; 64 permite rodar em CPU sem custo
D_MODEL: int = 64

# paper usa 2048 (4x d_model); mantemos a proporção
D_FF: int = 256

N_LAYERS: int = 6
BATCH_SIZE: int = 1

SENTENCE: str = "o banco bloqueou o cartao de credito"

# evita divisão por zero dentro da raiz quadrada na LayerNorm
LAYER_NORM_EPS: float = 1e-6
