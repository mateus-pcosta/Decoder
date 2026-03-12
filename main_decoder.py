import numpy as np

from src.config import D_MODEL, D_FF, N_LAYERS, SENTENCE
from src.embedding import Vocabulary, EmbeddingTable, build_input_tensor
from src.encoder import TransformerEncoder
from src.mask import create_causal_mask
from src.attention import softmax
from src.cross_attention import cross_attention
from src.decoder import (
    TransformerDecoder,
    generate_next_token,
    VOCAB_SIZE,
    EOS_TOKEN_ID,
    EOS_TOKEN,
)

def build_encoder_output() -> tuple[np.ndarray, Vocabulary]:
    vocab     = Vocabulary()
    emb_table = EmbeddingTable(vocab.size, D_MODEL, seed=42)
    X         = build_input_tensor(SENTENCE, vocab, emb_table)

    encoder   = TransformerEncoder(D_MODEL, D_FF, N_LAYERS)
    Z         = encoder.forward(X)   # [1, seq_len, D_MODEL]

    return Z, vocab

# Máscara Causal (Look-Ahead Mask)

def demo_tarefa1() -> None:
    print("=" * 60)
    print("Máscara Causal (Look-Ahead Mask)")
    print("=" * 60)

    SEQ_LEN = 5

    # Criar a máscara
    M = create_causal_mask(SEQ_LEN)
    print(f"\n[1] Máscara causal M  (shape {M.shape}):")
    print(M)

    # Prova real: Q, K fictícios → scores → + M → Softmax
    rng = np.random.default_rng(0)
    Q = rng.standard_normal((1, SEQ_LEN, D_MODEL))
    K = rng.standard_normal((1, SEQ_LEN, D_MODEL))

    scores        = Q @ K.transpose(0, 2, 1) / np.sqrt(D_MODEL)
    scores_masked = scores + M    # broadcast: -inf bloqueia tokens futuros

    weights = softmax(scores_masked)

    print(f"\n[2] Pesos de atenção após Softmax  (shape {weights.shape}):")
    print(np.round(weights[0], 4))

    # verificação: triângulo superior deve ser estritamente 0
    upper = weights[0][np.triu(np.ones((SEQ_LEN, SEQ_LEN), dtype=bool), k=1)]
    assert np.allclose(upper, 0.0), "FALHA: existem valores > 0 no triângulo superior!"
    print("\n[OK] Todas as probabilidades de tokens futuros são estritamente 0.0")


# Ponte Encoder-Decoder (Cross-Attention)

def demo_tarefa2(encoder_out: np.ndarray, vocab: Vocabulary) -> None:
    print("\n" + "=" * 60)
    print("Ponte Encoder-Decoder (Cross-Attention)")
    print("=" * 60)

    tokens = vocab.encode(SENTENCE)
    seq_len_enc = encoder_out.shape[1]

    print(f"\n[1] Frase de entrada (encoder)  : \"{SENTENCE}\"")
    print(f"    Tokens                       : {[vocab.id_to_word[i] for i in tokens]}")
    print(f"    encoder_out shape            : {encoder_out.shape}")
    #       ^ shape real [1, seq_len_enc, D_MODEL]

    # Simula o estado do decoder: as 3 primeiras palavras geradas até agora
    # (em um modelo real viriam do embedding + positional encoding do decoder)
    decoder_tokens = ["<START>", "banco", "bloqueou"]
    seq_len_dec    = len(decoder_tokens)
    rng            = np.random.default_rng(1)
    decoder_state  = rng.standard_normal((1, seq_len_dec, D_MODEL))

    print(f"\n[2] Tokens já gerados (decoder) : {decoder_tokens}")
    print(f"    decoder_state shape          : {decoder_state.shape}")

    # Cross-Attention: Q ← decoder, K/V ← encoder
    context = cross_attention(encoder_out, decoder_state)

    print(f"\n[3] Contexto (saída da Cross-Attention):")
    print(f"    shape  = {context.shape}  (cada token do decoder agora")
    print(f"            carrega informacao de todos os {seq_len_enc} tokens do encoder)")
    print(f"    mean   = {context.mean():.6f}")
    print(f"    std    = {context.std():.6f}")
    print(f"\n    Primeiros 8 valores do token 'banco' no decoder:")
    print(f"    {context[0, 1, :8]}")
    print("\n[OK] Cross-Attention calculada sem máscara causal.")


# Loop de Inferência Auto-Regressivo

def demo_tarefa3(encoder_out: np.ndarray, vocab: Vocabulary) -> None:
    print("\n" + "=" * 60)
    print("Loop de Inferência Auto-Regressivo")
    print("=" * 60)

    MAX_STEPS    = 20
    EOS_NO_PASSO = 6   # passo em que se força o <EOS> para demonstrar a parada

    # encoder_out  — mesma frase usada como contexto
    print(f"\n[1] Contexto do encoder         : \"{SENTENCE}\"")
    print(f"    encoder_out shape            : {encoder_out.shape}")
    print(f"    Vocabulário fictício         : {VOCAB_SIZE} tokens")

    # sequência inicial do decoder
    current_sequence: list[str] = ["<START>"]

    print(f"\n[2] Sequência inicial            : {current_sequence}")
    print(f"    (no passo {EOS_NO_PASSO} o <EOS> sera injetado para demonstrar a parada)")
    print(f"\n[Loop de inferência]")

    step = 0
    while step < MAX_STEPS:
        step += 1

        # chama generate_next_token com o encoder_out real 
        probs = generate_next_token(
            current_sequence, encoder_out, d_model=D_MODEL, seed=step
        )

        # no passo EOS_NO_PASSO injeta <EOS> como token mais provável
        # (simula o modelo decidindo terminar a frase)
        if step == EOS_NO_PASSO:
            probs = np.zeros(VOCAB_SIZE)
            probs[EOS_TOKEN_ID] = 1.0

        next_token_id = int(np.argmax(probs))

        # mapeia para palavra do vocab se o id existir, senão word_N
        if next_token_id == EOS_TOKEN_ID:
            next_token = EOS_TOKEN
        elif next_token_id < vocab.size:
            next_token = vocab.id_to_word[next_token_id]
        else:
            next_token = f"word_{next_token_id}"

        print(f"  passo {step:2d} | argmax={next_token_id:5d} | "
              f"prob={probs[next_token_id]:.4f} | token='{next_token}'")

        current_sequence.append(next_token)

        if next_token_id == EOS_TOKEN_ID or next_token == EOS_TOKEN:
            print(f"\n[STOP] Token '{EOS_TOKEN}' detectado.")
            break
    else:
        print(f"\n[STOP] Limite de {MAX_STEPS} passos atingido.")

    frase_final = " ".join(
        t for t in current_sequence if t not in ("<START>", EOS_TOKEN)
    )
    print(f"\n[3] Frase gerada : {current_sequence}")
    print(f"    Texto limpo  : \"{frase_final}\"")

#  MAIN

def main() -> None:
    print("=" * 60)
    print("Implementando o Decoder")
    print("  (numpy · from scratch)")
    print("=" * 60)

    print(f"\n[Encoder]  processando: \"{SENTENCE}\"\n")
    encoder_out, vocab = build_encoder_output()
    print(f"\n  encoder_out final: {encoder_out.shape}\n")

    demo_tarefa1()
    demo_tarefa2(encoder_out, vocab)
    demo_tarefa3(encoder_out, vocab)

    print("\n" + "=" * 60)
    print("  Pipeline concluído com sucesso.")
    print("=" * 60)


if __name__ == "__main__":
    main()
