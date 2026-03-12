# Implementando o Decoder

Continuação do (https://github.com/mateus-pcosta/From-Scratch), onde o Encoder foi construído do zero com NumPy. Aqui os blocos matemáticos centrais do **Decoder** do Transformer são implementados, culminando em um loop de geração auto-regressiva.

---

## Objetivos

1. Implementar a **Máscara Causal (Look-Ahead Mask)** para impedir que tokens vejam o futuro durante o treinamento
2. Implementar a **Cross-Attention** — a ponte que conecta o Encoder ao Decoder
3. Simular o **loop de inferência auto-regressivo** com geração token a token

---

## Estrutura do projeto

```
lab03/
├── src/
│   ├── config.py           # Hiperparâmetros (D_MODEL=64, N_LAYERS=6, ...)
│   ├── embedding.py        # Vocabulário e tabela de embeddings
│   ├── attention.py        # Scaled Dot-Product Attention + Softmax
│   ├── layers.py           # FeedForward, LayerNorm, EncoderLayer
│   ├── encoder.py          # TransformerEncoder 
│   ├── mask.py             # create_causal_mask 
│   ├── cross_attention.py  # CrossAttention 
│   └── decoder.py          # MaskedSelfAttention, DecoderLayer,
│                           # TransformerDecoder, generate_next_token 
├── main_decoder.py         
└── requirements.txt
```

---

## Como executar

```bash
pip install -r requirements.txt
python main_decoder.py
```

---

## Tarefas implementadas

### Máscara Causal

Função `create_causal_mask(seq_len)` em `src/mask.py`.

Retorna uma matriz `[seq_len × seq_len]` onde:
- Triângulo inferior + diagonal principal = **0**
- Triângulo superior = **-inf**

A máscara é somada aos scores `QK^T / sqrt(d_k)` antes do Softmax, tornando as probabilidades de tokens futuros exatamente **0.0**.

```
[[  0. -inf -inf -inf -inf]
 [  0.   0. -inf -inf -inf]
 [  0.   0.   0. -inf -inf]
 [  0.   0.   0.   0. -inf]
 [  0.   0.   0.   0.   0.]]
```

### Cross-Attention (Ponte Encoder-Decoder)

Função `cross_attention(encoder_out, decoder_state)` em `src/cross_attention.py`.

O `encoder_out` é o resultado **real** do Encoder do Lab 2 processando a frase `"o banco bloqueou o cartao de credito"` — shape `[1, 7, 64]`.

| Projeção | Origem         |
|----------|----------------|
| Q        | `decoder_state` |
| K        | `encoder_out`  |
| V        | `encoder_out`  |

Sem máscara causal: o decoder consulta livremente todos os tokens do encoder.

### Loop de Inferência Auto-Regressivo

Função `generate_next_token(current_sequence, encoder_out)` em `src/decoder.py`.

A cada passo:
1. A sequência atual passa pelo `TransformerDecoder`
2. O vetor do último token é projetado para o vocabulário (`V = 10.000`)
3. O Softmax emite uma distribuição de probabilidades
4. `argmax` seleciona o próximo token
5. O token é adicionado à sequência
6. O loop para ao gerar `<EOS>`

---

## Dependências

- `numpy`
- `pandas`

---
