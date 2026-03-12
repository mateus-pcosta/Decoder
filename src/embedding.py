import numpy as np
import pandas as pd


class Vocabulary:
    def __init__(self) -> None:
        word_list = [
            "o", "banco", "bloqueou", "cartao",
            "de", "credito", "cliente", "pagamento",
        ]
        self.word_to_id: dict[str, int] = {w: i for i, w in enumerate(word_list)}
        self.id_to_word: dict[int, str] = {i: w for w, i in self.word_to_id.items()}
        self.df = pd.DataFrame(
            list(self.word_to_id.items()), columns=["palavra", "id"]
        )

    @property
    def size(self) -> int:
        return len(self.word_to_id)

    def encode(self, sentence: str) -> list[int]:
        tokens = sentence.lower().split()
        # palavras fora do vocabulario sao ignoradas silenciosamente
        return [self.word_to_id[t] for t in tokens if t in self.word_to_id]


class EmbeddingTable:
    def __init__(self, vocab_size: int, d_model: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        # escala 1/sqrt(d_model) mantém a variancia dos embeddings em ~1
        self.table = rng.standard_normal((vocab_size, d_model)) * np.sqrt(1.0 / d_model)

    def lookup(self, token_ids: list[int]) -> np.ndarray:
        return self.table[token_ids]  # (seq_len, d_model)


def build_input_tensor(sentence: str, vocab: Vocabulary,
                       emb_table: EmbeddingTable) -> np.ndarray:
    token_ids = vocab.encode(sentence)
    embeddings = emb_table.lookup(token_ids)
    # adiciona dimensao de batch: (seq_len, d_model) -> (1, seq_len, d_model)
    return embeddings[np.newaxis, :, :]
