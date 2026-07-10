"""
Avaliador de mãos ultrarrápido.

evaluate5: recebe 5 inteiros-carta, devolve um score onde MAIOR = melhor.
evaluate7: testa as C(7,5)=21 combinações e devolve o melhor score
           (usado no Hold'em: 2 cartas na mão + 5 na mesa).

Tudo compilado com @njit (sem GIL, sem alocação dinâmica) para poder
ser chamado dezenas de milhares de vezes por segundo dentro do loop
de Monte Carlo.
"""

import numpy as np
from numba import njit, int64

from cards import build_tables, full_deck, card_str, RANKS

FLUSH_TABLE, UNIQUE5_TABLE, PRODUCTS_TABLE = build_tables()

# As 21 combinações de índices (i0..i4) dentre 7 posições, pré-computadas
# em tempo de import para não gerar combinações dentro do loop quente.
import itertools
_COMBOS7 = np.array(list(itertools.combinations(range(7), 5)), dtype=np.int64)


@njit(cache=True, inline="always")
def evaluate5(c0, c1, c2, c3, c4, flush_table, unique5_table, products_table):
    suit_and = c0 & c1 & c2 & c3 & c4 & 0xF000
    rank_bits = (c0 | c1 | c2 | c3 | c4) >> 16

    if suit_and != 0:
        return flush_table[rank_bits]

    # popcount manual dos 13 bits de rank_bits (evitar dependências extras)
    n = rank_bits
    count = 0
    while n:
        n &= n - 1
        count += 1

    if count == 5:
        return unique5_table[rank_bits]

    product = (c0 & 0xFF) * (c1 & 0xFF) * (c2 & 0xFF) * (c3 & 0xFF) * (c4 & 0xFF)
    return products_table[product]


@njit(cache=True, inline="always")
def evaluate7(cards7, flush_table, unique5_table, products_table, combos7):
    best = int64(-1)
    for k in range(combos7.shape[0]):
        i0, i1, i2, i3, i4 = combos7[k]
        s = evaluate5(
            cards7[i0], cards7[i1], cards7[i2], cards7[i3], cards7[i4],
            flush_table, unique5_table, products_table,
        )
        if s > best:
            best = s
    return best


def evaluate7_py(cards7):
    """Wrapper Python conveniente (usa as tabelas globais)."""
    arr = np.array(cards7, dtype=np.int64)
    return evaluate7(arr, FLUSH_TABLE, UNIQUE5_TABLE, PRODUCTS_TABLE, _COMBOS7)


CATEGORY_NAMES = {
    9: "Straight Flush", 8: "Quadra", 7: "Full House", 6: "Flush",
    5: "Sequência", 4: "Trinca", 3: "Dois Pares", 2: "Par", 1: "Carta Alta",
}


def describe(score: int) -> str:
    return CATEGORY_NAMES[score >> 20]


if __name__ == "__main__":
    from cards import parse_card

    def h(s):
        return [parse_card(c) for c in s.split()]

    tests = [
        ("Royal Flush", h("As Ks Qs Js Ts 2h 3d")),
        ("Quadra", h("Ah Ad As Ac 2h 3d 4c")),
        ("Full House", h("Ah Ad As 2h 2d 3c 4c")),
        ("Flush", h("Ah 3h 5h 7h 9h 2d 4c")),
        ("Straight (wheel)", h("Ah 2d 3c 4h 5s 9c 9d")),
        ("Trinca", h("Ah Ad As 5h 7d 2c 4c")),
        ("Dois Pares", h("Ah Ad 5h 5d 7c 2c 4c")),
        ("Par", h("Ah Ad 5h 7d 9c 2c 4c")),
        ("Carta Alta", h("Ah Kd 5h 7d 9c 2c 4c")),
    ]

    results = []
    for name, cards in tests:
        score = evaluate7_py(cards)
        results.append((name, score, describe(score)))
        print(f"{name:20s} -> score={score:>10d}  categoria detectada={describe(score)}")

    # Verifica ordenação esperada (categorias em ordem decrescente de força)
    order = [r[1] for r in results]
    assert order == sorted(order, reverse=True), "ORDENAÇÃO INCORRETA!"
    print("\nOrdenação de força das mãos: OK")
