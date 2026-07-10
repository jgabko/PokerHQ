"""
Representação de cartas e geração das lookup tables de avaliação de mãos.

Cada carta é um único inteiro de 32 bits (esquema inspirado em Cactus Kev):

    xxxbbbbb bbbbbbbb cdhsrrrr xxpppppp

    p (bits 0-7)   -> número primo do rank (permite avaliar via produto)
    r (bits 8-11)  -> índice do rank (0=2 ... 12=Ás)
    cdhs (12-15)   -> um bit ligado indicando o naipe
    b (16-28)      -> um bit ligado na posição do rank (para detectar
                       straights e flushes via OR bit a bit)

Nenhuma classe é instanciada por carta: tudo vira inteiro simples,
o que evita alocação de objetos dentro do loop de simulação.
"""

import itertools
import numpy as np
from numba import njit
from numba.core import types
from numba.typed import Dict as NumbaDict

RANKS = "23456789TJQKA"
SUITS = "shdc"  # spades, hearts, diamonds, clubs
PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41]

RANK_BITS_SIZE = 1 << 13  # 8192, usado como índice denso para as tabelas de rank


def make_card(rank_idx: int, suit_idx: int) -> int:
    prime = PRIMES[rank_idx]
    return prime | (rank_idx << 8) | ((1 << suit_idx) << 12) | ((1 << rank_idx) << 16)


def card_str(card: int) -> str:
    rank_idx = (card >> 8) & 0xF
    suit_idx = ((card >> 12) & 0xF).bit_length() - 1
    return RANKS[rank_idx] + SUITS[suit_idx]


def parse_card(s: str) -> int:
    """'As' -> inteiro carta. Aceita rank em maiúscula/minúscula e naipe s/h/d/c."""
    s = s.strip()
    rank_char, suit_char = s[0].upper(), s[1].lower()
    rank_idx = RANKS.index(rank_char)
    suit_idx = SUITS.index(suit_char)
    return make_card(rank_idx, suit_idx)


def full_deck():
    return [make_card(r, s) for r in range(13) for s in range(4)]


# ----------------------------------------------------------------------
# Geração das lookup tables
#
# Em vez de força bruta sobre as 2.598.960 combinações de 5 cartas,
# enumeramos diretamente os PADRÕES de rank possíveis para cada categoria
# de mão (straight/flush, trinca, dois pares, etc). São poucos milhares
# de combinações, e o resultado é idêntico ao obtido por força bruta.
#
# Score = (categoria << 20) | tiebreak, onde categoria maior = mão melhor.
# Categorias: 9 straight flush, 8 quadra, 7 full house, 6 flush,
#             5 straight, 4 trinca, 3 dois pares, 2 par, 1 carta alta.
# ----------------------------------------------------------------------

STRAIGHT_FLUSH, QUADS, FULL_HOUSE, FLUSH, STRAIGHT, TRIPS, TWO_PAIR, PAIR, HIGH_CARD = (
    9, 8, 7, 6, 5, 4, 3, 2, 1
)

CATEGORY_NAMES = {
    9: "Straight Flush", 8: "Quadra", 7: "Full House", 6: "Flush",
    5: "Sequência", 4: "Trinca", 3: "Dois Pares", 2: "Par", 1: "Carta Alta",
}


def _straight_high(ranks_sorted_desc):
    """ranks_sorted_desc: lista de 5 índices de rank em ordem decrescente.
    Retorna o índice do rank mais alto do straight, ajustado para o caso
    'wheel' (A-2-3-4-5), ou None se não for straight."""
    r = ranks_sorted_desc
    if r[0] - r[4] == 4 and len(set(r)) == 5:
        return r[0]
    # wheel: A,5,4,3,2  -> ranks_desc = [12,3,2,1,0]
    if r == [12, 3, 2, 1, 0]:
        return 3  # high card efetivo é o 5 (índice 3)
    return None


def _pack_tiebreak(*nibbles):
    val = 0
    for n in nibbles:
        val = (val << 4) | n
    return val


def build_tables():
    flush_table = np.zeros(RANK_BITS_SIZE, dtype=np.int64)
    unique5_table = np.zeros(RANK_BITS_SIZE, dtype=np.int64)
    products = {}

    # --- 5 ranks distintos: cobre straight/flush/straight-flush/high-card ---
    for combo in itertools.combinations(range(13), 5):
        ranks_desc = sorted(combo, reverse=True)
        rank_bits = 0
        for rnk in combo:
            rank_bits |= (1 << rnk)

        s_high = _straight_high(ranks_desc)
        if s_high is not None:
            tie = _pack_tiebreak(s_high, 0, 0, 0, 0)
            flush_table[rank_bits] = (STRAIGHT_FLUSH << 20) | tie
            unique5_table[rank_bits] = (STRAIGHT << 20) | tie
        else:
            tie = _pack_tiebreak(*ranks_desc)
            flush_table[rank_bits] = (FLUSH << 20) | tie
            unique5_table[rank_bits] = (HIGH_CARD << 20) | tie

    # --- Quadra: rank da quadra + kicker ---
    for quad_rank in range(13):
        for kicker in range(13):
            if kicker == quad_rank:
                continue
            product = PRIMES[quad_rank] ** 4 * PRIMES[kicker]
            score = (QUADS << 20) | _pack_tiebreak(quad_rank, kicker, 0, 0, 0)
            products[product] = score

    # --- Full house: trinca + par ---
    for trip_rank in range(13):
        for pair_rank in range(13):
            if pair_rank == trip_rank:
                continue
            product = PRIMES[trip_rank] ** 3 * PRIMES[pair_rank] ** 2
            score = (FULL_HOUSE << 20) | _pack_tiebreak(trip_rank, pair_rank, 0, 0, 0)
            products[product] = score

    # --- Trinca + 2 kickers ---
    for trip_rank in range(13):
        remaining = [r for r in range(13) if r != trip_rank]
        for k1, k2 in itertools.combinations(remaining, 2):
            ks = sorted([k1, k2], reverse=True)
            product = PRIMES[trip_rank] ** 3 * PRIMES[k1] * PRIMES[k2]
            score = (TRIPS << 20) | _pack_tiebreak(trip_rank, ks[0], ks[1], 0, 0)
            products[product] = score

    # --- Dois pares + kicker ---
    for p1, p2 in itertools.combinations(range(13), 2):
        hi, lo = max(p1, p2), min(p1, p2)
        remaining = [r for r in range(13) if r != hi and r != lo]
        for kicker in remaining:
            product = PRIMES[hi] ** 2 * PRIMES[lo] ** 2 * PRIMES[kicker]
            score = (TWO_PAIR << 20) | _pack_tiebreak(hi, lo, kicker, 0, 0)
            products[product] = score

    # --- Par + 3 kickers ---
    for pair_rank in range(13):
        remaining = [r for r in range(13) if r != pair_rank]
        for k1, k2, k3 in itertools.combinations(remaining, 3):
            ks = sorted([k1, k2, k3], reverse=True)
            product = PRIMES[pair_rank] ** 2 * PRIMES[k1] * PRIMES[k2] * PRIMES[k3]
            score = (PAIR << 20) | _pack_tiebreak(pair_rank, ks[0], ks[1], ks[2], 0)
            products[product] = score

    # Converte o dict de produtos para um numba.typed.Dict (int64 -> int64)
    # para poder ser usado dentro de funções @njit sem overhead do GIL.
    products_nb = NumbaDict.empty(key_type=types.int64, value_type=types.int64)
    for k, v in products.items():
        products_nb[np.int64(k)] = np.int64(v)

    return flush_table, unique5_table, products_nb


if __name__ == "__main__":
    ft, ut, pt = build_tables()
    print("flush entries:", np.count_nonzero(ft))
    print("unique5 entries:", np.count_nonzero(ut))
    print("products entries:", len(pt))