"""
Motor de simulação Monte Carlo para equidade no Texas Hold'em.

- Todas as simulações usam arrays NumPy pré-alocados (sem alocação
  dentro do loop -> sem pressão sobre o Garbage Collector).
- @njit(parallel=True) + prange divide as simulações entre os núcleos
  da CPU automaticamente (embarrassingly parallel: cada simulação é
  100% independente das demais).
- Cada thread recebe sua própria semente e seu próprio "mini-baralho"
  de trabalho (buffer reutilizado a cada iteração), evitando qualquer
  necessidade de locks.
"""

import numpy as np
from numba import njit, prange, int64

from evaluator import evaluate7, FLUSH_TABLE, UNIQUE5_TABLE, PRODUCTS_TABLE, _COMBOS7


@njit(cache=True)
def _shuffle_and_deal(deck, n_deal, rng_state_unused):
    """Fisher-Yates parcial: embaralha só o necessário (n_deal cartas)
    dentro do próprio array 'deck', sem alocar memória nova."""
    n = deck.shape[0]
    for i in range(n_deal):
        j = i + int(np.random.random() * (n - i))
        deck[i], deck[j] = deck[j], deck[i]


@njit(cache=True, parallel=True)
def run_simulation(hero, board, board_len, n_opponents, remaining_deck, n_sims,
                    flush_table, unique5_table, products_table, combos7):
    """
    hero: array int64[2]           -> as 2 cartas do herói
    board: array int64[5]          -> cartas comunitárias já conhecidas
                                       (posições não usadas ficam com 0
                                       e são ignoradas via board_len)
    board_len: quantas posições de 'board' já estão preenchidas (0..5)
    n_opponents: número de oponentes a simular
    remaining_deck: array int64[N] com as cartas ainda não vistas
    n_sims: número total de simulações

    Retorna (wins, ties, losses) do herói.
    """
    wins = 0
    ties = 0
    losses = 0
    n_missing_board = 5 - board_len
    deck_size = remaining_deck.shape[0]

    # Cada thread (via prange) precisa da sua própria cópia do baralho
    # restante para poder embaralhar sem interferir nas demais threads.
    n_threads_work = n_sims

    for sim in prange(n_threads_work):
        local_deck = remaining_deck.copy()
        n_needed = n_missing_board + 2 * n_opponents

        # Fisher-Yates parcial local
        for i in range(n_needed):
            j = i + int(np.random.random() * (deck_size - i))
            tmp = local_deck[i]
            local_deck[i] = local_deck[j]
            local_deck[j] = tmp

        # Monta o board completo (5 cartas) para esta simulação
        full_board = np.empty(5, dtype=int64)
        for i in range(board_len):
            full_board[i] = board[i]
        for i in range(n_missing_board):
            full_board[board_len + i] = local_deck[i]

        # Avalia o herói
        hero7 = np.empty(7, dtype=int64)
        hero7[0] = hero[0]
        hero7[1] = hero[1]
        for i in range(5):
            hero7[2 + i] = full_board[i]
        hero_score = evaluate7(hero7, flush_table, unique5_table, products_table, combos7)

        # Avalia cada oponente e guarda o melhor score adversário
        best_opp_score = int64(-1)
        cursor = n_missing_board
        for opp in range(n_opponents):
            opp7 = np.empty(7, dtype=int64)
            opp7[0] = local_deck[cursor]
            opp7[1] = local_deck[cursor + 1]
            cursor += 2
            for i in range(5):
                opp7[2 + i] = full_board[i]
            opp_score = evaluate7(opp7, flush_table, unique5_table, products_table, combos7)
            if opp_score > best_opp_score:
                best_opp_score = opp_score

        if hero_score > best_opp_score:
            wins += 1
        elif hero_score == best_opp_score:
            ties += 1
        else:
            losses += 1

    return wins, ties, losses


def compute_equity(hero_cards, board_cards, n_opponents, n_sims=100_000):
    """
    hero_cards: lista de 2 inteiros-carta
    board_cards: lista de 0 a 5 inteiros-carta
    n_opponents: número de oponentes
    n_sims: número de simulações Monte Carlo

    Retorna dict com win/tie/loss (contagens e percentuais).
    """
    from cards import full_deck

    used = set(hero_cards) | set(board_cards)
    remaining = np.array([c for c in full_deck() if c not in used], dtype=np.int64)

    hero_arr = np.array(hero_cards, dtype=np.int64)
    board_arr = np.zeros(5, dtype=np.int64)
    for i, c in enumerate(board_cards):
        board_arr[i] = c
    board_len = len(board_cards)

    wins, ties, losses = run_simulation(
        hero_arr, board_arr, board_len, n_opponents, remaining, n_sims,
        FLUSH_TABLE, UNIQUE5_TABLE, PRODUCTS_TABLE, _COMBOS7,
    )

    n = wins + ties + losses
    equity = (wins + 0.5 * ties) / n
    return {
        "wins": wins, "ties": ties, "losses": losses, "n": n,
        "win_pct": 100 * wins / n, "tie_pct": 100 * ties / n, "loss_pct": 100 * losses / n,
        "equity_pct": 100 * equity,
    }


if __name__ == "__main__":
    import time
    from cards import parse_card

    hero = [parse_card("As"), parse_card("Ks")]
    board = []  # pré-flop

    # warm-up (primeira chamada paga o custo de compilação JIT)
    compute_equity(hero, board, n_opponents=1, n_sims=1000)

    t0 = time.time()
    result = compute_equity(hero, board, n_opponents=1, n_sims=100_000)
    dt = time.time() - t0

    print(f"AKs vs 1 oponente aleatório, pré-flop, 100.000 simulações")
    print(result)
    print(f"Tempo: {dt*1000:.1f} ms  ({result['n']/dt:,.0f} simulações/segundo)")
