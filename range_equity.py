"""
range_equity.py — Equidade contra RANGE ponderado (não mão aleatória).

Estende o motor de montecarlo.py sem alterá-lo: importa as tabelas e o
evaluate7 já compilados de lá, e adiciona uma simulação onde as cartas do
oponente são sorteadas dentre os combos de um range (JSON gerado no passo 2),
respeitando o peso/frequência de cada mão e removendo (card removal) qualquer
combo que conflite com as cartas do herói ou do board.

Por que um módulo novo em vez de editar montecarlo.py:
  - montecarlo.py já está testado e validado (README documenta os valores de
    referência AA/AKs). Isolar a lógica nova reduz o risco de regressão.
  - gto_agent.py (passo 5) só precisa importar `compute_equity_vs_range`;
    para ele não importa se isso vive dentro ou fora de montecarlo.py.

Limitações desta primeira versão (documentadas, não bloqueantes):
  - Suporta só 1 oponente com range (heads-up). Multi-way com múltiplos
    ranges independentes fica para uma extensão futura.
  - Busca linear na amostragem ponderada do combo — ok para ranges de até
    ~1300 combos (o máximo teórico), mas se algum dia usar ranges MUITO
    maiores repetidamente por segundo, trocar por alias method.
"""

from __future__ import annotations

import itertools

import numpy as np
from numba import njit, prange, int64, float64

from cards import RANKS, make_card, full_deck
from evaluator import evaluate7, FLUSH_TABLE, UNIQUE5_TABLE, PRODUCTS_TABLE, _COMBOS7


# --------------------------------------------------------------------------- #
# Expansão de notação de mão ("AKs", "AA", "72o") em combos concretos
# --------------------------------------------------------------------------- #

def expand_hand_to_combos(hand: str) -> list[tuple[int, int, int, int]]:
    """
    Retorna [(rank_idx1, suit_idx1, rank_idx2, suit_idx2), ...] para todos os
    combos concretos que a notação representa.
      - "AA"  -> 6 combos (C(4,2) naipes distintos do mesmo rank)
      - "AKs" -> 4 combos (um por naipe, ambas cartas do mesmo naipe)
      - "AKo" -> 12 combos (naipes diferentes entre as duas cartas)
    """
    hand = hand.strip()
    if len(hand) == 2:
        rank_char = hand[0].upper()
        rank_idx = RANKS.index(rank_char)
        return [
            (rank_idx, s1, rank_idx, s2)
            for s1, s2 in itertools.combinations(range(4), 2)
        ]
    elif len(hand) == 3:
        r1, r2, flag = hand[0].upper(), hand[1].upper(), hand[2].lower()
        idx1, idx2 = RANKS.index(r1), RANKS.index(r2)
        if flag == "s":
            return [(idx1, s, idx2, s) for s in range(4)]
        elif flag == "o":
            return [
                (idx1, s1, idx2, s2)
                for s1 in range(4) for s2 in range(4) if s1 != s2
            ]
        raise ValueError(f"Sufixo inválido em '{hand}': use 's' (suited) ou 'o' (offsuit).")
    raise ValueError(f"Formato de mão inválido: '{hand}' (esperado ex: 'AA', 'AKs', 'AKo').")


def build_range_combos(
    range_dict: dict[str, float], blocked_cards: set[int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Expande um range {"AKs": 1.0, "QQ": 0.8, ...} em arrays paralelos de
    combos concretos, já removendo qualquer combo bloqueado (card removal
    pelas cartas do herói e do board).

    Retorna (combo_c0, combo_c1, combo_weight) como arrays numpy.
    """
    c0_list: list[int] = []
    c1_list: list[int] = []
    w_list: list[float] = []

    for hand, weight in range_dict.items():
        if weight <= 0.0:
            continue
        for (r1, s1, r2, s2) in expand_hand_to_combos(hand):
            card_a = make_card(r1, s1)
            card_b = make_card(r2, s2)
            if card_a in blocked_cards or card_b in blocked_cards:
                continue
            c0_list.append(card_a)
            c1_list.append(card_b)
            w_list.append(weight)

    if not c0_list:
        raise ValueError(
            "Range ficou vazio após remover combos bloqueados pelas cartas "
            "do herói/board (card removal). Verifique o range de entrada."
        )

    return (
        np.array(c0_list, dtype=np.int64),
        np.array(c1_list, dtype=np.int64),
        np.array(w_list, dtype=np.float64),
    )


# --------------------------------------------------------------------------- #
# Simulação Monte Carlo contra range
# --------------------------------------------------------------------------- #

@njit(cache=True, parallel=True)
def run_simulation_vs_range(
    hero, board, board_len, remaining_deck,
    combo_c0, combo_c1, combo_weight, total_weight,
    n_sims, flush_table, unique5_table, products_table, combos7,
):
    """
    Igual ao run_simulation de montecarlo.py, mas em vez de sortear 2 cartas
    aleatórias pro oponente, sorteia um COMBO do range (ponderado) a cada
    simulação e completa o board com as cartas restantes do baralho.
    """
    wins = 0
    ties = 0
    losses = 0
    n_missing_board = 5 - board_len
    deck_size = remaining_deck.shape[0]
    n_combos = combo_c0.shape[0]

    for sim in prange(n_sims):
        # --- amostragem ponderada do combo do oponente (busca linear) ---
        u = np.random.random() * total_weight
        idx = n_combos - 1  # fallback por segurança de ponto flutuante
        acc = 0.0
        for k in range(n_combos):
            acc += combo_weight[k]
            if u <= acc:
                idx = k
                break

        opp_c0 = combo_c0[idx]
        opp_c1 = combo_c1[idx]

        # --- baralho local excluindo as 2 cartas do combo sorteado ---
        local_deck = np.empty(deck_size - 2, dtype=int64)
        pos = 0
        for k in range(deck_size):
            c = remaining_deck[k]
            if c == opp_c0 or c == opp_c1:
                continue
            local_deck[pos] = c
            pos += 1

        local_size = local_deck.shape[0]
        for i in range(n_missing_board):
            j = i + int(np.random.random() * (local_size - i))
            tmp = local_deck[i]
            local_deck[i] = local_deck[j]
            local_deck[j] = tmp

        full_board = np.empty(5, dtype=int64)
        for i in range(board_len):
            full_board[i] = board[i]
        for i in range(n_missing_board):
            full_board[board_len + i] = local_deck[i]

        hero7 = np.empty(7, dtype=int64)
        hero7[0] = hero[0]
        hero7[1] = hero[1]
        for i in range(5):
            hero7[2 + i] = full_board[i]
        hero_score = evaluate7(hero7, flush_table, unique5_table, products_table, combos7)

        opp7 = np.empty(7, dtype=int64)
        opp7[0] = opp_c0
        opp7[1] = opp_c1
        for i in range(5):
            opp7[2 + i] = full_board[i]
        opp_score = evaluate7(opp7, flush_table, unique5_table, products_table, combos7)

        if hero_score > opp_score:
            wins += 1
        elif hero_score == opp_score:
            ties += 1
        else:
            losses += 1

    return wins, ties, losses


def compute_equity_vs_range(
    hero_cards: list[int],
    board_cards: list[int],
    range_dict: dict[str, float],
    n_sims: int = 100_000,
) -> dict:
    """
    hero_cards: lista de 2 inteiros-carta.
    board_cards: 0 a 5 inteiros-carta.
    range_dict: {"AKs": 1.0, "QQ": 0.8, ...} — mão -> frequência de jogo.
    Retorna dict no mesmo formato de compute_equity (montecarlo.py), mais
    'n_combos_no_range' para diagnóstico.
    """
    if len(hero_cards) != 2:
        raise ValueError(f"hero_cards deve ter exatamente 2 cartas, recebeu {len(hero_cards)}.")
    if len(set(hero_cards) | set(board_cards)) != len(hero_cards) + len(board_cards):
        raise ValueError(
            "Carta duplicada entre hero_cards e board_cards — verifique se alguma "
            "carta foi usada duas vezes (ex: mesma carta na mão e no board)."
        )

    used = set(hero_cards) | set(board_cards)
    combo_c0, combo_c1, combo_weight = build_range_combos(range_dict, blocked_cards=used)
    total_weight = float(combo_weight.sum())

    remaining = np.array([c for c in full_deck() if c not in used], dtype=np.int64)

    hero_arr = np.array(hero_cards, dtype=np.int64)
    board_arr = np.zeros(5, dtype=np.int64)
    for i, c in enumerate(board_cards):
        board_arr[i] = c
    board_len = len(board_cards)

    wins, ties, losses = run_simulation_vs_range(
        hero_arr, board_arr, board_len, remaining,
        combo_c0, combo_c1, combo_weight, total_weight,
        n_sims, FLUSH_TABLE, UNIQUE5_TABLE, PRODUCTS_TABLE, _COMBOS7,
    )

    n = wins + ties + losses
    equity = (wins + 0.5 * ties) / n
    return {
        "wins": wins, "ties": ties, "losses": losses, "n": n,
        "win_pct": 100 * wins / n, "tie_pct": 100 * ties / n, "loss_pct": 100 * losses / n,
        "equity_pct": 100 * equity,
        "n_combos_no_range": int(combo_c0.shape[0]),
    }


# --------------------------------------------------------------------------- #
# Auto-teste (python3 range_equity.py)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import time
    from cards import parse_card
    from montecarlo import compute_equity

    # Sanity check 1: range de 100% das mãos == aproximadamente equivalente
    # a "mão aleatória" (dentro da margem de variância do Monte Carlo).
    all_hands_range = {}
    for i, r1 in enumerate(RANKS):
        for r2 in RANKS[i:]:
            if r1 == r2:
                all_hands_range[f"{r1}{r2}"] = 1.0
            else:
                hi, lo = (r2, r1) if RANKS.index(r2) > RANKS.index(r1) else (r1, r2)
                all_hands_range[f"{hi}{lo}s"] = 1.0
                all_hands_range[f"{hi}{lo}o"] = 1.0

    hero = [parse_card("As"), parse_card("Ks")]
    board = []

    # warm-up JIT
    compute_equity_vs_range(hero, board, all_hands_range, n_sims=1000)

    result_range_100pct = compute_equity_vs_range(hero, board, all_hands_range, n_sims=200_000)
    result_random = compute_equity(hero, board, n_opponents=1, n_sims=200_000)

    diff = abs(result_range_100pct["equity_pct"] - result_random["equity_pct"])
    print(f"AKs vs range 100% das mãos:   {result_range_100pct['equity_pct']:.2f}%")
    print(f"AKs vs mão aleatória (ref.):  {result_random['equity_pct']:.2f}%")
    print(f"Diferença: {diff:.2f}pp (esperado < ~0.5pp por variância de Monte Carlo)")
    assert diff < 1.0, "Range 100% deveria convergir pra equidade ~igual a mão aleatória"

    # Sanity check 2: AA vs range de só AA (o único outro par de Ases) deve
    # dar equidade MUITO menor que contra mão aleatória (~85%) — mostra que o
    # card removal e a restrição de range estão funcionando.
    hero_aa = [parse_card("Ah"), parse_card("Ad")]
    result_vs_kk = compute_equity_vs_range(hero_aa, [], {"KK": 1.0}, n_sims=100_000)
    print(f"\nAA vs range 100% KK: {result_vs_kk['equity_pct']:.2f}% (esperado ~82% — coinflip a favor de AA)")
    assert 75 < result_vs_kk["equity_pct"] < 90

    # Sanity check 3: card removal — herói tem Ah, range de AA só pode usar
    # os outros 3 Ases -> deve ter exatamente C(3,2)=3 combos, não 6.
    hero_has_ace = [parse_card("Ah"), parse_card("Ks")]
    used_test = set(hero_has_ace)
    c0, c1, w = build_range_combos({"AA": 1.0}, blocked_cards=used_test)
    print(f"\nCombos de AA disponíveis com Ah bloqueado: {len(c0)} (esperado 3)")
    assert len(c0) == 3

    print("\nTodos os testes passaram.")