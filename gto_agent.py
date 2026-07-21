"""
gto_agent.py — O Treinador / Oponente

Preflop: consulta direta às tabelas de range em data/ranges/*.json (passo 2).
Postflop: não roda CFR (inviável em tempo real no Streamlit) — usa heurística
baseada em equidade own-hand vs. range assumido do adversário (via
range_equity.py, passo 4) combinada com fold equity e SPR (math_engine.py,
passo 3).

IMPORTANTE — limitação central desta v1, documentada de propósito:
O "range assumido do adversário" ainda não vem de um rastreador de ações
real (isso pediria um módulo de range-tracking dedicado, atualizando o range
a cada ação do humano — não construído ainda). Por enquanto, o agente assume:
  - Se o adversário foi o agressor preflop: usa o range de RFI da posição dele.
  - Caso contrário: um range wide-padrão (top 50% das mãos) como aproximação.
Isso é suficiente pra ter o pipeline decisão->EV->feedback funcionando; trocar
por um range-tracker de verdade é a evolução natural deste módulo.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from typing import Optional

from cards import RANKS
from game_state import ActionType, Position
from math_engine import ev_bet_with_fold_equity, ev_call, mdf, required_equity_to_call
from range_equity import compute_equity_vs_range

RANGES_DIR = os.path.join(os.path.dirname(__file__), "data", "ranges")

# Sizing padrão de abertura por posição, em múltiplos de big blind.
# SB abre mais largo em tamanho pois só tem o BB pra agir depois (isolamento).
OPEN_SIZING_BB = {
    Position.UTG: 2.5,
    Position.MP: 2.5,
    Position.CO: 2.3,
    Position.BTN: 2.3,
    Position.SB: 3.0,
}

_POSITION_TO_FILE = {
    Position.UTG: "rfi_utg.json",
    Position.MP: "rfi_mp.json",
    Position.CO: "rfi_co.json",
    Position.BTN: "rfi_btn.json",
    Position.SB: "rfi_sb.json",
}

# Range wide-padrão usado como fallback quando o adversário NÃO foi o agressor
# preflop (aproximação grosseira de "top 50% das mãos" — ver limitação no
# topo do arquivo). Reaproveita a mesma ideia de threshold do generate_ranges.py,
# mas fixo aqui como constante simples pra não acoplar os dois módulos.
_DEFAULT_WIDE_RANGE_HANDS = [
    "22", "33", "44", "55", "66", "77", "88", "99", "TT", "JJ", "QQ", "KK", "AA",
    "A2s", "A3s", "A4s", "A5s", "A6s", "A7s", "A8s", "A9s", "ATs", "AJs", "AQs", "AKs",
    "K5s", "K6s", "K7s", "K8s", "K9s", "KTs", "KJs", "KQs",
    "Q8s", "Q9s", "QTs", "QJs", "J9s", "JTs", "T9s", "98s", "87s", "76s", "65s",
    "A2o", "A5o", "A7o", "A8o", "A9o", "ATo", "AJo", "AQo", "AKo",
    "K9o", "KTo", "KJo", "KQo", "QTo", "QJo", "JTo",
]
DEFAULT_WIDE_RANGE = {h: 1.0 for h in _DEFAULT_WIDE_RANGE_HANDS}


# --------------------------------------------------------------------------- #
# Carregamento de ranges (com cache simples em memória)
# --------------------------------------------------------------------------- #

_range_cache: dict[str, dict[str, float]] = {}


def load_rfi_range(position: Position) -> dict[str, float]:
    if position not in _POSITION_TO_FILE:
        raise ValueError(f"{position} não possui range de RFI (ex: BB nunca abre primeiro).")
    filename = _POSITION_TO_FILE[position]
    if filename not in _range_cache:
        path = os.path.join(RANGES_DIR, filename)
        with open(path, "r", encoding="utf-8") as f:
            _range_cache[filename] = json.load(f)
    return _range_cache[filename]


def hand_notation(rank1_idx: int, rank2_idx: int, suited: bool) -> str:
    """Constrói a notação padrão ('AKs', 'QQ', '72o') a partir de índices de rank."""
    if rank1_idx == rank2_idx:
        return f"{RANKS[rank1_idx]}{RANKS[rank1_idx]}"
    hi, lo = max(rank1_idx, rank2_idx), min(rank1_idx, rank2_idx)
    suffix = "s" if suited else "o"
    return f"{RANKS[hi]}{RANKS[lo]}{suffix}"


# --------------------------------------------------------------------------- #
# Decisão preflop
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PreflopDecision:
    action: ActionType
    sizing_bb: float           # 0.0 se action == FOLD
    hand: str                  # notação da mão, ex "AKs"
    range_weight: float        # frequência da mão no range consultado (0.0-1.0)


def decide_preflop(
    position: Position,
    hand: str,
    rng: Optional[random.Random] = None,
) -> PreflopDecision:
    """
    Decide RFI (Raise First In) consultando o range da posição.

    A decisão é amostrada estocasticamente pelo peso da mão no range —
    uma mão com weight=0.4 abre 40% das vezes (estratégia mista realista),
    não é um "se/então" determinístico.
    """
    rng = rng or random.Random()
    range_table = load_rfi_range(position)
    weight = range_table.get(hand, 0.0)

    if rng.random() < weight:
        return PreflopDecision(
            action=ActionType.RAISE,
            sizing_bb=OPEN_SIZING_BB[position],
            hand=hand,
            range_weight=weight,
        )
    return PreflopDecision(action=ActionType.FOLD, sizing_bb=0.0, hand=hand, range_weight=weight)


# --------------------------------------------------------------------------- #
# Decisão postflop
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class PostflopDecision:
    action: ActionType
    amount: float               # 0.0 se CHECK/FOLD
    equity: float                # equidade do agente vs. range assumido (0.0-1.0)
    ev: float                    # EV da ação escolhida, nas mesmas unidades do pote
    assumed_opponent_range_size: int  # nº de combos considerados, p/ diagnóstico
    rationale: str                # explicação em texto, útil pra UI do treinador


DEFAULT_BET_SIZE_POT_FRACTION = 0.66  # sizing padrão: 2/3 do pote
VALUE_RAISE_EQUITY_THRESHOLD = 0.72
MIN_EV_EDGE_TO_BET = 0.01 * 1  # margem mínima de EV (em unidades do pote) pra preferir apostar a checar


def assumed_range_for_player(is_preflop_aggressor: bool, position: Optional[Position]) -> dict[str, float]:
    """
    Range assumido de um jogador nesta mão (usado tanto pelo gto_agent para
    decidir sua própria ação quanto pelo blunder_detector.py para avaliar o
    usuário) — ver limitação documentada no topo do arquivo.
    """
    if is_preflop_aggressor and position is not None and position in _POSITION_TO_FILE:
        return load_rfi_range(position)
    return DEFAULT_WIDE_RANGE


# Alias mantido por compatibilidade interna (uso dentro deste módulo).
_assumed_opponent_range = assumed_range_for_player


def decide_postflop(
    agent_hole_cards: list[int],
    board_cards: list[int],
    pot: float,
    is_facing_bet: bool,
    bet_faced: float,
    is_opponent_preflop_aggressor: bool,
    opponent_position: Optional[Position] = None,
    n_sims: int = 30_000,
) -> PostflopDecision:
    """
    Decide a ação postflop do agente.

    Fluxo:
      1. Monta o range assumido do adversário (heurística documentada no
         topo do arquivo).
      2. Calcula a equidade do agente contra esse range (Monte Carlo).
      3. Se está pagando uma aposta: compara equidade com pot odds (EV do
         call). Chama, foldga ou eleva conforme o EV e o quão acima do
         necessário a equidade está.
      4. Se a ação está livre (check/bet): avalia EV de apostar (com fold
         equity) contra EV de checar (aproximado como 0 nesta v1— não
         modela valor de streets futuras, ver limitação no topo do arquivo).
    """
    opponent_range = _assumed_opponent_range(is_opponent_preflop_aggressor, opponent_position)

    equity_result = compute_equity_vs_range(
        agent_hole_cards, board_cards, opponent_range, n_sims=n_sims
    )
    equity = equity_result["equity_pct"] / 100.0
    n_combos = equity_result["n_combos_no_range"]

    if is_facing_bet:
        required_equity = required_equity_to_call(pot_before_call=pot, call_amount=bet_faced)
        ev_result = ev_call(win_probability=equity, pot_before_call=pot, call_amount=bet_faced)

        if equity >= VALUE_RAISE_EQUITY_THRESHOLD:
            raise_amount = bet_faced + DEFAULT_BET_SIZE_POT_FRACTION * (pot + bet_faced)
            return PostflopDecision(
                action=ActionType.RAISE,
                amount=raise_amount,
                equity=equity,
                ev=ev_result.ev,
                assumed_opponent_range_size=n_combos,
                rationale=(
                    f"Equidade de {equity:.1%} muito acima do necessário para call "
                    f"({required_equity:.1%}) — value raise."
                ),
            )
        if ev_result.ev > 0:
            return PostflopDecision(
                action=ActionType.CALL,
                amount=bet_faced,
                equity=equity,
                ev=ev_result.ev,
                assumed_opponent_range_size=n_combos,
                rationale=(
                    f"Equidade de {equity:.1%} > pot odds necessário de "
                    f"{required_equity:.1%} (EV do call: {ev_result.ev:+.2f})."
                ),
            )
        return PostflopDecision(
            action=ActionType.FOLD,
            amount=0.0,
            equity=equity,
            ev=0.0,
            assumed_opponent_range_size=n_combos,
            rationale=(
                f"Equidade de {equity:.1%} abaixo do pot odds necessário de "
                f"{required_equity:.1%} (EV do call: {ev_result.ev:+.2f})."
            ),
        )

    # Ação livre: decidir entre apostar (com fold equity) ou checar.
    bet_size = DEFAULT_BET_SIZE_POT_FRACTION * pot
    assumed_mdf = mdf(pot_before_bet=pot, bet_size=bet_size)
    assumed_fold_probability = 1.0 - assumed_mdf

    ev_bet = ev_bet_with_fold_equity(
        fold_probability=assumed_fold_probability,
        equity_if_called=equity,
        pot_before_bet=pot,
        bet_size=bet_size,
    )
    ev_check = 0.0  # simplificação v1: não projeta valor de streets futuras

    if ev_bet > ev_check + MIN_EV_EDGE_TO_BET:
        return PostflopDecision(
            action=ActionType.BET,
            amount=bet_size,
            equity=equity,
            ev=ev_bet,
            assumed_opponent_range_size=n_combos,
            rationale=(
                f"EV de apostar {bet_size:.2f} ({ev_bet:+.2f}, assumindo adversário "
                f"foldar {assumed_fold_probability:.1%} das vezes) supera checar."
            ),
        )
    return PostflopDecision(
        action=ActionType.CHECK,
        amount=0.0,
        equity=equity,
        ev=ev_check,
        assumed_opponent_range_size=n_combos,
        rationale=(
            f"EV de apostar ({ev_bet:+.2f}) não supera checar com equidade de {equity:.1%}."
        ),
    )


# --------------------------------------------------------------------------- #
# Auto-teste (python3 gto_agent.py)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    from cards import parse_card

    # --- Teste preflop: mão premium sempre abre ---
    rng = random.Random(42)
    decision_aa = decide_preflop(Position.UTG, "AA", rng=rng)
    assert decision_aa.action == ActionType.RAISE
    assert decision_aa.range_weight == 1.0
    print(f"UTG com AA -> {decision_aa.action.name} ({decision_aa.sizing_bb}bb), peso={decision_aa.range_weight}")

    # --- Teste preflop: mão claramente fora do range de UTG sempre folda ---
    decision_72o = decide_preflop(Position.UTG, "72o", rng=rng)
    assert decision_72o.action == ActionType.FOLD
    assert decision_72o.range_weight == 0.0
    print(f"UTG com 72o -> {decision_72o.action.name}, peso={decision_72o.range_weight}")

    # --- Teste preflop: mão de borda respeita a frequência (teste estatístico) ---
    utg_range = load_rfi_range(Position.UTG)
    borderline_hands = [(h, w) for h, w in utg_range.items() if 0.0 < w < 1.0]
    assert borderline_hands, "Esperava ao menos uma mão de borda no range de UTG"
    test_hand, test_weight = borderline_hands[0]
    rng2 = random.Random(123)
    n_trials = 2000
    n_raises = sum(
        1 for _ in range(n_trials)
        if decide_preflop(Position.UTG, test_hand, rng=rng2).action == ActionType.RAISE
    )
    observed_freq = n_raises / n_trials
    print(
        f"Mão de borda '{test_hand}' (peso={test_weight:.2f}): "
        f"frequência observada em {n_trials} tentativas = {observed_freq:.2f}"
    )
    assert abs(observed_freq - test_weight) < 0.05, "Frequência observada distante do peso esperado"

    # --- Teste postflop: mão muito forte (trinca) vs range wide -> aposta/raise ---
    agent_hand_strong = [parse_card("8h"), parse_card("8d")]
    board_set = [parse_card("8c"), parse_card("4h"), parse_card("2d")]
    decision_strong = decide_postflop(
        agent_hole_cards=agent_hand_strong,
        board_cards=board_set,
        pot=10.0,
        is_facing_bet=False,
        bet_faced=0.0,
        is_opponent_preflop_aggressor=False,
        n_sims=20_000,
    )
    print(f"\nTrinca de 8 contra range wide, pote livre: {decision_strong.action.name} "
          f"(equity={decision_strong.equity:.1%}) — {decision_strong.rationale}")
    assert decision_strong.action in (ActionType.BET, ActionType.RAISE)

    # --- Teste postflop: mão fraca fora de posição, facing bet grande -> fold ---
    agent_hand_weak = [parse_card("7c"), parse_card("2s")]
    decision_weak = decide_postflop(
        agent_hole_cards=agent_hand_weak,
        board_cards=board_set,
        pot=10.0,
        is_facing_bet=True,
        bet_faced=20.0,  # overbet, pot odds ruins pra mão fraca
        is_opponent_preflop_aggressor=False,
        n_sims=20_000,
    )
    print(f"7-2 offsuit facing overbet de 20 no pote de 10: {decision_weak.action.name} "
          f"(equity={decision_weak.equity:.1%}) — {decision_weak.rationale}")
    assert decision_weak.action == ActionType.FOLD

    print("\nTodos os testes passaram.")