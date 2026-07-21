"""
blunder_detector.py — Julga pelo EV, não pelo resultado.

Depende de: game_state.py (passo 1), math_engine.py (passo 3),
range_equity.py (passo 4), gto_agent.py (passo 5).

Dois modos de avaliação, com critérios DIFERENTES de propósito:

  - Preflop: não dá pra calcular EV exato sem a árvore de jogo completa, então
    julgamos por DESVIO DE FREQUÊNCIA em relação ao range de RFI (ex: abrir
    uma mão que o range nunca abre = Blunder; foldar uma mão de borda que
    abre 97% das vezes = Inaccuracy, não Blunder — é só a linha menos comum).

  - Postflop: julgamos por PERDA DE EV. Enumeramos as ações disponíveis
    (fold/check/call/bet/raise), calculamos o EV de cada uma usando a mesma
    equidade-vs-range-assumido que o gto_agent.py usa pra decidir, e comparamos
    o EV da ação do usuário com o EV da melhor ação disponível. A diferença
    (ev_loss) é o que classifica Blunder vs. Inaccuracy vs. Correto — nunca
    "ganhou a mão = certo, perdeu a mão = errado".
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

from game_state import ActionType, Position
from math_engine import ev_bet_with_fold_equity, ev_call, mdf, required_equity_to_call
from range_equity import compute_equity_vs_range
from gto_agent import (
    DEFAULT_BET_SIZE_POT_FRACTION,
    assumed_range_for_player,
    load_rfi_range,
)


class Verdict(Enum):
    CORRECT = auto()
    INACCURACY = auto()
    BLUNDER = auto()


# --------------------------------------------------------------------------- #
# Preflop — julgamento por frequência (não há EV fechado sem árvore completa)
# --------------------------------------------------------------------------- #

PREFLOP_HIGH_WEIGHT_THRESHOLD = 0.8
PREFLOP_LOW_WEIGHT_THRESHOLD = 0.2


@dataclass(frozen=True)
class PreflopFeedback:
    verdict: Verdict
    range_weight: float
    hand: str
    explanation: str


def evaluate_preflop_decision(
    position: Position, hand: str, user_action: ActionType
) -> PreflopFeedback:
    if user_action not in (ActionType.RAISE, ActionType.FOLD):
        raise ValueError(
            "evaluate_preflop_decision só avalia RFI (RAISE vs FOLD); "
            "ações facing-raise (3-bet/call/defend) ainda não têm range de referência."
        )

    weight = load_rfi_range(position).get(hand, 0.0)

    if user_action == ActionType.RAISE:
        if weight >= PREFLOP_HIGH_WEIGHT_THRESHOLD:
            verdict = Verdict.CORRECT
            explanation = f"'{hand}' abre {weight:.0%} das vezes em {position.name} — linha padrão."
        elif weight > 0.0:
            verdict = Verdict.INACCURACY
            explanation = (
                f"'{hand}' abre só {weight:.0%} das vezes em {position.name} — "
                f"jogável, mas não é a linha mais frequente."
            )
        else:
            verdict = Verdict.BLUNDER
            explanation = f"'{hand}' está fora do range de abertura de {position.name} (peso 0%)."
    else:  # FOLD
        if weight <= PREFLOP_LOW_WEIGHT_THRESHOLD:
            verdict = Verdict.CORRECT
            explanation = f"'{hand}' abre só {weight:.0%} das vezes em {position.name} — foldar é razoável."
        elif weight < 1.0:
            verdict = Verdict.INACCURACY
            explanation = (
                f"'{hand}' deveria abrir {weight:.0%} das vezes em {position.name} — "
                f"foldar aqui abre mão de uma frequência considerável de raise."
            )
        else:
            verdict = Verdict.BLUNDER
            explanation = f"'{hand}' deveria SEMPRE abrir em {position.name} (peso 100%) — fold aqui é erro grave."

    return PreflopFeedback(verdict=verdict, range_weight=weight, hand=hand, explanation=explanation)


# --------------------------------------------------------------------------- #
# Postflop — julgamento por EV
# --------------------------------------------------------------------------- #

BLUNDER_EV_LOSS_FRACTION_OF_POT = 0.15
INACCURACY_EV_LOSS_FRACTION_OF_POT = 0.05


@dataclass(frozen=True)
class ActionEV:
    action: ActionType
    amount: float
    ev: float


@dataclass(frozen=True)
class PostflopFeedback:
    verdict: Verdict
    user_ev: float
    best_ev: float
    ev_loss: float
    best_action: ActionType
    best_amount: float
    equity: float
    all_action_evs: tuple[ActionEV, ...]
    explanation: str


def _raise_ev_facing_bet(
    pot: float, bet_faced: float, equity: float, raise_increment: Optional[float] = None
) -> ActionEV:
    """
    EV de re-levantar (raise) sobre uma aposta já existente.

    Atenção à assimetria: se o oponente FOLDA, o herói ganha só o pote que já
    existia ANTES da sua ação (`pot`, que por convenção já inclui a aposta do
    oponente) — as fichas que o próprio herói colocou (call + raise) apenas
    "voltam" pra ele, não são lucro. Se o oponente PAGA o raise, o herói
    arriscou call+raise no total, não só o incremento do raise — diferente
    da aposta "simples" (onde ambos os lados arriscam o mesmo valor), então
    NÃO dá pra usar ev_bet_with_fold_equity() direto aqui (aquela função
    assume uma aposta simétrica a partir de um pote neutro).
    """
    call_amount = bet_faced
    if raise_increment is None:
        raise_increment = DEFAULT_BET_SIZE_POT_FRACTION * (pot + call_amount)

    # MDF de villain contra o incremento do raise, com base no pote já
    # considerando o call do herói (pot + call_amount é o que villain estaria
    # defendendo contra o valor extra do raise).
    fold_prob = 1.0 - mdf(pot_before_bet=pot + call_amount, bet_size=raise_increment)

    hero_total_risk = call_amount + raise_increment
    ev_if_fold = pot  # fichas do próprio herói (call+raise) só retornam — não são lucro
    ev_if_called = equity * (pot + raise_increment) - (1.0 - equity) * hero_total_risk

    ev = fold_prob * ev_if_fold + (1.0 - fold_prob) * ev_if_called
    return ActionEV(action=ActionType.RAISE, amount=hero_total_risk, ev=ev)


def _bet_ev_free_action(pot: float, equity: float, bet_size: Optional[float] = None) -> ActionEV:
    """EV de apostar (ação livre), com sizing padrão salvo se outro for informado."""
    size = bet_size if bet_size is not None else DEFAULT_BET_SIZE_POT_FRACTION * pot
    fold_prob = 1.0 - mdf(pot_before_bet=pot, bet_size=size)
    ev = ev_bet_with_fold_equity(
        fold_probability=fold_prob, equity_if_called=equity, pot_before_bet=pot, bet_size=size
    )
    return ActionEV(action=ActionType.BET, amount=size, ev=ev)


def evaluate_postflop_decision(
    user_hole_cards: list[int],
    board_cards: list[int],
    pot: float,
    user_action: ActionType,
    user_amount: float,
    is_facing_bet: bool,
    bet_faced: float,
    opponent_was_preflop_aggressor: bool,
    opponent_position: Optional[Position] = None,
    n_sims: int = 30_000,
) -> PostflopFeedback:
    """
    Avalia a decisão postflop do usuário comparando o EV da ação escolhida
    com o EV da melhor ação disponível, ambos calculados contra o MESMO range
    assumido do adversário que o gto_agent.py usaria nesta posição (reaproveita
    `assumed_range_for_player` — mesma heurística, mesma limitação documentada
    em gto_agent.py sobre não haver range-tracking real ainda).
    """
    opponent_range = assumed_range_for_player(opponent_was_preflop_aggressor, opponent_position)
    equity_result = compute_equity_vs_range(user_hole_cards, board_cards, opponent_range, n_sims=n_sims)
    equity = equity_result["equity_pct"] / 100.0

    candidates: list[ActionEV] = [ActionEV(action=ActionType.FOLD, amount=0.0, ev=0.0)]

    if is_facing_bet:
        required_equity = required_equity_to_call(pot_before_call=pot, call_amount=bet_faced)
        call_ev = ev_call(win_probability=equity, pot_before_call=pot, call_amount=bet_faced).ev
        candidates.append(ActionEV(action=ActionType.CALL, amount=bet_faced, ev=call_ev))
        candidates.append(_raise_ev_facing_bet(pot=pot, bet_faced=bet_faced, equity=equity))
    else:
        required_equity = 0.0
        candidates.append(ActionEV(action=ActionType.CHECK, amount=0.0, ev=0.0))
        candidates.append(_bet_ev_free_action(pot=pot, equity=equity))

    best = max(candidates, key=lambda c: c.ev)

    if user_action == ActionType.FOLD:
        user_ev = 0.0
    elif user_action == ActionType.CHECK:
        user_ev = 0.0
    elif user_action == ActionType.CALL:
        user_ev = ev_call(win_probability=equity, pot_before_call=pot, call_amount=bet_faced).ev
    elif user_action in (ActionType.BET, ActionType.RAISE):
        if is_facing_bet:
            raise_increment = max(0.0, user_amount - bet_faced)
            user_ev = _raise_ev_facing_bet(
                pot=pot, bet_faced=bet_faced, equity=equity, raise_increment=raise_increment
            ).ev
        else:
            fold_prob = 1.0 - mdf(pot_before_bet=pot, bet_size=user_amount)
            user_ev = ev_bet_with_fold_equity(
                fold_probability=fold_prob, equity_if_called=equity,
                pot_before_bet=pot, bet_size=user_amount,
            )
    else:
        raise ValueError(f"Ação desconhecida: {user_action}")

    ev_loss = max(0.0, best.ev - user_ev)
    ev_loss_fraction = ev_loss / pot if pot > 0 else 0.0

    if ev_loss_fraction >= BLUNDER_EV_LOSS_FRACTION_OF_POT:
        verdict = Verdict.BLUNDER
    elif ev_loss_fraction >= INACCURACY_EV_LOSS_FRACTION_OF_POT:
        verdict = Verdict.INACCURACY
    else:
        verdict = Verdict.CORRECT

    if verdict == Verdict.CORRECT:
        explanation = (
            f"Equidade de {equity:.1%}. Sua ação ({user_action.name}) teve EV {user_ev:+.2f}, "
            f"próximo da melhor opção ({best.action.name}, EV {best.ev:+.2f})."
        )
    else:
        explanation = (
            f"Equidade de {equity:.1%} (odds necessário: {required_equity:.1%}). "
            f"Sua ação ({user_action.name}) teve EV {user_ev:+.2f}; a melhor opção era "
            f"{best.action.name}{f' de {best.amount:.2f}' if best.amount else ''} "
            f"(EV {best.ev:+.2f}) — perda de {ev_loss:.2f} ({ev_loss_fraction:.1%} do pote)."
        )

    return PostflopFeedback(
        verdict=verdict,
        user_ev=user_ev,
        best_ev=best.ev,
        ev_loss=ev_loss,
        best_action=best.action,
        best_amount=best.amount,
        equity=equity,
        all_action_evs=tuple(candidates),
        explanation=explanation,
    )


# --------------------------------------------------------------------------- #
# Auto-teste (python3 blunder_detector.py)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    from cards import parse_card

    fb = evaluate_preflop_decision(Position.UTG, "AA", ActionType.RAISE)
    assert fb.verdict == Verdict.CORRECT
    print(f"AA raise em UTG -> {fb.verdict.name}: {fb.explanation}")

    fb = evaluate_preflop_decision(Position.UTG, "AA", ActionType.FOLD)
    assert fb.verdict == Verdict.BLUNDER
    print(f"AA fold em UTG -> {fb.verdict.name}: {fb.explanation}")

    fb = evaluate_preflop_decision(Position.UTG, "72o", ActionType.RAISE)
    assert fb.verdict == Verdict.BLUNDER
    print(f"72o raise em UTG -> {fb.verdict.name}: {fb.explanation}")

    utg_range = load_rfi_range(Position.UTG)
    mid_hand = next(
        h for h, w in utg_range.items()
        if PREFLOP_LOW_WEIGHT_THRESHOLD < w < PREFLOP_HIGH_WEIGHT_THRESHOLD
    )
    fb_fold = evaluate_preflop_decision(Position.UTG, mid_hand, ActionType.FOLD)
    fb_raise = evaluate_preflop_decision(Position.UTG, mid_hand, ActionType.RAISE)
    assert fb_fold.verdict == Verdict.INACCURACY
    assert fb_raise.verdict == Verdict.INACCURACY
    print(
        f"\n'{mid_hand}' (peso={utg_range[mid_hand]:.0%}) "
        f"fold -> {fb_fold.verdict.name}; raise -> {fb_raise.verdict.name}"
    )

    user_hand_weak = [parse_card("7c"), parse_card("2s")]
    board = [parse_card("Ah"), parse_card("Kd"), parse_card("Qc")]
    fb_call_bad = evaluate_postflop_decision(
        user_hole_cards=user_hand_weak,
        board_cards=board,
        pot=10.0,
        user_action=ActionType.CALL,
        user_amount=8.0,
        is_facing_bet=True,
        bet_faced=8.0,
        opponent_was_preflop_aggressor=True,
        opponent_position=Position.BTN,
        n_sims=20_000,
    )
    print(f"\n7-2 paga aposta grande em board A-K-Q -> {fb_call_bad.verdict.name}")
    print(fb_call_bad.explanation)
    assert fb_call_bad.verdict == Verdict.BLUNDER

    fb_fold_good = evaluate_postflop_decision(
        user_hole_cards=user_hand_weak,
        board_cards=board,
        pot=10.0,
        user_action=ActionType.FOLD,
        user_amount=0.0,
        is_facing_bet=True,
        bet_faced=8.0,
        opponent_was_preflop_aggressor=True,
        opponent_position=Position.BTN,
        n_sims=20_000,
    )
    print(f"\n7-2 folda a mesma aposta -> {fb_fold_good.verdict.name}")
    assert fb_fold_good.verdict == Verdict.CORRECT

    user_hand_strong = [parse_card("8h"), parse_card("8d")]
    board_set = [parse_card("8c"), parse_card("4h"), parse_card("2c")]
    fb_underbet = evaluate_postflop_decision(
        user_hole_cards=user_hand_strong,
        board_cards=board_set,
        pot=10.0,
        user_action=ActionType.CHECK,
        user_amount=0.0,
        is_facing_bet=False,
        bet_faced=0.0,
        opponent_was_preflop_aggressor=False,
        n_sims=20_000,
    )
    print(f"\nTrinca de 8 só dá check -> {fb_underbet.verdict.name}")
    print(fb_underbet.explanation)
    assert fb_underbet.verdict in (Verdict.INACCURACY, Verdict.BLUNDER)

    print("\nTodos os testes passaram.")