"""
math_engine.py — Métricas financeiras de decisão (Além da Equidade)

Consome equidade (vinda do montecarlo.py, no passo 4) e o GameState (passo 1)
para responder "essa jogada é lucrativa?", não "quem ganha no showdown".

Convenções usadas neste módulo (importante manter consistência com
game_state.py):
  - `pot_before_call`: pote total JÁ incluindo qualquer aposta do oponente,
    mas ANTES de você adicionar seu call. É exatamente `GameState.pot` no
    momento em que você decide.
  - `pot_before_bet` (usado em MDF): pote ANTES da aposta do oponente ser
    adicionada — ou seja, `GameState.pot - amount_to_call`.

Este módulo não faz nenhuma chamada ao numba/Monte Carlo — recebe as
probabilidades já calculadas como argumentos (float). Mantém os cálculos
financeiros isolados e velozes de rodar em Python puro.
"""

from __future__ import annotations

from dataclasses import dataclass

from game_state import GameState


# --------------------------------------------------------------------------- #
# Pot Odds / Implied Odds
# --------------------------------------------------------------------------- #

def required_equity_to_call(pot_before_call: float, call_amount: float) -> float:
    """
    Equidade mínima necessária para que pagar seja lucrativo (break-even).

    pot_before_call já inclui a aposta do oponente. Fórmula clássica:
    required_equity = call / (pot_before_call + call).

    Ex: pote de 150 (já com a aposta do vilão) e você precisa pagar 50
    -> required_equity = 50 / 200 = 25%.
    """
    if call_amount < 0:
        raise ValueError("call_amount não pode ser negativo.")
    if call_amount == 0:
        return 0.0
    denom = pot_before_call + call_amount
    if denom <= 0:
        raise ValueError("Pote + call precisa ser positivo.")
    return call_amount / denom


def implied_odds_required_equity(
    pot_before_call: float,
    call_amount: float,
    expected_future_winnings: float = 0.0,
) -> float:
    """
    Mesma ideia de required_equity_to_call, mas soma ao pote o valor que você
    espera ganhar A MAIS nas próximas streets se acertar sua mão
    (`expected_future_winnings`). Reduz a equidade mínima necessária.
    """
    if expected_future_winnings < 0:
        raise ValueError("expected_future_winnings não pode ser negativo.")
    return required_equity_to_call(
        pot_before_call + expected_future_winnings, call_amount
    )


def pot_odds_for_state(state: GameState) -> float:
    """Atalho: calcula required_equity_to_call direto a partir do GameState."""
    return required_equity_to_call(
        pot_before_call=state.pot, call_amount=state.amount_to_call
    )


# --------------------------------------------------------------------------- #
# MDF — Minimum Defense Frequency
# --------------------------------------------------------------------------- #

def mdf(pot_before_bet: float, bet_size: float) -> float:
    """
    Fração mínima do range que precisa continuar (call/raise) pra impedir que
    QUALQUER blefe do oponente seja automaticamente lucrativo.

    MDF = pot_before_bet / (pot_before_bet + bet_size)

    Sanity check clássico: aposta do tamanho do pote (bet_size == pot) sempre
    dá MDF = 50%, independente do valor absoluto do pote.
    """
    if pot_before_bet <= 0 or bet_size < 0:
        raise ValueError("pot_before_bet deve ser positivo e bet_size não-negativo.")
    if bet_size == 0:
        return 1.0  # sem aposta, não há o que defender
    return pot_before_bet / (pot_before_bet + bet_size)


def mdf_for_state(state: GameState) -> float:
    """
    Atalho a partir do GameState. Assume que `amount_to_call` corresponde
    integralmente à última aposta do oponente nesta street (cenário heads-up
    de uma aposta só — não cobre múltiplos raises na mesma ação ainda).
    """
    bet_size = state.amount_to_call
    pot_before_bet = state.pot - bet_size
    return mdf(pot_before_bet=pot_before_bet, bet_size=bet_size)


# --------------------------------------------------------------------------- #
# Expected Value
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class EVResult:
    """Resultado de um cálculo de EV, com os componentes que o geraram (auditável)."""
    ev: float
    win_probability: float
    lose_probability: float
    tie_probability: float


def ev_call(
    win_probability: float,
    pot_before_call: float,
    call_amount: float,
    tie_probability: float = 0.0,
) -> EVResult:
    """
    EV de pagar uma aposta.

    EV = P_win * V_win - P_lose * V_lose
    onde:
      V_win  = pot_before_call  (lucro se ganhar: todo o pote que já estava
               na mesa, sem contar seu próprio call de volta)
      V_lose = call_amount      (prejuízo se perder: o que você pagou)
      Empate (se houver): você recupera metade do pote total após o call,
      menos o que pagou.
    """
    if not (0.0 <= win_probability <= 1.0):
        raise ValueError("win_probability deve estar entre 0 e 1.")
    if not (0.0 <= tie_probability <= 1.0):
        raise ValueError("tie_probability deve estar entre 0 e 1.")
    lose_probability = 1.0 - win_probability - tie_probability
    if lose_probability < -1e-9:
        raise ValueError("win_probability + tie_probability não pode passar de 1.")
    lose_probability = max(0.0, lose_probability)

    ev = win_probability * pot_before_call - lose_probability * call_amount

    if tie_probability > 0.0:
        total_pot_after_call = pot_before_call + call_amount
        tie_net = (total_pot_after_call / 2.0) - call_amount
        ev += tie_probability * tie_net

    return EVResult(
        ev=ev,
        win_probability=win_probability,
        lose_probability=lose_probability,
        tie_probability=tie_probability,
    )


def ev_call_for_state(state: GameState, win_probability: float, tie_probability: float = 0.0) -> EVResult:
    """Atalho a partir do GameState, usando state.pot e state.amount_to_call."""
    return ev_call(
        win_probability=win_probability,
        pot_before_call=state.pot,
        call_amount=state.amount_to_call,
        tie_probability=tie_probability,
    )


def ev_bet_with_fold_equity(
    fold_probability: float,
    equity_if_called: float,
    pot_before_bet: float,
    bet_size: float,
) -> float:
    """
    EV de uma aposta (bet/raise), considerando fold equity — essencial pra
    avaliar semi-blefes, não só value bets puros.

    EV = Fe * pot_before_bet
       + (1 - Fe) * (Eq * (pot_before_bet + 2*bet_size) - (1 - Eq) * bet_size)

    onde Fe = fold_probability, Eq = equity_if_called.
    """
    if not (0.0 <= fold_probability <= 1.0):
        raise ValueError("fold_probability deve estar entre 0 e 1.")
    if not (0.0 <= equity_if_called <= 1.0):
        raise ValueError("equity_if_called deve estar entre 0 e 1.")

    ev_if_fold = pot_before_bet
    pot_if_called = pot_before_bet + 2 * bet_size
    ev_if_called = equity_if_called * pot_if_called - (1 - equity_if_called) * bet_size

    return fold_probability * ev_if_fold + (1 - fold_probability) * ev_if_called


# --------------------------------------------------------------------------- #
# Auto-teste rápido (python3 math_engine.py)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    # Pot odds clássico: pote de 150 (já com aposta do vilão de 50), pagar 50
    # -> equidade mínima de 25%
    req = required_equity_to_call(pot_before_call=150, call_amount=50)
    assert abs(req - 0.25) < 1e-9, req

    # Implied odds reduz a equidade necessária
    req_implied = implied_odds_required_equity(150, 50, expected_future_winnings=100)
    assert req_implied < req
    assert abs(req_implied - (50 / 300)) < 1e-9

    # MDF: aposta do tamanho do pote -> defende 50% sempre
    assert abs(mdf(pot_before_bet=100, bet_size=100) - 0.5) < 1e-9
    # Meio pote -> defende 66.7%
    assert abs(mdf(pot_before_bet=100, bet_size=50) - (2 / 3)) < 1e-9
    # Overbet 2x pote -> defende 33.3%
    assert abs(mdf(pot_before_bet=100, bet_size=200) - (1 / 3)) < 1e-9

    # EV de call: equidade exatamente igual ao pot odds -> EV ~ 0
    result_breakeven = ev_call(win_probability=0.25, pot_before_call=150, call_amount=50)
    assert abs(result_breakeven.ev) < 1e-9, result_breakeven

    # EV de call com equidade acima do necessário -> EV positivo
    result_profitable = ev_call(win_probability=0.40, pot_before_call=150, call_amount=50)
    assert result_profitable.ev > 0

    # EV de call com equidade abaixo do necessário -> EV negativo (blunder clássico)
    result_blunder = ev_call(win_probability=0.10, pot_before_call=150, call_amount=50)
    assert result_blunder.ev < 0

    # Integração com GameState: hero enfrenta aposta de 4 no flop
    from game_state import Action, ActionType, PlayerState, Position, Street

    players = (
        PlayerState(name="hero", position=Position.BTN, stack=100.0, is_hero=True),
        PlayerState(name="villain", position=Position.BB, stack=100.0),
    )
    state = GameState(players=players, pot=10.0, street=Street.FLOP, hero_name="hero")
    state = state.apply_action(Action("villain", ActionType.BET, Street.FLOP, amount=5.0))

    assert state.amount_to_call == 5.0
    assert state.pot == 15.0

    req_state = pot_odds_for_state(state)
    assert abs(req_state - (5 / 20)) < 1e-9  # 25%

    mdf_state = mdf_for_state(state)
    assert abs(mdf_state - (10 / 15)) < 1e-9  # pot_before_bet=10, bet=5 -> 66.7%

    ev_state = ev_call_for_state(state, win_probability=0.30)
    assert ev_state.ev > 0  # 30% > 25% necessário -> lucrativo

    # EV de aposta com fold equity (semi-blefe)
    ev_bet = ev_bet_with_fold_equity(
        fold_probability=0.4, equity_if_called=0.35, pot_before_bet=10, bet_size=7
    )
    # cálculo manual: 0.4*10 + 0.6*(0.35*24 - 0.65*7) = 4 + 0.6*(8.4-4.55) = 4+2.31 = 6.31
    assert abs(ev_bet - 6.31) < 1e-2, ev_bet

    print("Todos os testes passaram.")
    print(f"Pot odds (equidade mínima): {req_state:.1%}")
    print(f"MDF: {mdf_state:.1%}")
    print(f"EV do call com 30% de equidade: {ev_state.ev:.2f}")
    print(f"EV do semi-blefe: {ev_bet:.2f}")