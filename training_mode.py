"""
training_mode.py — "Training Mode" pro app.py.

Não modifica app.py diretamente (mesma filosofia do range_equity.py: não
mexer em código existente sem necessidade). Exponho `render_training_mode()`
— chame de dentro de uma aba nova no seu app.py:

    import streamlit as st
    from training_mode import render_training_mode

    tab1, tab2 = st.tabs(["Calculadora", "Training Mode"])
    with tab2:
        render_training_mode()

SIMPLIFICAÇÃO DELIBERADA (documentar pro usuário na UI também): o modo de
treino é heads-up (herói vs. 1 agente), não 6-max de verdade. A posição do
herói só determina qual RANGE de RFI e qual SIZING de abertura são usados —
os blinds são tratados como dinheiro morto fixo (1.5bb) já no pote, não há
modelagem de outros jogadores foldando antes. Isso é suficiente pro objetivo
de treino (ler ranges, calcular pot odds, evitar blunders de EV), mas não
é um simulador de mesa completa.

Preflop: herói decide RAISE (tamanho fixo da posição) ou FOLD. Se herói abre,
o agente responde CALL ou FOLD (heurística: equidade do agente vs. o range de
RFI do herói, comparada a pot odds — reaproveita as mesmas ferramentas dos
passos 3/4, sem precisar de um arquivo de "defend range" ainda inexistente).
Postflop: agente sempre age primeiro (papel de fora de posição). Um raise por
street é permitido de cada lado; a segunda resposta a um raise é sempre
fold-ou-call (sem re-raise em cascata), pra manter a máquina de estados finita
numa v1.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Optional

import streamlit as st

from cards import RANKS, SUITS, card_str, full_deck, parse_card
from evaluator import describe, evaluate7_py
from game_state import Action, ActionType, GameState, PlayerState, Position, Street
from gto_agent import OPEN_SIZING_BB, decide_postflop, decide_preflop, load_rfi_range
from math_engine import required_equity_to_call
from range_equity import compute_equity_vs_range
from blunder_detector import (
    Verdict,
    evaluate_postflop_decision,
    evaluate_preflop_decision,
)

BIG_BLIND = 1.0
STARTING_STACK = 100.0
INITIAL_POT = 1.5  # 0.5 SB + 1.0 BB, tratado como dinheiro morto (ver docstring)
N_SIMS_UI = 20_000  # menor que o default (30k) pra manter a UI responsiva

RFI_POSITIONS = [Position.UTG, Position.MP, Position.CO, Position.BTN, Position.SB]

SUIT_SYMBOL = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
RED_SUITS = {"h", "d"}


# --------------------------------------------------------------------------- #
# Funções puras (sem Streamlit) — testáveis isoladamente
# --------------------------------------------------------------------------- #

def cards_to_hand_notation(c0: int, c1: int) -> str:
    """Extrai a notação padrão ('AKs', 'QQ', '72o') de dois inteiros-carta."""
    rank0, rank1 = (c0 >> 8) & 0xF, (c1 >> 8) & 0xF
    suit0_bit, suit1_bit = (c0 >> 12) & 0xF, (c1 >> 12) & 0xF
    suited = suit0_bit == suit1_bit
    if rank0 == rank1:
        return f"{RANKS[rank0]}{RANKS[rank0]}"
    hi, lo = max(rank0, rank1), min(rank0, rank1)
    return f"{RANKS[hi]}{RANKS[lo]}{'s' if suited else 'o'}"


def format_card(card: int) -> str:
    s = card_str(card)
    rank, suit = s[0], s[1]
    symbol = SUIT_SYMBOL[suit]
    return f"{rank}{symbol}"


def deal_new_hand(rng: random.Random) -> dict:
    """Distribui posição, cartas do herói/agente e as 5 do board (reveladas aos poucos)."""
    position = rng.choice(RFI_POSITIONS)
    deck = full_deck()
    rng.shuffle(deck)
    hero_cards = deck[0:2]
    agent_cards = deck[2:4]
    board = deck[4:9]  # as 5 cartas já sorteadas; vamos revelar 0/3/4/5 delas

    players = (
        PlayerState(name="hero", position=position, stack=STARTING_STACK, is_hero=True),
        PlayerState(name="agent", position=Position.BB, stack=STARTING_STACK),
    )
    gs = GameState(players=players, pot=INITIAL_POT, street=Street.PREFLOP, hero_name="hero")

    return {
        "gs": gs,
        "hero_position": position,
        "hero_cards": hero_cards,
        "agent_cards": agent_cards,
        "board": board,
        "board_revealed": 0,
        "stage": "preflop_hero",  # preflop_hero -> preflop_agent_resolved -> postflop_* -> showdown/ended
        "hand_over": False,
        "winner": None,  # "hero" | "agent" | "showdown"
        "feedback": [],  # lista de (titulo, Verdict, explicacao)
        "raised_this_street": False,
    }


def agent_preflop_response(agent_cards: list[int], hero_position: Position, pot_after_raise: float, call_amount: float) -> ActionType:
    """
    Decide se o agente paga ou folda a abertura do herói. Sem range de defend
    ainda — usa a mesma lógica de equidade-vs-pot-odds dos outros módulos,
    contra o range de RFI do herói (o range que sabemos que ele deveria ter
    usado, já que decide_preflop/evaluate_preflop_decision usam a mesma fonte).
    """
    hero_range = load_rfi_range(hero_position)
    equity_result = compute_equity_vs_range(agent_cards, [], hero_range, n_sims=N_SIMS_UI)
    equity = equity_result["equity_pct"] / 100.0
    required = required_equity_to_call(pot_before_call=pot_after_raise, call_amount=call_amount)
    return ActionType.CALL if equity >= required else ActionType.FOLD


# --------------------------------------------------------------------------- #
# Renderização Streamlit
# --------------------------------------------------------------------------- #

def _init_session() -> None:
    if "training_hand" not in st.session_state:
        st.session_state.training_rng = random.Random()
        st.session_state.training_hand = None
        st.session_state.training_stats = {"correct": 0, "inaccuracy": 0, "blunder": 0}


def _record_feedback(title: str, verdict: Verdict, explanation: str) -> None:
    st.session_state.training_hand["feedback"].append((title, verdict, explanation))
    key = {"CORRECT": "correct", "INACCURACY": "inaccuracy", "BLUNDER": "blunder"}[verdict.name]
    st.session_state.training_stats[key] += 1


def _verdict_box(title: str, verdict: Verdict, explanation: str) -> None:
    text = f"**{title}** — {explanation}"
    if verdict == Verdict.CORRECT:
        st.success(text, icon="✅")
    elif verdict == Verdict.INACCURACY:
        st.warning(text, icon="⚠️")
    else:
        st.error(text, icon="🚨")


def _start_new_hand() -> None:
    st.session_state.training_hand = deal_new_hand(st.session_state.training_rng)


def _current_bb_call_amount(gs: GameState, is_agent: bool) -> float:
    return gs.amount_to_call


def render_training_mode() -> None:
    _init_session()
    st.subheader("Training Mode")
    st.caption(
        "Heads-up contra o agente. As posições definem apenas o range/sizing de "
        "abertura — blinds são tratadas como dinheiro morto fixo (não é 6-max completo)."
    )

    stats = st.session_state.training_stats
    total = sum(stats.values())
    if total > 0:
        c1, c2, c3 = st.columns(3)
        c1.metric("Corretas", stats["correct"])
        c2.metric("Inaccuracies", stats["inaccuracy"])
        c3.metric("Blunders", stats["blunder"])

    hand = st.session_state.training_hand
    if hand is None or hand["hand_over"]:
        if hand is not None:
            st.divider()
            for title, verdict, explanation in hand["feedback"]:
                _verdict_box(title, verdict, explanation)
            if hand["winner"] == "hero":
                st.info("Agente foldou — mão encerrada.")
            elif hand["winner"] == "showdown":
                _render_showdown(hand)
        if st.button("Nova mão", type="primary"):
            _start_new_hand()
            st.rerun()
        return

    gs: GameState = hand["gs"]
    hero_cards = hand["hero_cards"]

    st.divider()
    cols = st.columns([1, 1, 2])
    cols[0].markdown(f"**Posição:** {hand['hero_position'].name}")
    cols[1].markdown(f"**Pote:** {gs.pot:.2f}bb")
    hand_str = " ".join(format_card(c) for c in hero_cards)
    cols[2].markdown(f"**Sua mão:** {hand_str}")

    if hand["board_revealed"] > 0:
        board_str = " ".join(format_card(c) for c in hand["board"][: hand["board_revealed"]])
        st.markdown(f"**Board:** {board_str}")

    for title, verdict, explanation in hand["feedback"]:
        _verdict_box(title, verdict, explanation)

    if hand["stage"] == "preflop_hero":
        _render_preflop_hero_turn(hand)
    elif hand["stage"].startswith("postflop_hero_free"):
        _render_postflop_hero_free(hand)
    elif hand["stage"].startswith("postflop_hero_facing"):
        _render_postflop_hero_facing(hand)
    elif hand["stage"].startswith("postflop_hero_final"):
        _render_postflop_hero_final_call_or_fold(hand)


def _render_preflop_hero_turn(hand: dict) -> None:
    position = hand["hero_position"]
    sizing = OPEN_SIZING_BB[position]
    st.write(f"Você é o primeiro a agir. Abrir custaria **{sizing:.1f}bb**.")

    c1, c2 = st.columns(2)
    if c1.button(f"Abrir ({sizing:.1f}bb)", key="pf_raise"):
        _apply_hero_preflop_raise(hand)
        st.rerun()
    if c2.button("Foldar", key="pf_fold"):
        _apply_hero_preflop_fold(hand)
        st.rerun()


def _apply_hero_preflop_fold(hand: dict) -> None:
    hand_notation = cards_to_hand_notation(*hand["hero_cards"])
    fb = evaluate_preflop_decision(hand["hero_position"], hand_notation, ActionType.FOLD)
    _record_feedback("Decisão preflop", fb.verdict, fb.explanation)
    hand["hand_over"] = True
    hand["winner"] = "agent"


def _apply_hero_preflop_raise(hand: dict) -> None:
    position = hand["hero_position"]
    hand_notation = cards_to_hand_notation(*hand["hero_cards"])
    fb = evaluate_preflop_decision(position, hand_notation, ActionType.RAISE)
    _record_feedback("Decisão preflop", fb.verdict, fb.explanation)

    sizing = OPEN_SIZING_BB[position]
    gs: GameState = hand["gs"]
    gs = gs.apply_action(Action("hero", ActionType.RAISE, Street.PREFLOP, amount=sizing))
    hand["gs"] = gs

    call_amount = sizing  # agente ainda não colocou nada nesta street além do blind morto já contabilizado no pote
    agent_action = agent_preflop_response(
        hand["agent_cards"], position, pot_after_raise=gs.pot, call_amount=call_amount
    )
    if agent_action == ActionType.FOLD:
        hand["hand_over"] = True
        hand["winner"] = "hero"
        return

    gs = gs.apply_action(Action("agent", ActionType.CALL, Street.PREFLOP, amount=call_amount))
    hand["gs"] = gs.advance_street()
    hand["board_revealed"] = 3
    hand["stage"] = "postflop_hero_pending"  # placeholder, resolvido abaixo
    _agent_postflop_free_action(hand)


def _agent_postflop_free_action(hand: dict) -> None:
    """Agente age primeiro (OOP) numa street, sem estar facing bet."""
    gs: GameState = hand["gs"]
    board = hand["board"][: hand["board_revealed"]]
    decision = decide_postflop(
        agent_hole_cards=hand["agent_cards"],
        board_cards=board,
        pot=gs.pot,
        is_facing_bet=False,
        bet_faced=0.0,
        is_opponent_preflop_aggressor=True,   # herói foi o agressor preflop
        opponent_position=hand["hero_position"],
        n_sims=N_SIMS_UI,
    )
    if decision.action == ActionType.CHECK:
        hand["gs"] = gs.apply_action(Action("agent", ActionType.CHECK, gs.street))
        hand["stage"] = "postflop_hero_free"
    else:
        hand["gs"] = gs.apply_action(Action("agent", ActionType.BET, gs.street, amount=decision.amount))
        hand["stage"] = "postflop_hero_facing"
        hand["pending_bet"] = decision.amount


def _render_postflop_hero_free(hand: dict) -> None:
    gs: GameState = hand["gs"]
    st.write("O agente deu **check**. Sua vez.")
    default_bet = round(0.66 * gs.pot, 2)
    bet_size = st.slider("Tamanho da aposta (se for apostar)", 0.0, float(gs.effective_stack), default_bet, key=f"bet_{gs.street.name}")

    c1, c2 = st.columns(2)
    if c1.button("Check", key=f"check_{gs.street.name}"):
        _resolve_hero_postflop_action(hand, ActionType.CHECK, 0.0)
        st.rerun()
    if c2.button(f"Apostar {bet_size:.2f}bb", key=f"bet_btn_{gs.street.name}"):
        _resolve_hero_postflop_action(hand, ActionType.BET, bet_size)
        st.rerun()


def _render_postflop_hero_facing(hand: dict) -> None:
    gs: GameState = hand["gs"]
    bet = hand.get("pending_bet", gs.amount_to_call)
    st.write(f"O agente **apostou {bet:.2f}bb**. Sua vez.")
    default_raise = round(bet + 0.66 * (gs.pot + bet), 2)
    raise_size = st.slider(
        "Tamanho do raise total (se for subir)", bet, float(gs.effective_stack), min(default_raise, gs.effective_stack),
        key=f"raise_{gs.street.name}",
    )

    c1, c2, c3 = st.columns(3)
    if c1.button("Foldar", key=f"foldf_{gs.street.name}"):
        _resolve_hero_postflop_action(hand, ActionType.FOLD, 0.0, bet_faced=bet)
        st.rerun()
    if c2.button(f"Pagar {bet:.2f}bb", key=f"callf_{gs.street.name}"):
        _resolve_hero_postflop_action(hand, ActionType.CALL, bet, bet_faced=bet)
        st.rerun()
    if c3.button(f"Subir para {raise_size:.2f}bb", key=f"raisef_{gs.street.name}"):
        _resolve_hero_postflop_action(hand, ActionType.RAISE, raise_size, bet_faced=bet)
        st.rerun()


def _render_postflop_hero_final_call_or_fold(hand: dict) -> None:
    """Cap da v1: depois que AMBOS deram um raise na street, a resposta final é só fold/call."""
    gs: GameState = hand["gs"]
    bet = hand["pending_bet"]
    st.write(f"O agente **respondeu com raise para {bet:.2f}bb**. Última decisão desta rodada: pagar ou foldar.")
    c1, c2 = st.columns(2)
    if c1.button("Foldar", key=f"foldfinal_{gs.street.name}"):
        _resolve_hero_postflop_action(hand, ActionType.FOLD, 0.0, bet_faced=bet, is_final=True)
        st.rerun()
    if c2.button(f"Pagar {bet:.2f}bb", key=f"callfinal_{gs.street.name}"):
        _resolve_hero_postflop_action(hand, ActionType.CALL, bet, bet_faced=bet, is_final=True)
        st.rerun()


def _resolve_hero_postflop_action(
    hand: dict, action: ActionType, amount: float, bet_faced: float = 0.0, is_final: bool = False
) -> None:
    gs: GameState = hand["gs"]
    is_facing_bet = bet_faced > 0.0

    fb = evaluate_postflop_decision(
        user_hole_cards=hand["hero_cards"],
        board_cards=hand["board"][: hand["board_revealed"]],
        pot=gs.pot,
        user_action=action,
        user_amount=amount,
        is_facing_bet=is_facing_bet,
        bet_faced=bet_faced,
        opponent_was_preflop_aggressor=False,  # agente não foi o agressor preflop (herói abriu)
        n_sims=N_SIMS_UI,
    )
    _record_feedback(f"Decisão no {gs.street.name.lower()}", fb.verdict, fb.explanation)

    if action == ActionType.FOLD:
        hand["hand_over"] = True
        hand["winner"] = "agent"
        return

    if action == ActionType.CHECK:
        gs = gs.apply_action(Action("hero", ActionType.CHECK, gs.street))
        hand["gs"] = gs
        _advance_street_or_showdown(hand)
        return

    if action == ActionType.CALL:
        gs = gs.apply_action(Action("hero", ActionType.CALL, gs.street, amount=amount))
        hand["gs"] = gs
        _advance_street_or_showdown(hand)
        return

    # BET ou RAISE
    increment = amount if action == ActionType.BET else max(0.0, amount - bet_faced)
    gs = gs.apply_action(Action("hero", action, gs.street, amount=increment))
    hand["gs"] = gs

    if is_final:
        # v1 não permite mais respostas depois do "raise final" do agente — encerra a street
        _advance_street_or_showdown(hand)
        return

    _agent_postflop_facing_action(hand, hero_bet_total=amount)


def _agent_postflop_facing_action(hand: dict, hero_bet_total: float) -> None:
    gs: GameState = hand["gs"]
    board = hand["board"][: hand["board_revealed"]]
    decision = decide_postflop(
        agent_hole_cards=hand["agent_cards"],
        board_cards=board,
        pot=gs.pot,
        is_facing_bet=True,
        bet_faced=hero_bet_total,
        is_opponent_preflop_aggressor=True,
        opponent_position=hand["hero_position"],
        n_sims=N_SIMS_UI,
    )
    if decision.action == ActionType.FOLD:
        hand["hand_over"] = True
        hand["winner"] = "hero"
        return
    if decision.action == ActionType.CALL:
        gs = gs.apply_action(Action("agent", ActionType.CALL, gs.street, amount=hero_bet_total))
        hand["gs"] = gs
        _advance_street_or_showdown(hand)
        return
    # RAISE do agente -> herói tem só fold-ou-call (cap da v1)
    gs = gs.apply_action(Action("agent", ActionType.RAISE, gs.street, amount=decision.amount - hero_bet_total))
    hand["gs"] = gs
    hand["stage"] = "postflop_hero_final"
    hand["pending_bet"] = decision.amount


def _advance_street_or_showdown(hand: dict) -> None:
    gs: GameState = hand["gs"]
    if gs.street == Street.RIVER:
        hand["hand_over"] = True
        hand["winner"] = "showdown"
        return
    hand["gs"] = gs.advance_street()
    hand["board_revealed"] = min(5, hand["board_revealed"] + (1 if gs.street != Street.PREFLOP else 3))
    hand["stage"] = "postflop_hero_pending"
    _agent_postflop_free_action(hand)


def _render_showdown(hand: dict) -> None:
    board = hand["board"]
    hero_score = evaluate7_py(hand["hero_cards"] + board)
    agent_score = evaluate7_py(hand["agent_cards"] + board)

    hero_str = " ".join(format_card(c) for c in hand["hero_cards"])
    agent_str = " ".join(format_card(c) for c in hand["agent_cards"])
    board_str = " ".join(format_card(c) for c in board)

    st.markdown(f"**Board final:** {board_str}")
    st.markdown(f"**Você:** {hero_str} — {describe(hero_score)}")
    st.markdown(f"**Agente:** {agent_str} — {describe(agent_score)}")

    if hero_score > agent_score:
        st.success("Você ganhou a mão!")
    elif hero_score < agent_score:
        st.error("Você perdeu a mão.")
    else:
        st.info("Empate (chop).")

    st.caption(
        "Lembrete: o resultado da mão é variância — os vereditos acima (✅/⚠️/🚨) "
        "são o que importa pro seu aprendizado, não quem ganhou essa mão específica."
    )