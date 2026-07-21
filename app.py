import time

import streamlit as st

from cards import RANKS, SUITS, parse_card, card_str, full_deck
from montecarlo import compute_equity
from training_mode import render_training_mode

st.set_page_config(page_title="Motor de Equidade — Texas Hold'em", page_icon="🃏", layout="centered")

st.title("🃏 Motor de Equidade Monte Carlo — Texas Hold'em")

SUIT_SYMBOLS = {"s": "♠", "h": "♥", "d": "♦", "c": "♣"}
SUIT_COLOR = {"s": "black", "h": "red", "d": "red", "c": "black"}


def card_picker(label, key, exclude):
    col1, col2 = st.columns(2)
    with col1:
        rank = st.selectbox(f"{label} — rank", list(RANKS), index=None, key=f"{key}_r", placeholder="—")
    with col2:
        suit = st.selectbox(f"{label} — naipe", list(SUITS), index=None, key=f"{key}_s",
                             format_func=lambda s: SUIT_SYMBOLS[s], placeholder="—")
    if rank is None or suit is None:
        return None
    card = parse_card(rank + suit)
    if card in exclude:
        st.error(f"{card_str(card)} já foi selecionada em outro campo.")
        return None
    return card


tab_calc, tab_training = st.tabs(["Calculadora", "Training Mode"])

with tab_calc:
    st.caption(
        "Simulação de força bruta estatística com avaliador de mãos em bitboards "
        "e motor Monte Carlo compilado via Numba JIT (paralelo)."
    )

    st.subheader("Sua mão")
    c1, c2 = st.columns(2)
    hero_cards = []
    with c1:
        hc1 = card_picker("Carta 1", "hero1", set())
    with c2:
        hc2 = card_picker("Carta 2", "hero2", {hc1} if hc1 else set())
    if hc1:
        hero_cards.append(hc1)
    if hc2:
        hero_cards.append(hc2)

    st.subheader("Mesa (board)")
    board_labels = ["Flop 1", "Flop 2", "Flop 3", "Turn", "River"]
    board_cards = []
    cols = st.columns(5)
    exclude_so_far = set(hero_cards)
    for i, col in enumerate(cols):
        with col:
            card = card_picker(board_labels[i], f"board{i}", exclude_so_far)
        if card:
            board_cards.append(card)
            exclude_so_far.add(card)
        elif i < 5 and len(board_cards) < i:
            # Se pulou uma posição no meio, ignoramos as seguintes para manter
            # o board contíguo (flop -> turn -> river).
            pass

    st.subheader("Oponentes")
    n_opponents = st.slider("Número de oponentes", min_value=1, max_value=8, value=1)
    n_sims = st.select_slider(
        "Simulações Monte Carlo",
        options=[10_000, 25_000, 50_000, 100_000, 250_000, 500_000],
        value=100_000,
    )

    run = st.button("Calcular Win Rate", type="primary", disabled=len(hero_cards) != 2)

    if len(hero_cards) != 2:
        st.info("Selecione as 2 cartas da sua mão para habilitar o cálculo.")

    if run and len(hero_cards) == 2:
        with st.spinner(f"Rodando {n_sims:,} simulações..."):
            t0 = time.time()
            result = compute_equity(hero_cards, board_cards, n_opponents, n_sims=n_sims)
            dt = time.time() - t0

        st.success(
            f"{result['n']:,} simulações em {dt*1000:.0f} ms "
            f"(~{result['n']/dt:,.0f} simulações/segundo)"
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Equity", f"{result['equity_pct']:.2f}%")
        m2.metric("Vitória", f"{result['win_pct']:.2f}%")
        m3.metric("Empate", f"{result['tie_pct']:.2f}%")
        m4.metric("Derrota", f"{result['loss_pct']:.2f}%")

        st.bar_chart(
            {"Resultado": ["Vitória", "Empate", "Derrota"],
             "%": [result["win_pct"], result["tie_pct"], result["loss_pct"]]},
            x="Resultado", y="%", horizontal=True,
        )

        hero_str = " ".join(card_str(c) for c in hero_cards)
        board_str = " ".join(card_str(c) for c in board_cards) if board_cards else "(pré-flop)"
        st.caption(f"Mão: **{hero_str}**  |  Mesa: **{board_str}**  |  Oponentes: **{n_opponents}**")

    with st.expander("Como funciona por baixo dos panos"):
        st.markdown(
            """
- **Cartas como inteiros**: cada carta é um único `int` de 32 bits (naipe,
  rank e um número primo associado ficam codificados em bits diferentes do
  mesmo inteiro) — zero instanciação de objetos por carta.
- **Avaliador via lookup table**: a força de uma mão de 7 cartas é obtida
  testando as 21 combinações de 5, cada uma resolvida por acesso direto a
  arrays pré-computados (flush/straight) ou a um dicionário tipado indexado
  pelo produto dos primos das cartas (pares, trincas, full house, quadra).
- **Monte Carlo paralelo**: `@njit(parallel=True)` + `prange` divide as
  simulações entre os núcleos da CPU. Cada simulação embaralha um baralho
  já pré-alocado (Fisher-Yates parcial), sem alocação dinâmica no loop
  quente — evitando pausas de Garbage Collector.
- **Fórmula de equidade**: `E = (W + 0.5·T) / N`.
            """
        )

with tab_training:
    render_training_mode()