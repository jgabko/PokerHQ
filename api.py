"""
Camada de API — expõe o motor Monte Carlo (montecarlo.py / cards.py) pro
front end React via HTTP/JSON.

Como rodar:
    pip install fastapi "uvicorn[standard]"
    uvicorn api:app --reload --port 8000

Coloque este arquivo na raiz do projeto, junto com cards.py, evaluator.py
e montecarlo.py (ele importa diretamente desses módulos).
"""

from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator

from cards import RANKS, SUITS, parse_card, card_str, full_deck
from montecarlo import compute_equity

app = FastAPI(title="PokerHQ Equity API")

# Em dev, libera o front (Vite costuma rodar em localhost:5173).
# Em produção, troque "*" pela origem real do front.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _validate_card_str(s: str) -> str:
    if len(s) != 2 or s[0].upper() not in RANKS or s[1].lower() not in SUITS:
        raise ValueError(
            f"Carta inválida: '{s}'. Use rank em {list(RANKS)} + naipe em {list(SUITS)} (ex: 'As', 'Td')."
        )
    return s


class EquityRequest(BaseModel):
    hero_cards: List[str]          # ex: ["As", "Ks"]
    board_cards: List[str] = []    # 0, 3, 4 ou 5 cartas
    n_opponents: int = 1
    n_sims: int = 100_000

    @field_validator("hero_cards")
    @classmethod
    def hero_must_have_two(cls, v):
        if len(v) != 2:
            raise ValueError("hero_cards precisa ter exatamente 2 cartas.")
        return [_validate_card_str(c) for c in v]

    @field_validator("board_cards")
    @classmethod
    def board_length_ok(cls, v):
        if len(v) not in (0, 3, 4, 5):
            raise ValueError("board_cards precisa ter 0, 3, 4 ou 5 cartas.")
        return [_validate_card_str(c) for c in v]

    @field_validator("n_opponents")
    @classmethod
    def opp_range(cls, v):
        if not (1 <= v <= 8):
            raise ValueError("n_opponents precisa estar entre 1 e 8.")
        return v

    @field_validator("n_sims")
    @classmethod
    def sims_range(cls, v):
        if not (1_000 <= v <= 500_000):
            raise ValueError("n_sims precisa estar entre 1.000 e 500.000.")
        return v


class EquityResponse(BaseModel):
    wins: int
    ties: int
    losses: int
    n: int
    win_pct: float
    tie_pct: float
    loss_pct: float
    equity_pct: float
    hero_cards: List[str]
    board_cards: List[str]
    n_opponents: int


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/deck")
def deck():
    """Baralho completo, como strings (pro front montar o seletor de cartas)."""
    return {"cards": [card_str(c) for c in full_deck()]}


@app.post("/api/equity", response_model=EquityResponse)
def equity(req: EquityRequest):
    try:
        hero_ints = [parse_card(c) for c in req.hero_cards]
        board_ints = [parse_card(c) for c in req.board_cards]
    except (ValueError, IndexError) as e:
        raise HTTPException(status_code=400, detail=str(e))

    all_cards = hero_ints + board_ints
    if len(set(all_cards)) != len(all_cards):
        raise HTTPException(status_code=400, detail="Cartas repetidas entre mão e mesa.")

    result = compute_equity(hero_ints, board_ints, req.n_opponents, n_sims=req.n_sims)

    return EquityResponse(
        **result,
        hero_cards=req.hero_cards,
        board_cards=req.board_cards,
        n_opponents=req.n_opponents,
    )