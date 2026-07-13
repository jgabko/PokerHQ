"""
game_state.py — Gerenciador de Estado do Jogo

Modela o contexto de uma mão de poker (stacks, pote, posições, histórico de
ações) de forma IMUTÁVEL: cada ação aplicada retorna um novo GameState, nunca
modifica o atual. Isso permite:
  - Replay de mãos passo a passo pro usuário no modo treinador.
  - Comparar "o que teria acontecido" sem efeitos colaterais.
  - Serialização trivial (dataclasses -> dict/JSON) para persistência.

Este módulo não depende de nada além da stdlib. Não faz cálculo de equidade,
EV ou pot odds — isso é responsabilidade do math_engine.py (próximo módulo).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import Optional


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #

class Street(Enum):
    PREFLOP = auto()
    FLOP = auto()
    TURN = auto()
    RIVER = auto()

    def next_street(self) -> "Street":
        order = [Street.PREFLOP, Street.FLOP, Street.TURN, Street.RIVER]
        idx = order.index(self)
        if idx == len(order) - 1:
            raise ValueError("Não há próxima street após o RIVER.")
        return order[idx + 1]


class ActionType(Enum):
    FOLD = auto()
    CHECK = auto()
    CALL = auto()
    BET = auto()
    RAISE = auto()

    @property
    def is_voluntary_aggression(self) -> bool:
        """Ações que caracterizam o jogador como agressor na street."""
        return self in (ActionType.BET, ActionType.RAISE)


class Position(Enum):
    """Posições padrão para mesa 6-max. UTG age primeiro preflop."""
    UTG = auto()
    MP = auto()
    CO = auto()
    BTN = auto()
    SB = auto()
    BB = auto()

    @property
    def is_blind(self) -> bool:
        return self in (Position.SB, Position.BB)


# --------------------------------------------------------------------------- #
# Estruturas de dados
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Action:
    """Uma ação única de um jogador em uma street."""
    player: str
    action_type: ActionType
    street: Street
    amount: float = 0.0  # total apostado NESSA ação (não incremental sobre o pote)

    def __post_init__(self) -> None:
        if self.action_type in (ActionType.BET, ActionType.RAISE, ActionType.CALL):
            if self.amount < 0:
                raise ValueError(f"Valor de ação não pode ser negativo: {self.amount}")
        if self.action_type in (ActionType.FOLD, ActionType.CHECK) and self.amount != 0:
            raise ValueError(f"{self.action_type} não deve carregar valor (amount={self.amount}).")


@dataclass(frozen=True)
class PlayerState:
    """Estado de um jogador na mesa."""
    name: str
    position: Position
    stack: float           # stack efetivo restante (já descontado o que apostou)
    is_hero: bool = False
    is_in_hand: bool = True  # False se já deu fold

    def with_stack(self, new_stack: float) -> "PlayerState":
        return replace(self, stack=new_stack)

    def folded(self) -> "PlayerState":
        return replace(self, is_in_hand=False)


@dataclass(frozen=True)
class GameState:
    """
    Snapshot imutável de uma mão em andamento.

    `actions` guarda o histórico COMPLETO da mão (todas as streets), na ordem
    em que ocorreram. Isso é o que permite reconstruir "aposta da street atual"
    sem precisar de um campo separado que possa dessincronizar.
    """
    players: tuple[PlayerState, ...]
    pot: float
    street: Street
    actions: tuple[Action, ...] = field(default_factory=tuple)
    preflop_aggressor: Optional[str] = None  # nome do jogador que fez o último raise preflop
    hero_name: str = "hero"

    # ---------------------- construção / transição de estado ---------------------- #

    def apply_action(self, action: Action) -> "GameState":
        """
        Retorna um NOVO GameState com a ação aplicada. Não modifica self.
        """
        if action.street != self.street:
            raise ValueError(
                f"Ação na street {action.street} não corresponde à street atual {self.street}."
            )

        player = self._get_player(action.player)
        if not player.is_in_hand:
            raise ValueError(f"Jogador {action.player} já deu fold nesta mão.")

        new_pot = self.pot
        new_players = list(self.players)
        idx = self._player_index(action.player)

        if action.action_type == ActionType.FOLD:
            new_players[idx] = player.folded()
        elif action.action_type in (ActionType.CALL, ActionType.BET, ActionType.RAISE):
            if action.amount > player.stack:
                raise ValueError(
                    f"{action.player} não tem stack suficiente "
                    f"(tentou {action.amount}, tem {player.stack})."
                )
            new_players[idx] = player.with_stack(player.stack - action.amount)
            new_pot += action.amount
        # CHECK não altera pote nem stack

        new_preflop_aggressor = self.preflop_aggressor
        if self.street == Street.PREFLOP and action.action_type.is_voluntary_aggression:
            new_preflop_aggressor = action.player

        return replace(
            self,
            players=tuple(new_players),
            pot=new_pot,
            actions=self.actions + (action,),
            preflop_aggressor=new_preflop_aggressor,
        )

    def advance_street(self) -> "GameState":
        """Avança para a próxima street, mantendo pote/stacks/histórico intactos."""
        return replace(self, street=self.street.next_street())

    # ---------------------------- consultas / propriedades ---------------------------- #

    def _get_player(self, name: str) -> PlayerState:
        for p in self.players:
            if p.name == name:
                return p
        raise KeyError(f"Jogador '{name}' não encontrado no GameState.")

    def _player_index(self, name: str) -> int:
        for i, p in enumerate(self.players):
            if p.name == name:
                return i
        raise KeyError(f"Jogador '{name}' não encontrado no GameState.")

    @property
    def hero(self) -> PlayerState:
        return self._get_player(self.hero_name)

    @property
    def players_in_hand(self) -> tuple[PlayerState, ...]:
        return tuple(p for p in self.players if p.is_in_hand)

    @property
    def effective_stack(self) -> float:
        """Menor stack entre os jogadores ainda na mão (o que realmente pode ser jogado)."""
        in_hand = self.players_in_hand
        if not in_hand:
            raise ValueError("Nenhum jogador ativo na mão.")
        return min(p.stack for p in in_hand)

    @property
    def spr(self) -> float:
        """Stack-to-Pot Ratio: effective_stack / pot atual."""
        if self.pot == 0:
            raise ValueError("SPR indefinido com pote zerado.")
        return self.effective_stack / self.pot

    @property
    def current_street_actions(self) -> tuple[Action, ...]:
        return tuple(a for a in self.actions if a.street == self.street)

    @property
    def amount_to_call(self) -> float:
        """
        Valor que o hero precisa pagar para igualar a maior aposta da street atual.
        Assume que `amount` em cada Action é o total apostado NESSA ação (não
        cumulativo) — soma-se as ações de cada jogador na street pra saber o total.
        """
        totals: dict[str, float] = {}
        for a in self.current_street_actions:
            if a.action_type in (ActionType.CALL, ActionType.BET, ActionType.RAISE):
                totals[a.player] = totals.get(a.player, 0.0) + a.amount

        if not totals:
            return 0.0

        max_committed = max(totals.values())
        hero_committed = totals.get(self.hero_name, 0.0)
        return max(0.0, max_committed - hero_committed)

    @property
    def is_hero_in_position(self) -> bool:
        """
        IP (in position) = hero age por último na street atual, ou seja, é o
        jogador mais próximo do botão entre os que seguem na mão.
        Simplificação por ordem de Position enum (UTG->BB); ajuste se usar
        mesas com mais assentos ou ordem dinâmica pós-flop.
        """
        order = [Position.SB, Position.BB, Position.UTG, Position.MP, Position.CO, Position.BTN]
        in_hand_positions = [p.position for p in self.players_in_hand]
        if self.hero.position not in in_hand_positions:
            return False
        # O jogador que age por último é o de posição mais tardia na ordem pós-flop
        # (SB e BB agem primeiro pós-flop; BTN por último)
        postflop_order = [Position.SB, Position.BB, Position.UTG, Position.MP, Position.CO, Position.BTN]
        last_position = max(in_hand_positions, key=lambda pos: postflop_order.index(pos))
        return self.hero.position == last_position

    @property
    def is_preflop_aggressor(self) -> bool:
        return self.preflop_aggressor == self.hero_name


# --------------------------------------------------------------------------- #
# Auto-teste rápido (python3 game_state.py)
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    players = (
        PlayerState(name="hero", position=Position.BTN, stack=100.0, is_hero=True),
        PlayerState(name="villain", position=Position.BB, stack=100.0),
    )
    state = GameState(players=players, pot=1.5, street=Street.PREFLOP, hero_name="hero")

    # Preflop: hero dá raise, villain paga
    state = state.apply_action(Action("hero", ActionType.RAISE, Street.PREFLOP, amount=3.0))
    state = state.apply_action(Action("villain", ActionType.CALL, Street.PREFLOP, amount=3.0))
    assert state.pot == 1.5 + 3.0 + 3.0
    assert state.preflop_aggressor == "hero"
    assert state.is_preflop_aggressor is True
    assert state.hero.stack == 97.0

    # Avança pro flop
    state = state.advance_street()
    assert state.street == Street.FLOP
    assert state.current_street_actions == ()

    # Flop: villain (fora de posição) dá check, hero aposta
    state = state.apply_action(Action("villain", ActionType.CHECK, Street.FLOP))
    state = state.apply_action(Action("hero", ActionType.BET, Street.FLOP, amount=4.0))

    assert state.effective_stack == min(state.hero.stack, state._get_player("villain").stack)
    assert round(state.spr, 4) == round(state.effective_stack / state.pot, 4)
    assert state.is_hero_in_position is True  # BTN age por último pós-flop
    assert state.amount_to_call == 0.0  # é o próprio hero quem apostou por último

    print("Todos os testes passaram.")
    print(f"Pote final: {state.pot}")
    print(f"SPR: {state.spr:.2f}")
    print(f"Hero IP: {state.is_hero_in_position}")
    print(f"Hero foi agressor preflop: {state.is_preflop_aggressor}")