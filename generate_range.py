"""
generate_ranges.py — Gera as tabelas RFI (Raise First In) por posição.

As 169 mãos iniciais são pontuadas pela fórmula de Chen (heurística clássica
de força de mão preflop) e ordenadas por força. Para cada posição, seleciona-
se as mãos mais fortes até atingir a porcentagem-alvo de COMBOS (não de mãos
distintas — um par tem 6 combos, uma suited 4, uma offsuit 12, total 1326).

IMPORTANTE: Isso é um baseline heurístico, não saída de solver GTO real.
Serve pra ter o pipeline (JSON -> gto_agent.py) funcionando; os números de
`TARGET_OPEN_PCT` podem/devem ser recalibrados depois com ranges de solver.

BB não gera RFI (nunca é o primeiro a abrir voluntariamente) — fica para o
módulo de defend/isolate futuro.
"""

import json
import os

RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"]
RANK_ORDER = {r: i for i, r in enumerate(RANKS)}  # 2=0 ... A=12

# Porcentagem-alvo de COMBOS abertos por posição (baseline aproximado, 100bb 6-max)
TARGET_OPEN_PCT = {
    "utg": 0.15,
    "mp": 0.17,
    "co": 0.25,
    "btn": 0.45,
    "sb": 0.35,
}

# Largura da "zona de mistura" na borda do range (fração do range total onde
# a frequência cai linearmente de 1.0 até ~0.15, simulando estratégia mista
# perto do ponto de corte, como acontece em ranges GTO reais).
MIX_ZONE_FRACTION = 0.12


def chen_score(rank1: str, rank2: str, suited: bool) -> float:
    """Pontuação de força de mão pela fórmula de Chen."""

    def card_value(r: str) -> float:
        if r == "A":
            return 10.0
        if r == "K":
            return 8.0
        if r == "Q":
            return 7.0
        if r == "J":
            return 6.0
        return RANK_ORDER[r] / 2.0 + 1.0  # T=5.0, 9=4.5, ..., 2=1.0

    is_pair = rank1 == rank2
    v1, v2 = card_value(rank1), card_value(rank2)
    high, low = max(v1, v2), min(v1, v2)

    score = high * 2.0 if is_pair else high
    if is_pair:
        score = max(score, 5.0)

    if suited and not is_pair:
        score += 2.0

    if not is_pair:
        gap = abs(RANK_ORDER[rank1] - RANK_ORDER[rank2]) - 1
        if gap == 1:
            score -= 1.0
        elif gap == 2:
            score -= 2.0
        elif gap == 3:
            score -= 4.0
        elif gap >= 4:
            score -= 5.0
        # bônus de conectividade: gap pequeno e carta alta abaixo de Q
        if gap <= 1 and high < 7.0:
            score += 1.0

    return score


def all_hands() -> list[tuple[str, int, float]]:
    """Retorna [(nome_da_mao, n_combos, chen_score), ...] para as 169 mãos."""
    hands = []
    for i, r1 in enumerate(RANKS):
        for r2 in RANKS[i:]:
            if r1 == r2:
                name = f"{r1}{r2}"
                hands.append((name, 6, chen_score(r1, r2, suited=False)))
            else:
                # convenção: carta mais alta primeiro no nome (ex: "AKs", não "KAs")
                hi, lo = (r2, r1) if RANK_ORDER[r2] > RANK_ORDER[r1] else (r1, r2)
                suited_name = f"{hi}{lo}s"
                offsuit_name = f"{hi}{lo}o"
                hands.append((suited_name, 4, chen_score(hi, lo, suited=True)))
                hands.append((offsuit_name, 12, chen_score(hi, lo, suited=False)))
    return hands


def build_range(hands_sorted: list[tuple[str, int, float]], target_pct: float) -> dict[str, float]:
    """
    Percorre as mãos da mais forte pra mais fraca, somando combos, até atingir
    target_pct do total de 1326. Mãos dentro da zona de mistura recebem peso
    fracionário decrescente; o restante fica de fora (peso 0, omitido do JSON).
    """
    total_combos = sum(c for _, c, _ in hands_sorted)
    target_combos = target_pct * total_combos
    mix_zone_combos = MIX_ZONE_FRACTION * target_combos

    range_out: dict[str, float] = {}
    cumulative = 0.0
    for name, n_combos, _score in hands_sorted:
        start = cumulative
        end = cumulative + n_combos
        cumulative = end

        if end <= target_combos - mix_zone_combos:
            weight = 1.0
        elif start >= target_combos:
            weight = 0.0
        else:
            # dentro da zona de mistura: interpola de 1.0 até 0.15
            zone_start = target_combos - mix_zone_combos
            progress = (start - zone_start) / mix_zone_combos if mix_zone_combos > 0 else 1.0
            progress = min(max(progress, 0.0), 1.0)
            weight = round(1.0 - 0.85 * progress, 2)

        if weight > 0.0:
            range_out[name] = weight

    return range_out


def main() -> None:
    hands = all_hands()
    hands_sorted = sorted(hands, key=lambda h: h[2], reverse=True)

    out_dir = os.path.join(os.path.dirname(__file__), "data", "ranges")
    os.makedirs(out_dir, exist_ok=True)

    for position, pct in TARGET_OPEN_PCT.items():
        range_table = build_range(hands_sorted, pct)
        path = os.path.join(out_dir, f"rfi_{position}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(range_table, f, indent=2, ensure_ascii=False)

        combos_selected = sum(
            next(c for n, c, _ in hands_sorted if n == hand) * weight
            for hand, weight in range_table.items()
        )
        total_combos = sum(c for _, c, _ in hands_sorted)
        print(
            f"{position.upper():4s} -> {len(range_table):3d} mãos, "
            f"{combos_selected:6.1f}/{total_combos} combos "
            f"({100 * combos_selected / total_combos:.1f}%, alvo {100 * pct:.1f}%)"
        )


if __name__ == "__main__":
    main()