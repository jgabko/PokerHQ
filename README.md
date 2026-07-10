# Motor de Equidade Monte Carlo — Texas Hold'em

Motor de simulação para cálculo de win rate em tempo real, usando o
Método de Monte Carlo com avaliador de mãos em bitboards e paralelismo
via Numba JIT.

## Estrutura

| Arquivo | Responsabilidade |
|---|---|
| `cards.py` | Codificação de cartas como inteiros de 32 bits (esquema Cactus Kev) e geração das lookup tables de avaliação (por enumeração dos padrões de rank, não força bruta sobre 2,6M mãos). |
| `evaluator.py` | Avaliador de 5 e 7 cartas compilado com `@njit`, usando as lookup tables. |
| `montecarlo.py` | Loop de simulação `@njit(parallel=True)` (via `prange`), com arrays pré-alocados — sem alocação dinâmica dentro do loop quente. |
| `app.py` | Dashboard Streamlit: seleção de mão/mesa, número de oponentes, gráfico de Win/Tie/Loss. |

## Rodando

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Testes rápidos (sanity checks contra valores conhecidos)

```bash
python3 evaluator.py     # valida a ordenação de força de todas as categorias de mão
python3 montecarlo.py    # AKs vs mão aleatória pré-flop -> ~67% equity (valor de referência)
```

Outros benchmarks conferidos manualmente:
- AA vs mão aleatória, pré-flop → ~85% equity (valor de referência ≈ 85,2%)

## Decisões de performance (o "porquê" de cada escolha)

1. **Sem classes por carta**: cada carta é um `int64` só. Nenhuma instanciação
   de objeto acontece dentro do loop de simulação.
2. **Avaliação por produto de primos**: ranks 2..A recebem primos únicos
   (2,3,5,...,41). Como a fatoração em primos é única, o produto das 5 cartas
   de uma mão identifica univocamente qualquer combinação com ranks repetidos
   (par, trinca, full house, quadra) — usado como chave de um dicionário
   tipado (`numba.typed.Dict[int64,int64]`) para lookup O(1).
3. **Straights e flushes via bits de rank**: cada carta liga um bit único
   (entre 13) na posição do seu rank. O OR das 5 cartas gera um padrão de
   13 bits usado como índice direto em um array denso (`numpy` de tamanho
   8192) — acesso ainda mais rápido que dict, e cache-friendly.
4. **Geração eficiente das tabelas**: em vez de enumerar as 2.598.960 mãos
   de 5 cartas por força bruta, enumeramos diretamente os *padrões* de cada
   categoria (ex.: quadra = 13 ranks × 12 kickers = 156 combinações), o que
   gera as mesmas ~7462 classes de força de mão com poucos milhares de
   iterações.
5. **Monte Carlo embarrassingly parallel**: `@njit(parallel=True)` distribui
   as simulações entre os núcleos da CPU via `prange`. Cada iteração
   embaralha (Fisher-Yates parcial) uma cópia local do baralho restante —
   sem locks, sem estado compartilhado mutável entre threads.
6. **Zero alocação no loop quente**: arrays de tamanho fixo (`np.empty`)
   são usados a cada iteração ao invés de listas Python dinâmicas, evitando
   pausas do Garbage Collector durante a simulação.

## Fórmula de equidade

```
E = (W + 0.5 · T) / N
```

onde `W` = vitórias, `T` = empates, `N` = total de simulações.
