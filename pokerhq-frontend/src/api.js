import { toApiCard } from "./deck";

// Ajuste aqui se a API rodar em outra porta/host, ou defina VITE_API_BASE
// num arquivo .env na raiz do projeto.
const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

export class ApiUnreachableError extends Error {}

export async function fetchEquity({ heroCards, boardCards, nOpponents, nSims = 100000 }) {
  const body = {
    hero_cards: heroCards.map(toApiCard),
    board_cards: boardCards.map(toApiCard),
    n_opponents: nOpponents,
    n_sims: nSims,
  };

  let res;
  try {
    res = await fetch(`${API_BASE}/api/equity`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch (err) {
    throw new ApiUnreachableError(
      `Não consegui falar com a API em ${API_BASE}. Ela está rodando? (uvicorn api:app --reload --port 8000)`
    );
  }

  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || "Erro desconhecido na API.");
  }

  return res.json();
}
