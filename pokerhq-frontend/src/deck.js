// UI-side card model: { rank: "A".."10".."2", suit: "♠"|"♥"|"♦"|"♣" }
// API-side (cards.py) card model: string like "As", "Td", using RANKS="23456789TJQKA", SUITS="shdc"

export const RANKS = ["A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3", "2"];
export const SUITS = [
  { sym: "♠", apiSuit: "s" },
  { sym: "♥", apiSuit: "h" },
  { sym: "♦", apiSuit: "d" },
  { sym: "♣", apiSuit: "c" },
];

const RANK_TO_API = { 10: "T" }; // todo mais ranks são idênticos (A,K,Q,J,9..2)

export function freshDeck() {
  const deck = [];
  for (const r of RANKS) for (const s of SUITS) deck.push({ rank: r, suit: s.sym });
  for (let i = deck.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [deck[i], deck[j]] = [deck[j], deck[i]];
  }
  return deck;
}

export function isRedSuit(suit) {
  return suit === "♥" || suit === "♦";
}

// { rank: "10", suit: "♠" } -> "Ts"  (formato esperado por cards.parse_card)
export function toApiCard({ rank, suit }) {
  const rankChar = RANK_TO_API[rank] ?? rank;
  const suitChar = SUITS.find((s) => s.sym === suit)?.apiSuit;
  return `${rankChar}${suitChar}`;
}
