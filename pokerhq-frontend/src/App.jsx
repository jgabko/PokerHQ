import { useState } from "react";
import { Minus, Plus, TriangleAlert, RotateCcw, Calculator } from "lucide-react";
import Card from "./components/Card";
import EquityBar from "./components/EquityBar";
import { freshDeck } from "./deck";
import { fetchEquity, ApiUnreachableError } from "./api";
import { ink, inkSoft, line, cream, muted, amber, mono, serif, FONT_IMPORT } from "./theme";

function Label({ children }) {
  return (
    <span style={{ fontFamily: mono, fontSize: 10, letterSpacing: "0.18em", color: muted, textTransform: "uppercase" }}>
      {children}
    </span>
  );
}

function Seat({ x, y, name, active }) {
  return (
    <div style={{ position: "absolute", left: x, top: y, transform: "translate(-50%,-50%)", display: "flex", flexDirection: "column", alignItems: "center", gap: 4 }}>
      <div
        style={{
          width: 34,
          height: 34,
          borderRadius: "50%",
          border: `1px solid ${active ? "#2FA88E" : line}`,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          fontFamily: mono,
          fontSize: 11,
          color: active ? "#2FA88E" : muted,
          background: inkSoft,
        }}
      >
        {name}
      </div>
    </div>
  );
}

function seatPositions(n, cx, cy, rx, ry) {
  if (n <= 0) return [];
  if (n === 1) return [{ x: cx, y: cy - ry }];
  const start = -170;
  const end = -10;
  return Array.from({ length: n }, (_, i) => {
    const deg = start + (i * (end - start)) / (n - 1);
    const rad = (deg * Math.PI) / 180;
    return { x: cx + rx * Math.cos(rad), y: cy + ry * Math.sin(rad) };
  });
}

export default function App() {
  const [deck, setDeck] = useState(() => freshDeck());
  const [dealTrigger, setDealTrigger] = useState(0);
  const [opponents, setOpponents] = useState(3);

  const [equity, setEquity] = useState(null); // { win_pct, tie_pct, loss_pct, n }
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [resetKey, setResetKey] = useState(0);

  const hole = deck.slice(0, 2);
  const board = deck.slice(2, 7);
  const cx = 220, cy = 118, rx = 190, ry = 78;
  const seats = seatPositions(opponents, cx, cy, rx, ry);

  function redeal() {
    setDeck(freshDeck());
    setDealTrigger((n) => n + 1);
    setEquity(null);
    setError(null);
  }

  async function calcular() {
    setLoading(true);
    setError(null);
    try {
      const result = await fetchEquity({
        heroCards: hole,
        boardCards: board, // manda o board completo (5 cartas) já revelado
        nOpponents: opponents,
        nSims: 100000,
      });
      setEquity(result);
      setResetKey((k) => k + 1);
    } catch (err) {
      setError(err instanceof ApiUnreachableError ? err.message : `Erro: ${err.message}`);
      setEquity(null);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div style={{ minHeight: "100vh", display: "flex", alignItems: "center", justifyContent: "center", background: "#0B0C0E" }}>
      <div
        style={{
          background: `radial-gradient(circle at 50% 0%, ${inkSoft}, ${ink} 70%)`,
          borderRadius: 16,
          padding: "22px 18px 28px",
          display: "flex",
          flexDirection: "column",
          gap: 18,
          fontFamily: "system-ui, sans-serif",
          width: 460,
        }}
      >
        <style>{FONT_IMPORT}</style>

        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <span style={{ fontFamily: serif, fontSize: 16, fontWeight: 600, color: cream }}>PokerHQ</span>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <Label>Oponentes</Label>
            <div style={{ display: "flex", alignItems: "center", gap: 6, border: `1px solid ${line}`, borderRadius: 999, padding: "3px 6px" }}>
              <button onClick={() => setOpponents((n) => Math.max(1, n - 1))} style={btnReset}>
                <Minus size={12} />
              </button>
              <span style={{ fontFamily: mono, fontSize: 12, color: cream, width: 14, textAlign: "center" }}>{opponents}</span>
              <button onClick={() => setOpponents((n) => Math.min(8, n + 1))} style={btnReset}>
                <Plus size={12} />
              </button>
            </div>
          </div>
        </div>

        <div style={{ position: "relative", height: 240 }}>
          <div
            style={{
              position: "absolute",
              left: cx - rx,
              top: cy - ry,
              width: rx * 2,
              height: ry * 2,
              borderRadius: "50%",
              border: `1px solid ${line}`,
              background: "radial-gradient(circle at 50% 40%, #1A1D22, #121317)",
            }}
          />
          {seats.map((s, i) => (
            <Seat key={i} x={s.x} y={s.y} name={`P${i + 1}`} active={i === 0} />
          ))}

          <div style={{ position: "absolute", left: cx, top: cy + 16, transform: "translate(-50%,-50%)", display: "flex", gap: 6 }}>
            {board.map((c, i) => (
              <Card key={i} rank={c.rank} suit={c.suit} index={i} dealTrigger={dealTrigger} size="small" />
            ))}
          </div>

          <div style={{ position: "absolute", left: cx, top: cy + ry + 30, transform: "translate(-50%,-50%)", display: "flex", gap: 6 }}>
            {hole.map((c, i) => (
              <Card key={i} rank={c.rank} suit={c.suit} index={i + 5} dealTrigger={dealTrigger} />
            ))}
          </div>
        </div>

        <EquityBar
          win={equity?.win_pct ?? 0}
          tie={equity?.tie_pct ?? 0}
          loss={equity?.loss_pct ?? 0}
          simulations={equity?.n ?? 0}
          loading={loading}
          error={error}
          resetKey={resetKey}
        />

        <div style={{ display: "flex", gap: 10 }}>
          <button onClick={redeal} style={{ ...pillBtn, flex: 1 }}>
            <RotateCcw size={13} /> Nova mão
          </button>
          <button onClick={calcular} disabled={loading} style={{ ...pillBtn, flex: 1, borderColor: "#2FA88E", color: "#2FA88E", opacity: loading ? 0.6 : 1 }}>
            <Calculator size={13} /> {loading ? "Calculando..." : "Calcular equity real"}
          </button>
        </div>

        {!equity && !error && !loading && (
          <p style={{ display: "flex", gap: 6, alignItems: "flex-start", fontFamily: mono, fontSize: 10.5, color: muted, margin: 0, lineHeight: 1.5 }}>
            <TriangleAlert size={13} color={amber} style={{ flexShrink: 0, marginTop: 1 }} />
            Cartas acima são só visuais até você clicar em "Calcular equity real" — aí a chamada vai pra API
            (montecarlo.py) de verdade.
          </p>
        )}
      </div>
    </div>
  );
}

const btnReset = { background: "transparent", border: "none", color: "#7A7E86", cursor: "pointer", display: "flex" };
const pillBtn = {
  display: "flex",
  alignItems: "center",
  justifyContent: "center",
  gap: 8,
  background: "transparent",
  border: "1px solid #33363C",
  color: "#FAF9F6",
  borderRadius: 999,
  padding: "8px 14px",
  fontFamily: "'JetBrains Mono', monospace",
  fontSize: 11,
  letterSpacing: "0.06em",
  textTransform: "uppercase",
  cursor: "pointer",
};
