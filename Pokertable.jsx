import { useState, useEffect, useRef } from "react";
import { Minus, Plus, TriangleAlert } from "lucide-react";

// ---- design tokens (same system as previous steps) ---------------------
const ink = "#14161A";
const inkSoft = "#1C1E22";
const line = "#33363C";
const cream = "#FAF9F6";
const muted = "#7A7E86";
const teal = "#2FA88E";
const blue = "#5C8AC4";
const red = "#C4453D";
const amber = "#E0863C";

const mono = "'JetBrains Mono', monospace";
const serif = "'Newsreader', serif";

const RANKS = ["A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3", "2"];
const SUITS = [
  { sym: "♠", color: cream },
  { sym: "♥", color: red },
  { sym: "♦", color: red },
  { sym: "♣", color: cream },
];
function freshDeck() {
  const d = [];
  for (const r of RANKS) for (const s of SUITS) d.push({ rank: r, suit: s.sym, color: "#1C1E22" });
  for (let i = d.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [d[i], d[j]] = [d[j], d[i]];
  }
  return d;
}

function Label({ children }) {
  return (
    <span style={{ fontFamily: mono, fontSize: 10, letterSpacing: "0.18em", color: muted, textTransform: "uppercase" }}>
      {children}
    </span>
  );
}

function useCountUp(target, duration = 800) {
  const [value, setValue] = useState(0);
  const rafRef = useRef();
  useEffect(() => {
    let start;
    function tick(ts) {
      if (start === undefined) start = ts;
      const t = Math.min((ts - start) / duration, 1);
      setValue(target * (1 - Math.pow(1 - t, 3)));
      if (t < 1) rafRef.current = requestAnimationFrame(tick);
    }
    rafRef.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafRef.current);
  }, [target, duration]);
  return value;
}

function MiniCard({ rank, suit, visible, delay = 0 }) {
  const [shown, setShown] = useState(false);
  useEffect(() => {
    const t = setTimeout(() => setShown(visible), delay);
    return () => clearTimeout(t);
  }, [visible, delay]);
  return (
    <div
      style={{
        width: 34,
        height: 47,
        background: cream,
        borderRadius: 5,
        border: "1px solid #EDEAE2",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        fontFamily: serif,
        fontWeight: 600,
        fontSize: 12,
        color: suit === "♥" || suit === "♦" ? red : "#1C1E22",
        opacity: shown ? 1 : 0,
        transform: shown ? "translateY(0) scale(1)" : "translateY(-10px) scale(0.85)",
        transition: "all 380ms cubic-bezier(.2,.8,.25,1)",
        boxShadow: "0 4px 10px rgba(0,0,0,0.3)",
      }}
    >
      {rank}
      {suit}
    </div>
  );
}

function Seat({ x, y, name, stack, active }) {
  return (
    <div style={{ position: "absolute", left: x, top: y, transform: "translate(-50%,-50%)", display: "flex", flexDirection: "column", alignItems: "center", gap: 4 }}>
      <div
        style={{
          width: 34,
          height: 34,
          borderRadius: "50%",
          border: `1px solid ${active ? teal : line}`,
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          fontFamily: mono,
          fontSize: 11,
          color: active ? teal : muted,
          background: inkSoft,
        }}
      >
        {name}
      </div>
      <span style={{ fontFamily: mono, fontSize: 9, color: muted }}>{stack}bb</span>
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

function BlunderRow({ street, action, evLossBB }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 10, padding: "8px 10px", border: `1px solid ${amber}`, borderRadius: 8, background: inkSoft }}>
      <TriangleAlert size={13} color={amber} strokeWidth={2.2} />
      <span style={{ fontFamily: serif, fontSize: 13, color: cream, fontWeight: 600 }}>{street}</span>
      <span style={{ fontFamily: mono, fontSize: 10.5, color: muted, flex: 1 }}>{action}</span>
      <span style={{ fontFamily: mono, fontSize: 10.5, color: amber }}>{evLossBB} BB</span>
    </div>
  );
}

function PlainRow({ street, action }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 10, padding: "8px 10px" }}>
      <span style={{ width: 5, height: 5, borderRadius: "50%", background: line }} />
      <span style={{ fontFamily: serif, fontSize: 13, color: cream, fontWeight: 600 }}>{street}</span>
      <span style={{ fontFamily: mono, fontSize: 10.5, color: muted }}>{action}</span>
    </div>
  );
}

export default function PokerTable() {
  const [opponents, setOpponents] = useState(3);
  const [deck] = useState(() => freshDeck());
  const pot = useCountUp(38.5, 900);
  const win = 58.2,
    tie = 2.4,
    loss = 39.4;

  const hole = deck.slice(0, 2);
  const board = deck.slice(2, 7);
  const cx = 220,
    cy = 118,
    rx = 190,
    ry = 78;
  const seats = seatPositions(opponents, cx, cy, rx, ry);

  return (
    <div
      style={{
        background: `radial-gradient(circle at 50% 0%, ${inkSoft}, ${ink} 70%)`,
        borderRadius: 16,
        padding: "22px 18px 28px",
        display: "flex",
        flexDirection: "column",
        gap: 18,
        fontFamily: "system-ui, sans-serif",
        maxWidth: 460,
      }}
    >
      <style>{`@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,wght@0,500;0,600;1,500&family=JetBrains+Mono:wght@400;500&display=swap');`}</style>

      {/* header */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <span style={{ fontFamily: serif, fontSize: 16, fontWeight: 600, color: cream }}>PokerHQ</span>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <Label>Oponentes</Label>
          <div style={{ display: "flex", alignItems: "center", gap: 6, border: `1px solid ${line}`, borderRadius: 999, padding: "3px 6px" }}>
            <button onClick={() => setOpponents((n) => Math.max(1, n - 1))} style={{ background: "transparent", border: "none", color: muted, cursor: "pointer", display: "flex" }}>
              <Minus size={12} />
            </button>
            <span style={{ fontFamily: mono, fontSize: 12, color: cream, width: 14, textAlign: "center" }}>{opponents}</span>
            <button onClick={() => setOpponents((n) => Math.min(8, n + 1))} style={{ background: "transparent", border: "none", color: muted, cursor: "pointer", display: "flex" }}>
              <Plus size={12} />
            </button>
          </div>
        </div>
      </div>

      {/* table */}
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
          <Seat key={i} x={s.x} y={s.y} name={`P${i + 1}`} stack={40 + i * 6} active={i === 0} />
        ))}

        {/* pot */}
        <div style={{ position: "absolute", left: cx, top: cy - 34, transform: "translate(-50%,-50%)", textAlign: "center" }}>
          <Label>Pot</Label>
          <div style={{ fontFamily: mono, fontSize: 15, color: cream }}>{pot.toFixed(1)} bb</div>
        </div>

        {/* board */}
        <div style={{ position: "absolute", left: cx, top: cy + 16, transform: "translate(-50%,-50%)", display: "flex", gap: 6 }}>
          {board.map((c, i) => (
            <MiniCard key={i} {...c} visible delay={i * 90} />
          ))}
        </div>

        {/* hero hand */}
        <div style={{ position: "absolute", left: cx, top: cy + ry + 30, transform: "translate(-50%,-50%)", display: "flex", gap: 6 }}>
          {hole.map((c, i) => (
            <MiniCard key={i} {...c} visible delay={i * 90 + 300} />
          ))}
        </div>
      </div>

      {/* equity */}
      <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
        <div style={{ display: "flex", width: "100%", height: 8, borderRadius: 4, overflow: "hidden", background: line }}>
          <div style={{ width: `${win}%`, background: teal }} />
          <div style={{ width: `${tie}%`, background: blue }} />
          <div style={{ width: `${loss}%`, background: red }} />
        </div>
        <div style={{ display: "flex", gap: 16, fontFamily: mono, fontSize: 11 }}>
          <span style={{ color: teal }}>Win {win}%</span>
          <span style={{ color: blue }}>Tie {tie}%</span>
          <span style={{ color: red }}>Loss {loss}%</span>
        </div>
      </div>

      {/* history */}
      <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
        <Label>Histórico</Label>
        <PlainRow street="Pré-flop" action="raise 2.5bb" />
        <PlainRow street="Flop" action="bet 4bb" />
        <BlunderRow street="Turn" action="call 12bb" evLossBB={2.4} />
        <PlainRow street="River" action="check" />
      </div>
    </div>
  );
}