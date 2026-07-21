import { useState, useEffect, useRef } from "react";

// ---- design tokens (same system as CardDeal.jsx / BlunderIcon.jsx) -----
const ink = "#14161A";
const inkSoft = "#1C1E22";
const line = "#33363C";
const cream = "#FAF9F6";
const muted = "#7A7E86";
const teal = "#2FA88E"; // win
const blue = "#5C8AC4"; // tie
const red = "#C4453D"; // loss

const mono = "'JetBrains Mono', monospace";
const serif = "'Newsreader', serif";

function Label({ children }) {
  return (
    <span
      style={{
        fontFamily: mono,
        fontSize: 10,
        letterSpacing: "0.18em",
        color: muted,
        textTransform: "uppercase",
      }}
    >
      {children}
    </span>
  );
}

// eases a value from 0 -> target over duration ms
function useCountUp(target, duration = 900, delay = 0) {
  const [value, setValue] = useState(0);
  const rafRef = useRef();

  useEffect(() => {
    let start;
    const timeoutId = setTimeout(() => {
      function tick(ts) {
        if (start === undefined) start = ts;
        const elapsed = ts - start;
        const t = Math.min(elapsed / duration, 1);
        const eased = 1 - Math.pow(1 - t, 3); // ease-out cubic
        setValue(target * eased);
        if (t < 1) rafRef.current = requestAnimationFrame(tick);
      }
      rafRef.current = requestAnimationFrame(tick);
    }, delay);
    return () => {
      clearTimeout(timeoutId);
      cancelAnimationFrame(rafRef.current);
    };
  }, [target, duration, delay]);

  return value;
}

function Segment({ pct, color, delay }) {
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const t = setTimeout(() => setWidth(pct), delay);
    return () => clearTimeout(t);
  }, [pct, delay]);

  return (
    <div
      style={{
        width: `${width}%`,
        background: color,
        transition: "width 700ms cubic-bezier(.2,.8,.2,1)",
      }}
    />
  );
}

function LegendItem({ label, color, pct, delay }) {
  const animated = useCountUp(pct, 800, delay);
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 4, flex: 1 }}>
      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
        <span style={{ width: 8, height: 8, borderRadius: 2, background: color }} />
        <Label>{label}</Label>
      </div>
      <span style={{ fontFamily: serif, fontSize: 24, fontWeight: 600, color: cream, lineHeight: 1 }}>
        {animated.toFixed(1)}
        <span style={{ fontFamily: mono, fontSize: 13, color: muted, marginLeft: 2 }}>%</span>
      </span>
    </div>
  );
}

export default function EquityBar({ win = 62.4, tie = 3.1, loss = 34.5, simulations = 50000 }) {
  return (
    <div
      style={{
        minHeight: 220,
        background: `radial-gradient(circle at 50% 0%, ${inkSoft}, ${ink} 70%)`,
        borderRadius: 16,
        padding: "26px 24px",
        display: "flex",
        flexDirection: "column",
        gap: 18,
        fontFamily: "system-ui, sans-serif",
        maxWidth: 420,
      }}
    >
      <style>{`@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,wght@0,500;0,600;1,500&family=JetBrains+Mono:wght@400;500&display=swap');`}</style>

      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
        <Label>Equity</Label>
        <span style={{ fontFamily: mono, fontSize: 10, color: muted }}>
          {simulations.toLocaleString("pt-BR")} simulações
        </span>
      </div>

      <div
        style={{
          display: "flex",
          width: "100%",
          height: 10,
          borderRadius: 5,
          overflow: "hidden",
          background: line,
        }}
      >
        <Segment pct={win} color={teal} delay={80} />
        <Segment pct={tie} color={blue} delay={260} />
        <Segment pct={loss} color={red} delay={440} />
      </div>

      <div style={{ display: "flex", gap: 20 }}>
        <LegendItem label="Win" color={teal} pct={win} delay={80} />
        <LegendItem label="Tie" color={blue} pct={tie} delay={260} />
        <LegendItem label="Loss" color={red} pct={loss} delay={440} />
      </div>

      <p style={{ fontFamily: mono, fontSize: 10, color: muted, margin: 0, lineHeight: 1.6 }}>
        E = (W + 0.5·T) / N — equity líquida:{" "}
        <span style={{ color: teal }}>{(win + tie * 0.5).toFixed(1)}%</span>
      </p>
    </div>
  );
}