import { useState, useEffect, useRef } from "react";
import { cream, muted, line, teal, blue, red, amber, mono, serif } from "../theme";

function Label({ children }) {
  return (
    <span style={{ fontFamily: mono, fontSize: 10, letterSpacing: "0.18em", color: muted, textTransform: "uppercase" }}>
      {children}
    </span>
  );
}

function useCountUp(target, duration = 800, resetKey) {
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
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [target, duration, resetKey]);
  return value;
}

function Segment({ pct, color, delay }) {
  const [width, setWidth] = useState(0);
  useEffect(() => {
    setWidth(0);
    const t = setTimeout(() => setWidth(pct), delay);
    return () => clearTimeout(t);
  }, [pct, delay]);
  return <div style={{ width: `${width}%`, background: color, transition: "width 700ms cubic-bezier(.2,.8,.2,1)" }} />;
}

function LegendItem({ label, color, pct, delay, resetKey }) {
  const animated = useCountUp(pct, 800, `${resetKey}-${delay}`);
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 4, flex: 1 }}>
      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
        <span style={{ width: 8, height: 8, borderRadius: 2, background: color }} />
        <Label>{label}</Label>
      </div>
      <span style={{ fontFamily: serif, fontSize: 22, fontWeight: 600, color: cream, lineHeight: 1 }}>
        {animated.toFixed(1)}
        <span style={{ fontFamily: mono, fontSize: 12, color: muted, marginLeft: 2 }}>%</span>
      </span>
    </div>
  );
}

export default function EquityBar({ win = 0, tie = 0, loss = 0, simulations = 0, loading = false, error = null, resetKey = 0 }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
        <Label>Equity</Label>
        <span style={{ fontFamily: mono, fontSize: 10, color: muted }}>
          {loading ? "calculando..." : simulations ? `${simulations.toLocaleString("pt-BR")} simulações` : "aguardando cálculo"}
        </span>
      </div>

      {error ? (
        <p style={{ fontFamily: mono, fontSize: 11, color: amber, margin: 0, lineHeight: 1.6 }}>{error}</p>
      ) : (
        <>
          <div
            style={{
              display: "flex",
              width: "100%",
              height: 8,
              borderRadius: 4,
              overflow: "hidden",
              background: line,
              opacity: loading ? 0.4 : 1,
              transition: "opacity 200ms",
            }}
          >
            <Segment pct={win} color={teal} delay={80} />
            <Segment pct={tie} color={blue} delay={260} />
            <Segment pct={loss} color={red} delay={440} />
          </div>

          <div style={{ display: "flex", gap: 20 }}>
            <LegendItem label="Win" color={teal} pct={win} delay={80} resetKey={resetKey} />
            <LegendItem label="Tie" color={blue} pct={tie} delay={260} resetKey={resetKey} />
            <LegendItem label="Loss" color={red} pct={loss} delay={440} resetKey={resetKey} />
          </div>
        </>
      )}
    </div>
  );
}
