import { useState, useEffect } from "react";
import { cream, creamDim, inkSoft, line, teal, red, serif } from "../theme";
import { isRedSuit } from "../deck";

export default function Card({ rank, suit, index = 0, dealTrigger = 0, size = "normal" }) {
  const [dealt, setDealt] = useState(false);
  const [revealed, setRevealed] = useState(false);

  useEffect(() => {
    setDealt(false);
    setRevealed(false);
    const dealDelay = 110 * index + 60;
    const t1 = setTimeout(() => setDealt(true), dealDelay);
    const t2 = setTimeout(() => setRevealed(true), dealDelay + 360);
    return () => {
      clearTimeout(t1);
      clearTimeout(t2);
    };
  }, [dealTrigger, index]);

  const dims = size === "small" ? { w: 56, h: 78 } : { w: 68, h: 94 };
  const color = isRedSuit(suit) ? red : "#1C1E22";

  return (
    <div
      style={{
        width: dims.w,
        height: dims.h,
        perspective: 800,
        transform: dealt ? "translateY(0) scale(1)" : "translateY(-52px) scale(0.82)",
        opacity: dealt ? 1 : 0,
        transition: "transform 420ms cubic-bezier(.2,.8,.25,1), opacity 320ms ease-out",
      }}
    >
      <div
        style={{
          position: "relative",
          width: "100%",
          height: "100%",
          transformStyle: "preserve-3d",
          transform: revealed ? "rotateY(0deg)" : "rotateY(180deg)",
          transition: "transform 460ms cubic-bezier(.3,.7,.2,1)",
        }}
      >
        <div
          style={{
            position: "absolute",
            inset: 0,
            backfaceVisibility: "hidden",
            background: cream,
            borderRadius: 8,
            border: `1px solid ${creamDim}`,
            boxShadow: "0 6px 14px rgba(0,0,0,0.35)",
            display: "flex",
            flexDirection: "column",
            justifyContent: "space-between",
            padding: "6px 7px",
            overflow: "hidden",
          }}
        >
          <span style={{ fontFamily: serif, fontWeight: 600, fontSize: size === "small" ? 15 : 18, color, lineHeight: 1 }}>
            {rank}
            <span style={{ fontSize: size === "small" ? 11 : 13, marginLeft: 2 }}>{suit}</span>
          </span>
          <span aria-hidden style={{ position: "absolute", right: -6, bottom: -14, fontSize: size === "small" ? 46 : 58, color, opacity: 0.08 }}>
            {suit}
          </span>
        </div>

        <div
          style={{
            position: "absolute",
            inset: 0,
            backfaceVisibility: "hidden",
            transform: "rotateY(180deg)",
            background: inkSoft,
            borderRadius: 8,
            border: `1px solid ${line}`,
            backgroundImage: `repeating-linear-gradient(135deg, ${line} 0px, ${line} 1px, transparent 1px, transparent 8px)`,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
          }}
        >
          <div style={{ width: 16, height: 16, border: `1.5px solid ${teal}`, transform: "rotate(45deg)", opacity: 0.85 }} />
        </div>
      </div>
    </div>
  );
}
