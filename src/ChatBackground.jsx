import { useEffect, useRef, useState } from "react";

/**
 * Animated backgrounds for the conversation area (behind the messages and the
 * composer only). Which one shows depends on the time of day on the user's
 * own clock. While `busy` (an answer is being written) each one speeds up or
 * brightens. All of them stay still with Reduce Motion on, and the canvas one
 * pauses while the tab is hidden.
 */
export const BACKGROUNDS = [
  { id: "constellation", label: "1 · Neural constellation" },
  { id: "aurora",        label: "7 · Aurora" },
  { id: "horizon",       label: "8 · Horizon grid" },
];

/** Which background shows at a given hour (0–23) of the user's local day. */
export function backgroundForHour(hour) {
  if (hour >= 5 && hour < 12) return "aurora";         // morning: calm, soft light
  if (hour >= 12 && hour < 17) return "constellation"; // afternoon: the neural network
  return "horizon";                                    // evening and night
}

/** The background for the current hour; rechecked every minute and on return to the tab. */
export function useTimeOfDayBackground() {
  const [variant, setVariant] = useState(() => backgroundForHour(new Date().getHours()));
  useEffect(() => {
    const check = () => setVariant(backgroundForHour(new Date().getHours()));
    const timer = setInterval(check, 60 * 1000);
    document.addEventListener("visibilitychange", check);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", check);
    };
  }, []);
  return variant;
}

const FRAME_MS = 1000 / 30; // the drift is slow; 30 fps looks the same as 60
const TAU = Math.PI * 2;
const INDIGO = "99,102,241", CYAN = "103,212,238", LILAC = "165,180,252";
const rand = (lo, hi) => lo + Math.random() * (hi - lo);
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

function wrap(p, w, h, margin) {
  if (p.x < -margin) p.x = w + margin; else if (p.x > w + margin) p.x = -margin;
  if (p.y < -margin) p.y = h + margin; else if (p.y > h + margin) p.y = -margin;
}

function glow(ctx, x, y, r, rgb, alpha) {
  const g = ctx.createRadialGradient(x, y, 0, x, y, r);
  g.addColorStop(0, `rgba(${rgb},${alpha})`);
  g.addColorStop(1, `rgba(${rgb},0)`);
  ctx.fillStyle = g;
  ctx.beginPath(); ctx.arc(x, y, r, 0, TAU); ctx.fill();
}

// ── 1 · Neural constellation: drifting nodes, links, signals along links ──
const LINK = 150, BANDS = 6;
const constellation = {
  init(w, h) {
    const count = clamp(Math.round((w * h) / 9000), 24, 80);
    return {
      nodes: Array.from({ length: count }, () => ({
        x: rand(0, w), y: rand(0, h), vx: rand(-7, 7), vy: rand(-7, 7),
        r: rand(1, 2.6), cyan: Math.random() < 0.6,
      })),
      signals: [], wait: 0,
    };
  },
  update(s, dt, busy, w, h) {
    const speed = busy ? 2.8 : 1;
    for (const p of s.nodes) { p.x += p.vx * dt * speed; p.y += p.vy * dt * speed; wrap(p, w, h, 20); }
    s.wait -= dt;
    if (s.wait <= 0) {
      const a = s.nodes[Math.floor(Math.random() * s.nodes.length)];
      let best = null, bestD2 = LINK * LINK;
      for (const b of s.nodes) {
        const d2 = (a.x - b.x) ** 2 + (a.y - b.y) ** 2;
        if (b !== a && d2 < bestD2 && Math.random() < 0.7) { bestD2 = d2; best = b; }
      }
      if (best) s.signals.push({ a, b: best, t: 0 });
      s.wait = (busy ? 0.12 : 0.65) * rand(0.6, 1.6);
    }
    for (const q of s.signals) q.t += dt * (busy ? 1.8 : 0.9);
    s.signals = s.signals.filter(q => q.t < 1);
  },
  draw(ctx, s) {
    // links batched by strength: one stroke per band, not one per line
    const bands = Array.from({ length: BANDS }, () => new Path2D());
    const n = s.nodes;
    for (let i = 0; i < n.length; i++) {
      for (let j = i + 1; j < n.length; j++) {
        const d2 = (n[i].x - n[j].x) ** 2 + (n[i].y - n[j].y) ** 2;
        if (d2 < LINK * LINK) {
          const band = Math.min(BANDS - 1, Math.floor((1 - Math.sqrt(d2) / LINK) * BANDS));
          bands[band].moveTo(n[i].x, n[i].y); bands[band].lineTo(n[j].x, n[j].y);
        }
      }
    }
    ctx.lineWidth = 1;
    bands.forEach((path, band) => {
      ctx.strokeStyle = `rgba(${INDIGO},${(((band + 0.5) / BANDS) * 0.4).toFixed(3)})`;
      ctx.stroke(path);
    });
    const cyanDots = new Path2D(), lilacDots = new Path2D();
    for (const p of n) {
      const path = p.cyan ? cyanDots : lilacDots;
      path.moveTo(p.x + p.r, p.y); path.arc(p.x, p.y, p.r, 0, TAU);
    }
    ctx.fillStyle = `rgba(${CYAN},0.65)`; ctx.fill(cyanDots);
    ctx.fillStyle = `rgba(${LILAC},0.55)`; ctx.fill(lilacDots);
    for (const q of s.signals) glow(ctx, q.a.x + (q.b.x - q.a.x) * q.t, q.a.y + (q.b.y - q.a.y) * q.t, 12, CYAN, 0.85);
  },
};

function CanvasBackground({ scene, busy }) {
  const canvasRef = useRef(null);
  const busyRef = useRef(busy);
  busyRef.current = busy;

  useEffect(() => {
    const cv = canvasRef.current;
    const ctx = cv?.getContext("2d");
    if (!ctx) return undefined;
    const still = window.matchMedia("(prefers-reduced-motion: reduce)");
    let w = 0, h = 0, state = null, raf = 0, last = 0;

    const paint = () => { ctx.clearRect(0, 0, w, h); if (state) scene.draw(ctx, state, w, h); };
    const resize = () => {
      const rect = cv.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = rect.width; h = rect.height;
      cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      state = scene.init(w, h);
      paint();
    };
    const step = (now) => {
      raf = requestAnimationFrame(step);
      if (last && now - last < FRAME_MS - 2) return;
      const dt = Math.min(0.05, (now - (last || now)) / 1000);
      last = now;
      if (state) scene.update(state, dt, busyRef.current, w, h);
      paint();
    };
    const pause = () => { cancelAnimationFrame(raf); raf = 0; };
    const sync = () => {
      if (still.matches || document.hidden) pause();
      else if (!raf) { last = 0; raf = requestAnimationFrame(step); }
    };

    const observer = new ResizeObserver(resize);
    observer.observe(cv);
    resize();
    sync();
    still.addEventListener("change", sync);
    document.addEventListener("visibilitychange", sync);
    return () => {
      pause();
      observer.disconnect();
      still.removeEventListener("change", sync);
      document.removeEventListener("visibilitychange", sync);
    };
  }, [scene]);

  return <canvas ref={canvasRef} className="chat-bg" aria-hidden="true" />;
}

// ── 7 · Aurora and 8 · Horizon grid are plain CSS (see index.css) ──
function AuroraBackground({ busy }) {
  return (
    <div className={`chat-bg aurora-bg ${busy ? "is-busy" : ""}`} aria-hidden="true">
      <span className="aurora-blob a1" /><span className="aurora-blob a2" /><span className="aurora-blob a3" />
      <span className="aurora-dots" />
    </div>
  );
}

function HorizonBackground({ busy }) {
  return (
    <div className={`chat-bg horizon-bg ${busy ? "is-busy" : ""}`} aria-hidden="true">
      <span className="hz-glow" /><span className="hz-stars" />
      <span className="hz-floor-wrap"><span className="hz-floor" /></span>
      <span className="hz-line" />
    </div>
  );
}

export default function ChatBackground({ variant, busy = false }) {
  if (variant === "aurora") return <AuroraBackground busy={busy} />;
  if (variant === "horizon") return <HorizonBackground busy={busy} />;
  return <CanvasBackground scene={constellation} busy={busy} />;
}
