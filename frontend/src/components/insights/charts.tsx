"use client";

import { useState } from "react";

import { fmt, pct } from "@/lib/format";
import type { ModelResults } from "@/lib/results";

// Two-series categorical palette, validated (CVD ΔE ≥ 28, contrast ≥ 3:1 on #F4F7F9).
export const SERIES = {
  unet_resnet34: { color: "#2347C6", label: "ResNet34 U-Net" },
  unet_scratch: { color: "#C7701C", label: "Scratch U-Net" },
} as const;

const GRID = "#D3DBE2";
const AXIS_TEXT = "#53626F";

function Legend({ keys }: { keys: (keyof typeof SERIES)[] }) {
  return (
    <ul className="flex flex-wrap gap-4 text-sm" aria-label="Legend">
      {keys.map((k) => (
        <li key={k} className="flex items-center gap-2">
          <span className="inline-block size-2.5 rounded-full" style={{ background: SERIES[k].color }} aria-hidden="true" />
          {SERIES[k].label}
        </li>
      ))}
    </ul>
  );
}

/** Tooltip positioned in % of the chart box (the SVG scales with its container). */
function Tip({ left, top, children }: { left: number; top: number; children: React.ReactNode }) {
  return (
    <div
      className="figures pointer-events-none absolute z-10 -translate-x-1/2 -translate-y-[calc(100%+10px)] whitespace-nowrap rounded-[3px] bg-ink px-2.5 py-1.5 text-xs text-white shadow"
      style={{ left: `${left}%`, top: `${top}%` }}
      role="presentation"
    >
      {children}
    </div>
  );
}

export function ChartFrame({ title, summary, legend, table, children }: { title: string; summary: string; legend?: React.ReactNode; table: React.ReactNode; children: React.ReactNode }) {
  return (
    <figure className="rounded-[6px] border border-rule bg-film-raised p-4 sm:p-6">
      <figcaption>
        <h3 className="heading text-lg">{title}</h3>
        <p className="mt-1 max-w-prose text-sm text-graphite">{summary}</p>
      </figcaption>
      {legend && <div className="mt-4">{legend}</div>}
      <div className="mt-4">{children}</div>
      <details className="mt-4 text-sm">
        <summary className="cursor-pointer text-cobalt">Show the numbers as a table</summary>
        <div className="mt-3 overflow-x-auto">{table}</div>
      </details>
    </figure>
  );
}

/** Dumbbell: per-patient Dice for both models, sorted by the pretrained model. */
export function PatientDumbbell({ a, b }: { a: ModelResults; b: ModelResults }) {
  const [hover, setHover] = useState<number | null>(null);
  const scratch = new Map(a.per_patient.map((p) => [p.patient, p.dice]));
  const rows = [...b.per_patient].sort((x, y) => y.dice - x.dice).map((p) => ({ patient: p.patient, resnet: p.dice, scratch: scratch.get(p.patient) ?? 0 }));
  const W = 640, rowH = 24, top = 8, left = 92, right = 20, H = top + rows.length * rowH + 30;
  const x = (v: number) => left + v * (W - left - right);
  return (
    <ChartFrame
      title="Dice per test patient"
      summary={`Each row is one held-out patient. The pretrained encoder scored higher for ${rows.filter((r) => r.resnet > r.scratch).length} of ${rows.length}; the scratch model scored zero on three patients.`}
      legend={<Legend keys={["unet_resnet34", "unet_scratch"]} />}
      table={
        <table className="figures w-full text-left text-sm">
          <thead><tr className="border-b border-rule text-graphite"><th className="py-1 pr-4 font-medium">Patient</th><th className="py-1 pr-4 font-medium">ResNet34</th><th className="py-1 font-medium">Scratch</th></tr></thead>
          <tbody>{rows.map((r) => <tr key={r.patient} className="border-b border-rule/60"><td className="py-1 pr-4">{r.patient}</td><td className="py-1 pr-4">{fmt(r.resnet)}</td><td className="py-1">{fmt(r.scratch)}</td></tr>)}</tbody>
        </table>
      }
    >
      <div className="relative">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Dumbbell chart of per-patient Dice for both models; the table below lists every value.">
          {[0, 0.25, 0.5, 0.75, 1].map((t) => (
            <g key={t}>
              <line x1={x(t)} x2={x(t)} y1={top} y2={H - 24} stroke={GRID} strokeWidth={1} />
              <text x={x(t)} y={H - 8} textAnchor="middle" fontSize={11} fill={AXIS_TEXT}>{t}</text>
            </g>
          ))}
          {rows.map((r, i) => {
            const cy = top + i * rowH + rowH / 2;
            return (
              <g key={r.patient} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
                <rect x={0} y={cy - rowH / 2} width={W} height={rowH} fill={hover === i ? "#E3E9EE" : "transparent"} />
                <text x={left - 10} y={cy + 4} textAnchor="end" fontSize={11} fill={AXIS_TEXT}>{r.patient}</text>
                <line x1={x(Math.min(r.resnet, r.scratch))} x2={x(Math.max(r.resnet, r.scratch))} y1={cy} y2={cy} stroke="#9AA8B4" strokeWidth={2} strokeLinecap="round" />
                <circle cx={x(r.scratch)} cy={cy} r={5} fill={SERIES.unet_scratch.color} stroke="#F4F7F9" strokeWidth={2} />
                <circle cx={x(r.resnet)} cy={cy} r={5} fill={SERIES.unet_resnet34.color} stroke="#F4F7F9" strokeWidth={2} />
              </g>
            );
          })}
        </svg>
        {hover != null && (
          <Tip left={(x(Math.max(rows[hover].resnet, rows[hover].scratch)) / W) * 100} top={((top + hover * rowH + 4) / H) * 100}>
            {rows[hover].patient}: ResNet34 {fmt(rows[hover].resnet)}, scratch {fmt(rows[hover].scratch)}
          </Tip>
        )}
      </div>
    </ChartFrame>
  );
}

/** Columns: mean Dice by lesion size (single series, value on cap). */
export function SizeBins({ m }: { m: ModelResults }) {
  const [hover, setHover] = useState<number | null>(null);
  const bins = m.error_analysis.tumor_slices_by_size;
  const W = 560, H = 240, top = 24, bottom = 40, left = 36;
  const bw = 24, slot = (W - left) / bins.length;
  const y = (v: number) => top + (1 - v) * (H - top - bottom);
  return (
    <ChartFrame
      title="Smaller lesions are harder"
      summary={`Mean Dice on tumor slices of the ResNet34 U-Net, grouped by lesion size. Under 500 px it misses ${pct(bins[0].missed_fraction, 0)} of lesions entirely.`}
      table={
        <table className="figures w-full text-left text-sm">
          <thead><tr className="border-b border-rule text-graphite"><th className="py-1 pr-4 font-medium">Lesion size</th><th className="py-1 pr-4 font-medium">Slices</th><th className="py-1 pr-4 font-medium">Mean Dice</th><th className="py-1 font-medium">Missed entirely</th></tr></thead>
          <tbody>{bins.map((b) => <tr key={b.bin} className="border-b border-rule/60"><td className="py-1 pr-4">{b.bin}</td><td className="py-1 pr-4">{b.n}</td><td className="py-1 pr-4">{fmt(b.mean_dice)}</td><td className="py-1">{pct(b.missed_fraction)}</td></tr>)}</tbody>
        </table>
      }
    >
      <div className="relative">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Column chart of mean Dice by lesion size; values are in the table below.">
          {[0, 0.5, 1].map((t) => (
            <g key={t}>
              <line x1={left} x2={W} y1={y(t)} y2={y(t)} stroke={GRID} strokeWidth={1} />
              <text x={left - 8} y={y(t) + 4} textAnchor="end" fontSize={11} fill={AXIS_TEXT}>{t}</text>
            </g>
          ))}
          {bins.map((b, i) => {
            const cx = left + slot * i + slot / 2;
            return (
              <g key={b.bin} onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
                <rect x={cx - slot / 2} y={top} width={slot} height={H - top - bottom} fill={hover === i ? "#E3E9EE" : "transparent"} />
                <path d={`M${cx - bw / 2},${y(0)} V${y(b.mean_dice) + 4} q0,-4 4,-4 h${bw - 8} q4,0 4,4 V${y(0)} Z`} fill={SERIES.unet_resnet34.color} />
                <text x={cx} y={y(b.mean_dice) - 7} textAnchor="middle" fontSize={12} fill="#15212C" className="figures">{fmt(b.mean_dice, 2)}</text>
                <text x={cx} y={H - 20} textAnchor="middle" fontSize={11} fill={AXIS_TEXT}>{b.bin.replace(" px", "").replace("small (<500)", "< 500")}</text>
                <text x={cx} y={H - 6} textAnchor="middle" fontSize={10} fill={AXIS_TEXT}>{b.n} slices</text>
              </g>
            );
          })}
        </svg>
        {hover != null && (
          <Tip left={((left + slot * hover + slot / 2) / W) * 100} top={((y(bins[hover].mean_dice) - 18) / H) * 100}>
            {bins[hover].bin}: Dice {fmt(bins[hover].mean_dice)}, {pct(bins[hover].missed_fraction)} missed
          </Tip>
        )}
      </div>
    </ChartFrame>
  );
}

/** Lines: validation Dice per epoch, both models, crosshair tooltip. */
export function TrainingCurves({ a, b }: { a: ModelResults; b: ModelResults }) {
  const [hover, setHover] = useState<number | null>(null);
  const series = [
    { key: "unet_resnet34" as const, h: b.history },
    { key: "unet_scratch" as const, h: a.history },
  ];
  const epochs = Math.max(a.history.length, b.history.length);
  const W = 640, H = 260, top = 16, bottom = 32, left = 40, right = 120;
  const x = (e: number) => left + ((e - 1) / Math.max(1, epochs - 1)) * (W - left - right);
  const y = (v: number) => top + (1 - v) * (H - top - bottom);
  const path = (h: Record<string, number>[]) => h.map((r, i) => `${i ? "L" : "M"}${x(r.epoch)},${y(r.val_dice_patient)}`).join(" ");
  return (
    <ChartFrame
      title="Validation Dice while training"
      summary="Per-patient Dice on the 16 validation patients after each epoch (CPU budget: 12 epochs at 128 px). The checkpoint with the best value was kept."
      legend={<Legend keys={["unet_resnet34", "unet_scratch"]} />}
      table={
        <table className="figures w-full text-left text-sm">
          <thead><tr className="border-b border-rule text-graphite"><th className="py-1 pr-4 font-medium">Epoch</th><th className="py-1 pr-4 font-medium">ResNet34</th><th className="py-1 font-medium">Scratch</th></tr></thead>
          <tbody>{Array.from({ length: epochs }, (_, i) => <tr key={i} className="border-b border-rule/60"><td className="py-1 pr-4">{i + 1}</td><td className="py-1 pr-4">{fmt(b.history[i]?.val_dice_patient)}</td><td className="py-1">{fmt(a.history[i]?.val_dice_patient)}</td></tr>)}</tbody>
        </table>
      }
    >
      <div className="relative">
        <svg
          viewBox={`0 0 ${W} ${H}`}
          className="w-full"
          role="img"
          aria-label="Line chart of validation Dice per epoch for both models; values are in the table below."
          onMouseMove={(e) => {
            const r = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
            const px = ((e.clientX - r.left) / r.width) * W;
            const ep = Math.round(((px - left) / (W - left - right)) * (epochs - 1)) + 1;
            setHover(ep >= 1 && ep <= epochs ? ep : null);
          }}
          onMouseLeave={() => setHover(null)}
        >
          {[0, 0.25, 0.5, 0.75].map((t) => (
            <g key={t}>
              <line x1={left} x2={W - right} y1={y(t)} y2={y(t)} stroke={GRID} strokeWidth={1} />
              <text x={left - 8} y={y(t) + 4} textAnchor="end" fontSize={11} fill={AXIS_TEXT}>{t}</text>
            </g>
          ))}
          {Array.from({ length: epochs }, (_, i) => i + 1).filter((e) => e === 1 || e % 3 === 0).map((e) => (
            <text key={e} x={x(e)} y={H - 10} textAnchor="middle" fontSize={11} fill={AXIS_TEXT}>{e}</text>
          ))}
          {hover && <line x1={x(hover)} x2={x(hover)} y1={top} y2={H - bottom} stroke="#9AA8B4" strokeWidth={1} />}
          {series.map(({ key, h }) => {
            const last = h[h.length - 1];
            const best = h.reduce((m, r) => (r.val_dice_patient > m.val_dice_patient ? r : m), h[0]);
            return (
              <g key={key}>
                <path d={path(h)} fill="none" stroke={SERIES[key].color} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round" />
                <circle cx={x(best.epoch)} cy={y(best.val_dice_patient)} r={4.5} fill={SERIES[key].color} stroke="#F4F7F9" strokeWidth={2} />
                <text x={x(last.epoch) + 8} y={y(last.val_dice_patient) + 4} fontSize={11} fill="#15212C">{SERIES[key].label}</text>
                {hover && h[hover - 1] && <circle cx={x(hover)} cy={y(h[hover - 1].val_dice_patient)} r={4} fill={SERIES[key].color} stroke="#F4F7F9" strokeWidth={2} />}
              </g>
            );
          })}
        </svg>
        {hover && (
          <Tip left={(x(hover) / W) * 100} top={(top / H) * 100}>
            Epoch {hover}: ResNet34 {fmt(b.history[hover - 1]?.val_dice_patient)}, scratch {fmt(a.history[hover - 1]?.val_dice_patient)}
          </Tip>
        )}
      </div>
    </ChartFrame>
  );
}
