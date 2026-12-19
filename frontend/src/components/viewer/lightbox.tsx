"use client";

import { Minus, Plus, Scan } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { Button } from "@/components/ui/button";

import { paint, type Loaded, type ViewState } from "./paint";

export interface Probe {
  x: number;
  y: number;
  prob: number;
  uncertainty?: number;
  gradcam?: number;
}

interface Props {
  data: Loaded;
  mask: Uint8Array;
  view: ViewState;
  label: string;
  onProbe: (p: Probe | null) => void;
}

export function Lightbox({ data, mask, view, label, onProbe }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const drag = useRef<{ x: number; y: number; px: number; py: number } | null>(null);

  useEffect(() => {
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: e.contentRect.height }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, [data]);

  const geom = useMemo(() => {
    const fit = Math.min(size.w / data.width, size.h / data.height) || 1;
    const scale = fit * zoom;
    const ox = (size.w - data.width * scale) / 2 + pan.x;
    const oy = (size.h - data.height * scale) / 2 + pan.y;
    return { scale, ox, oy };
  }, [size, data, zoom, pan]);

  useEffect(() => {
    const c = canvas.current;
    if (!c || !size.w) return;
    const dpr = window.devicePixelRatio || 1;
    c.width = Math.round(size.w * dpr);
    c.height = Math.round(size.h * dpr);
    const ctx = c.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0E1A24";
    ctx.fillRect(0, 0, size.w, size.h);
    paint(ctx, data, mask, view, geom.ox, geom.oy, geom.scale, Math.max(1.25, Math.min(2.5, geom.scale * 0.6)));
  }, [data, mask, view, geom, size]);

  const zoomBy = useCallback((f: number) => {
    setZoom((z) => {
      const nz = Math.min(8, Math.max(1, z * f));
      if (nz === 1) setPan({ x: 0, y: 0 });
      return nz;
    });
  }, []);

  const probeAt = (clientX: number, clientY: number) => {
    const r = canvas.current!.getBoundingClientRect();
    const x = Math.floor((clientX - r.left - geom.ox) / geom.scale);
    const y = Math.floor((clientY - r.top - geom.oy) / geom.scale);
    if (x < 0 || y < 0 || x >= data.width || y >= data.height) return onProbe(null);
    const i = y * data.width + x;
    onProbe({
      x,
      y,
      prob: data.prob.data[i] / 255,
      uncertainty: data.uncertainty ? data.uncertainty.data[i] / 255 : undefined,
      gradcam: data.gradcam ? data.gradcam.data[i] / 255 : undefined,
    });
  };

  return (
    <div className="relative h-full w-full">
      <div
        ref={wrap}
        className="absolute inset-0 touch-none"
        style={{ cursor: zoom > 1 ? (drag.current ? "grabbing" : "grab") : "crosshair" }}
        onPointerDown={(e) => {
          if (zoom <= 1) return;
          (e.target as Element).setPointerCapture(e.pointerId);
          drag.current = { x: e.clientX, y: e.clientY, px: pan.x, py: pan.y };
        }}
        onPointerMove={(e) => {
          if (drag.current) {
            setPan({ x: drag.current.px + e.clientX - drag.current.x, y: drag.current.py + e.clientY - drag.current.y });
          } else probeAt(e.clientX, e.clientY);
        }}
        onPointerUp={() => (drag.current = null)}
        onPointerLeave={() => onProbe(null)}
        onWheel={(e) => {
          if (!e.ctrlKey && !e.metaKey) return; // trackpad pinch / ctrl+wheel; plain wheel scrolls the page
          e.preventDefault();
          zoomBy(e.deltaY < 0 ? 1.15 : 1 / 1.15);
        }}
      >
        <canvas ref={canvas} role="img" aria-label={label} className="h-full w-full" />
      </div>
      <div
        className="absolute right-2 top-2 flex gap-1"
        role="group"
        aria-label="Zoom"
        onKeyDown={(e) => {
          if (e.key === "+" || e.key === "=") zoomBy(1.25);
          if (e.key === "-") zoomBy(0.8);
          if (e.key === "0") { setZoom(1); setPan({ x: 0, y: 0 }); }
        }}
      >
        <Button variant="lightbox" size="icon" aria-label="Zoom out" onClick={() => zoomBy(0.8)} disabled={zoom <= 1}>
          <Minus />
        </Button>
        <Button variant="lightbox" size="icon" aria-label="Fit to view" onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); }}>
          <Scan />
        </Button>
        <Button variant="lightbox" size="icon" aria-label="Zoom in" onClick={() => zoomBy(1.25)} disabled={zoom >= 8}>
          <Plus />
        </Button>
      </div>
    </div>
  );
}
