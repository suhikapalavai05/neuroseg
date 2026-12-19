"use client";

import { AnimatePresence, domAnimation, LazyMotion, m, useReducedMotion } from "framer-motion";
import { FileImage, FileText, Loader2, Trash2, Upload } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { api, ApiError, MAX_UPLOAD_MB, runSegmentation, type DemoCase, type JobStatus, type ModelInfo, type SegmentResult } from "@/lib/api";
import { cn } from "@/lib/cn";
import { fmt, int, MODEL_SHORT, pct } from "@/lib/format";
import { dice, loadGray, loadRGBA, maskFromGray, maskStats, threshold } from "@/lib/raster";

import { exportPDF, exportPNG } from "./export";
import { Lightbox, type Probe } from "./lightbox";
import { cssGradient, DEFAULT_VIEW, HEAT, type HeatLayer, type Loaded, type ViewState } from "./paint";

type Source = { kind: "demo"; demo: DemoCase } | { kind: "file"; file: File; preview: string };
type Phase = { name: "idle" } | { name: "running"; status: JobStatus; position?: number | null } | { name: "error"; message: string } | { name: "done" };

const MAX_MB = MAX_UPLOAD_MB;
// Same two rows the API returns, so the list does not shift when the catalogue loads.
const PLACEHOLDER_MODELS = [{ name: "unet_scratch" }, { name: "unet_resnet34" }] as ModelInfo[];
const STATUS_TEXT: Record<JobStatus, string> = {
  queued: "Waiting for the model",
  running: "Segmenting, sampling uncertainty, computing Grad-CAM",
  done: "Done",
  failed: "Failed",
};

export function ViewerApp() {
  const reduce = useReducedMotion();
  const [demos, setDemos] = useState<DemoCase[]>([]);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [catalogError, setCatalogError] = useState<string | null>(null);
  const [source, setSource] = useState<Source | null>(null);
  const [model, setModel] = useState<string>("unet_resnet34");
  const [opts, setOpts] = useState({ tta: false, uncertainty: true, explain: true });
  const [phase, setPhase] = useState<Phase>({ name: "idle" });
  const [result, setResult] = useState<SegmentResult | null>(null);
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [view, setView] = useState<ViewState>(DEFAULT_VIEW);
  const [probe, setProbe] = useState<Probe | null>(null);
  const [dragOver, setDragOver] = useState(false);
  const abort = useRef<AbortController | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const lightboxRef = useRef<HTMLElement>(null);

  useEffect(() => {
    Promise.all([api.demo(), api.models()])
      .then(([d, m]) => {
        setDemos(d.cases);
        setModels(m.models);
        setModel(m.default);
        if (d.cases[0]) setSource({ kind: "demo", demo: d.cases[0] });
      })
      .catch((e: unknown) => setCatalogError(e instanceof ApiError ? e.message : "Could not load the model catalogue."));
    return () => abort.current?.abort();
  }, []);

  const capabilities = models.find((m) => m.name === model)?.capabilities;

  const pickFile = useCallback((file: File | undefined) => {
    if (!file) return;
    if (file.size > MAX_MB * 1024 * 1024) {
      setPhase({ name: "error", message: `That file is larger than ${MAX_MB} MB. Export a single slice as PNG or JPEG.` });
      return;
    }
    setSource((prev) => {
      if (prev?.kind === "file") URL.revokeObjectURL(prev.preview);
      return { kind: "file", file, preview: URL.createObjectURL(file) };
    });
    setPhase({ name: "idle" });
  }, []);

  const run = async () => {
    if (!source) return;
    abort.current?.abort();
    abort.current = new AbortController();
    setPhase({ name: "running", status: "queued" });
    try {
      const res = await runSegmentation(
        source.kind === "demo" ? { demoId: source.demo.id } : { file: source.file },
        { model, ...opts, uncertainty: opts.uncertainty && !!capabilities?.uncertainty, explain: opts.explain && !!capabilities?.gradcam },
        (status, info) => setPhase({ name: "running", status, position: info?.queue_position }),
        abort.current.signal,
      );
      const [base, prob, unc, cam, ref] = await Promise.all([
        loadRGBA(res.layers.image),
        loadGray(res.layers.probability),
        res.layers.uncertainty ? loadGray(res.layers.uncertainty) : undefined,
        res.layers.gradcam ? loadGray(res.layers.gradcam) : undefined,
        res.reference_mask ? loadGray(res.reference_mask) : undefined,
      ]);
      setLoaded({
        width: base.width,
        height: base.height,
        base,
        prob,
        uncertainty: unc,
        gradcam: cam,
        reference: ref ? maskFromGray(ref) : undefined,
      });
      setResult(res);
      setView((v) => ({ ...v, threshold: res.stats.threshold, heat: v.heat === "gradcam" && !cam ? "none" : v.heat === "uncertainty" && !unc ? "none" : v.heat }));
      setPhase({ name: "done" });
      // On narrow screens the image sits below the controls: bring the result into view.
      if (window.matchMedia("(max-width: 1023px)").matches) {
        requestAnimationFrame(() => lightboxRef.current?.scrollIntoView({ behavior: reduce ? "auto" : "smooth", block: "start" }));
      }
    } catch (e) {
      if (e instanceof ApiError && e.status === 499) return;
      setPhase({ name: "error", message: e instanceof ApiError ? e.message : "Something went wrong while reading the result." });
    }
  };

  const clearResult = async () => {
    if (result) await api.remove(result.job_id).catch(() => undefined);
    setResult(null);
    setLoaded(null);
    setPhase({ name: "idle" });
  };

  const mask = useMemo(() => (loaded ? threshold(loaded.prob, view.threshold) : null), [loaded, view.threshold]);
  const live = useMemo(() => {
    if (!loaded || !mask) return null;
    const s = maskStats(mask, loaded.width);
    return { ...s, dice: loaded.reference ? dice(mask, loaded.reference) : null };
  }, [loaded, mask]);

  const set = <K extends keyof ViewState>(k: K, v: ViewState[K]) => setView((s) => ({ ...s, [k]: v }));
  const running = phase.name === "running";

  return (
    <div className="mx-auto grid max-w-[1440px] gap-6 px-4 py-6 sm:px-6 lg:grid-cols-[280px_minmax(0,1fr)] xl:grid-cols-[280px_minmax(0,1fr)_290px]">
      {/* ---- input ---- */}
      <section aria-labelledby="input-h" className="space-y-6 lg:row-span-2 xl:row-span-1">
        <div>
          <h2 id="input-h" className="heading text-lg">Choose a slice</h2>
          <p className="mt-1 text-sm text-graphite">Held-out test slices with the expert outline, or your own image.</p>
        </div>
        {catalogError && (
          <p role="alert" className="rounded-[3px] border border-model/40 bg-model/10 p-3 text-sm">{catalogError}</p>
        )}
        <ul className="grid grid-cols-3 gap-2 lg:grid-cols-2" aria-label="Demo slices">
          {demos.map((d) => {
            const selected = source?.kind === "demo" && source.demo.id === d.id;
            return (
              <li key={d.id}>
                <button
                  type="button"
                  onClick={() => { setSource({ kind: "demo", demo: d }); setPhase({ name: "idle" }); }}
                  aria-pressed={selected}
                  className={cn(
                    "group w-full overflow-hidden rounded-[4px] border bg-lightbox text-left transition-colors",
                    selected ? "border-cobalt ring-2 ring-cobalt/40" : "border-transparent hover:border-ink/40",
                  )}
                >
                  {/* eslint-disable-next-line @next/next/no-img-element -- small same-origin PNGs from the API */}
                  <img src={d.image_url} alt="" width={128} height={128} loading="lazy" className="aspect-square w-full object-cover" />
                  <span className="block bg-film-raised px-2 py-1.5 text-xs">
                    <span className="block font-medium text-ink">{d.title}</span>
                    <span className="figures text-graphite">{d.tumor_px ? `${int(d.tumor_px)} px lesion` : "no lesion"}</span>
                  </span>
                </button>
              </li>
            );
          })}
          {!demos.length && !catalogError && Array.from({ length: 4 }).map((_, i) => (
            <li key={i} className="aspect-[4/5] animate-pulse rounded-[4px] bg-film-deep" aria-hidden="true" />
          ))}
        </ul>

        <div
          onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => { e.preventDefault(); setDragOver(false); pickFile(e.dataTransfer.files[0]); }}
          className={cn(
            "rounded-[4px] border border-dashed p-4 text-sm transition-colors",
            dragOver ? "border-cobalt bg-cobalt-soft" : "border-ink/30",
            source?.kind === "file" && "border-solid border-cobalt",
          )}
        >
          <input
            ref={fileInput}
            id="file"
            type="file"
            accept="image/png,image/jpeg,image/tiff,image/bmp,image/webp,.tif,.tiff"
            className="sr-only"
            onChange={(e) => pickFile(e.target.files?.[0])}
          />
          <label htmlFor="file" className="flex cursor-pointer items-start gap-3">
            <Upload className="mt-0.5 size-5 shrink-0 text-cobalt" aria-hidden="true" />
            <span>
              <span className="font-medium text-ink">
                {source?.kind === "file" ? source.file.name : "Upload your own slice"}
              </span>
              <span className="mt-0.5 block text-graphite">
                {source?.kind === "file" ? "Selected. Run to segment it." : `Drop or browse. PNG, JPEG, TIFF, up to ${MAX_MB} MB. Metadata is removed.`}
              </span>
            </span>
          </label>
        </div>

        <fieldset className="space-y-3">
          <legend className="heading mb-2 text-lg">Model</legend>
          {(models.length ? models : PLACEHOLDER_MODELS).map((m) => (
            <label key={m.name} className="flex cursor-pointer items-center gap-3 text-sm">
              <input
                type="radio"
                name="model"
                value={m.name}
                checked={model === m.name}
                onChange={() => setModel(m.name)}
                className="size-4 accent-cobalt"
              />
              <span>
                {MODEL_SHORT[m.name] ?? m.name}
                {m.test_metrics?.dice && typeof m.test_metrics.dice === "object" && (
                  <span className="figures ml-2 text-graphite">Dice {fmt(m.test_metrics.dice.mean, 2)}</span>
                )}
              </span>
            </label>
          ))}
        </fieldset>

        <fieldset className="space-y-3 text-sm">
          <legend className="heading mb-2 text-lg">Extras</legend>
          <Option id="tta" label="Flip averaging" hint="Also run the mirrored slice and average. Changes Dice by under 0.005 here." checked={opts.tta} onChange={(v) => setOpts((o) => ({ ...o, tta: v }))} light />
          <Option id="unc" label="Uncertainty map" hint="10 dropout samples." checked={opts.uncertainty && !!capabilities?.uncertainty} disabled={capabilities && !capabilities.uncertainty} onChange={(v) => setOpts((o) => ({ ...o, uncertainty: v }))} light />
          <Option id="cam" label="Grad-CAM" hint={capabilities && !capabilities.gradcam ? "Not available on this server." : "Where the encoder looked."} checked={opts.explain && !!capabilities?.gradcam} disabled={capabilities && !capabilities.gradcam} onChange={(v) => setOpts((o) => ({ ...o, explain: v }))} light />
        </fieldset>

        <Button size="lg" className="w-full" onClick={run} disabled={!source || running || !!catalogError}>
          {running ? <Loader2 className="animate-spin" aria-hidden="true" /> : null}
          {running ? "Segmenting…" : "Segment this slice"}
        </Button>
      </section>

      {/* ---- lightbox ---- */}
      <section ref={lightboxRef} aria-label="Image" className="on-lightbox scroll-mt-16 flex min-w-0 flex-col self-start overflow-hidden rounded-[6px] bg-lightbox text-lightbox-text">
        <div className="relative mx-auto aspect-square w-full max-w-[min(100%,calc(100vh-9rem))]">
          {loaded && mask ? (
            <Lightbox
              data={loaded}
              mask={mask}
              view={view}
              onProbe={setProbe}
              label={`MRI slice with the model's outline${loaded.reference && view.showReference ? " and the expert outline" : ""}. Predicted area ${live?.area ?? 0} pixels.`}
            />
          ) : (
            <EmptyLightbox source={source} />
          )}
          <LazyMotion features={domAnimation} strict>
          <AnimatePresence>
            {running && (
              <m.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="pointer-events-none absolute inset-0 overflow-hidden"
                aria-hidden="true"
              >
                {!reduce && <div className="absolute inset-x-0 h-1/3 animate-scan bg-gradient-to-b from-transparent via-[#8fb0ff]/15 to-transparent" />}
              </m.div>
            )}
          </AnimatePresence>
          </LazyMotion>
        </div>
        <p className="figures min-h-[2.25rem] border-t border-lightbox-rule px-3 py-2 text-xs text-lightbox-text/75" aria-live="off">
          {probe
            ? `x ${probe.x}, y ${probe.y}   probability ${probe.prob.toFixed(2)}${probe.uncertainty != null ? `   entropy ${probe.uncertainty.toFixed(2)} bits` : ""}${probe.gradcam != null ? `   Grad-CAM ${probe.gradcam.toFixed(2)}` : ""}`
            : loaded
              ? "Point at the image to read values. Ctrl + scroll or the buttons to zoom; drag to pan."
              : " "}
        </p>
        {loaded && (
          <div className="grid gap-5 border-t border-lightbox-rule p-4 sm:grid-cols-2">
            <div className="space-y-3">
              <span id="heat-label" className="text-xs text-lightbox-text/75">Heatmap</span>
              <Tabs value={view.heat} onValueChange={(v) => set("heat", v as HeatLayer)} aria-labelledby="heat-label">
                <TabsList className="grid w-full grid-cols-2 sm:grid-cols-4">
                  <TabsTrigger value="none">None</TabsTrigger>
                  <TabsTrigger value="probability">Probability</TabsTrigger>
                  <TabsTrigger value="uncertainty" disabled={!loaded.uncertainty}>Uncertainty</TabsTrigger>
                  <TabsTrigger value="gradcam" disabled={!loaded.gradcam}>Grad-CAM</TabsTrigger>
                </TabsList>
              </Tabs>
              {view.heat !== "none" && (
                <div className="space-y-2">
                  <div className="h-2 rounded-full" style={{ background: cssGradient(HEAT[view.heat].colormap) }} aria-hidden="true" />
                  <div className="flex justify-between text-[0.7rem] text-lightbox-text/70">
                    <span>{HEAT[view.heat].low}</span>
                    <span>{HEAT[view.heat].label}</span>
                    <span>{HEAT[view.heat].high}</span>
                  </div>
                  <SliderRow label="Heatmap opacity" value={view.heatOpacity} min={0.1} max={1} step={0.05} onChange={(v) => set("heatOpacity", v)} display={pct(view.heatOpacity, 0)} />
                </div>
              )}
              <SliderRow label="Threshold" value={view.threshold} min={0.05} max={0.95} step={0.01} onChange={(v) => set("threshold", v)} display={view.threshold.toFixed(2)} />
            </div>
            <div className="space-y-3 text-sm">
              <Option id="fill" label="Model fill" checked={view.showFill} onChange={(v) => set("showFill", v)} />
              <Option id="outline" label="Model outline" swatch="#E5426F" checked={view.showOutline} onChange={(v) => set("showOutline", v)} />
              <Option id="ref" label="Expert outline" swatch="#2FBF84" checked={view.showReference && !!loaded.reference} disabled={!loaded.reference} hint={loaded.reference ? undefined : "Demo slices only"} onChange={(v) => set("showReference", v)} />
              <SliderRow label="Brightness" value={view.brightness} min={-0.4} max={0.4} step={0.02} onChange={(v) => set("brightness", v)} display={view.brightness.toFixed(2)} />
              <SliderRow label="Contrast" value={view.contrast} min={0.5} max={2.5} step={0.05} onChange={(v) => set("contrast", v)} display={`${view.contrast.toFixed(2)}×`} />
            </div>
          </div>
        )}
      </section>

      {/* ---- readout ---- */}
      <section aria-labelledby="readout-h" className="space-y-5 lg:col-start-2 xl:col-start-auto">
        <h2 id="readout-h" className="heading text-lg">Readout</h2>
        <div aria-live="polite" className="text-sm">
          {phase.name === "running" && (
            <p className="flex items-center gap-2"><Loader2 className="size-4 animate-spin text-cobalt" aria-hidden="true" />{STATUS_TEXT[phase.status]}{phase.status === "queued" && phase.position ? ` (position ${phase.position})` : ""}…</p>
          )}
          {phase.name === "error" && (
            <p role="alert" className="rounded-[3px] border border-model/40 bg-model/10 p-3">{phase.message}</p>
          )}
          {phase.name === "idle" && !result && <p className="text-graphite">Pick a slice and press Segment. Results appear here.</p>}
        </div>
        {result && live && (
          <>
            <dl className="figures divide-y divide-rule border-y border-rule text-sm">
              <Stat k="Lesion found" v={live.area ? "Yes" : "No"} />
              <Stat k="Predicted area" v={`${int(live.area)} px${result.stats.head_px ? ` (${pct(live.area / result.stats.head_px)} of head)` : ""}`} />
              {live.dice != null && <Stat k="Dice vs expert" v={fmt(live.dice)} strong />}
              <Stat k="Max probability" v={fmt(result.stats.max_probability, 2)} />
              {result.stats.mean_entropy_in_region != null && <Stat k="Entropy near lesion" v={`${fmt(result.stats.mean_entropy_in_region, 2)} bits`} />}
              <Stat k="Regions" v={String(result.stats.components)} hint="at the server's threshold" />
              <Stat k="Model" v={MODEL_SHORT[result.model] ?? result.model} />
              <Stat k="Server time" v={`${Math.round(result.timing_ms.total)} ms`} />
            </dl>
            {live.dice != null && live.dice < 0.5 && (
              <p className="border-l-2 border-caution pl-3 text-sm">
                The model disagrees with the expert here. This is the kind of failure the results page describes:
                look at whether the uncertainty map flags it. Often it does not.
              </p>
            )}
            {result.warnings.map((w) => (
              <p key={w} className="border-l-2 border-caution pl-3 text-sm">{w}</p>
            ))}
            <div className="flex flex-wrap gap-2">
              <Button variant="outline" size="sm" onClick={() => loaded && mask && exportPNG(loaded, mask, view)}>
                <FileImage aria-hidden="true" /> Save PNG
              </Button>
              <Button variant="outline" size="sm" onClick={() => loaded && mask && exportPDF(loaded, mask, view, result, live)}>
                <FileText aria-hidden="true" /> Save PDF report
              </Button>
              <Button variant="ghost" size="sm" onClick={clearResult}>
                <Trash2 aria-hidden="true" /> Delete result
              </Button>
            </div>
            <p className="text-xs text-graphite">Results are deleted from the server after 30 minutes, or now with Delete result.</p>
          </>
        )}
        <p className="border-t border-rule pt-4 text-xs text-graphite">
          Learning project. Not a medical device; not for diagnosis or treatment decisions.
        </p>
      </section>
    </div>
  );
}

function EmptyLightbox({ source }: { source: Source | null }) {
  const src = source?.kind === "demo" ? source.demo.image_url : source?.kind === "file" ? source.preview : null;
  return (
    <div className={cn("absolute inset-0 flex items-center justify-center", !src && "p-6")}>
      {src ? (
        // eslint-disable-next-line @next/next/no-img-element -- local preview / API image
        <img src={src} alt="Selected slice, not yet segmented" className="h-full w-full object-contain opacity-70" />
      ) : (
        <p className="max-w-xs text-center text-sm text-lightbox-text/75">Pick a demo slice or upload your own to begin.</p>
      )}
    </div>
  );
}

function Option({ id, label, hint, checked, disabled, onChange, swatch, light }: { id: string; label: string; hint?: string; checked: boolean; disabled?: boolean; onChange: (v: boolean) => void; swatch?: string; light?: boolean }) {
  return (
    <div className="flex items-start justify-between gap-3">
      <label htmlFor={id} className={cn("cursor-pointer", disabled && "cursor-not-allowed opacity-60")}>
        <span className="flex items-center gap-2">
          {swatch && <span className="inline-block h-0.5 w-4" style={{ background: swatch }} aria-hidden="true" />}
          {label}
        </span>
        {hint && <span className={cn("block text-xs", light ? "text-graphite" : "text-lightbox-text/70")}>{hint}</span>}
      </label>
      <Switch id={id} checked={checked} disabled={disabled} onCheckedChange={onChange} className={light ? "border-ink/30 bg-film-deep data-[state=checked]:border-cobalt data-[state=checked]:bg-cobalt" : undefined} />
    </div>
  );
}

function SliderRow({ label, value, min, max, step, onChange, display }: { label: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; display: string }) {
  return (
    <div>
      <div className="flex justify-between text-xs text-lightbox-text/75">
        <span>{label}</span>
        <span className="figures">{display}</span>
      </div>
      <Slider value={[value]} min={min} max={max} step={step} onValueChange={([v]) => onChange(v)} thumbLabel={label} />
    </div>
  );
}

function Stat({ k, v, hint, strong }: { k: string; v: string; hint?: string; strong?: boolean }) {
  return (
    <div className="flex items-baseline justify-between gap-3 py-2">
      <dt className="text-graphite">
        {k}
        {hint && <span className="block text-xs">{hint}</span>}
      </dt>
      <dd className={cn("text-right", strong && "font-semibold")}>{v}</dd>
    </div>
  );
}
