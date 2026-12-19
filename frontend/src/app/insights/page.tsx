import type { Metadata } from "next";
import Image from "next/image";

import { PatientDumbbell, SizeBins, TrainingCurves } from "@/components/insights/charts";
import { fmt, pct, pm } from "@/lib/format";
import { results } from "@/lib/results";

export const metadata: Metadata = {
  title: "Results",
  description: "Test-set results, error analysis, uncertainty and Grad-CAM for the NeuroSeg U-Nets.",
};

const R = results.models.unet_resnet34;
const S = results.models.unet_scratch;

export default function InsightsPage() {
  const ea = R.error_analysis;
  const u = R.uncertainty;
  const sp = u.slice_spearman_entropy_vs_1_minus_dice;
  return (
    <div className="mx-auto max-w-6xl px-4 py-10 sm:px-6">
      <header className="max-w-3xl">
        <h1 className="display text-3xl">Results, failures included</h1>
        <p className="mt-4 text-lg text-graphite">
          Every number here comes from {R.metrics.n_patients} test patients the models never saw during
          training or model selection, scored per patient against the expert masks at full 256 px
          resolution. Both models were trained on a reduced CPU budget (12 epochs at 128 px).
        </p>
      </header>

      <nav aria-label="On this page" className="mt-8 flex flex-wrap gap-x-5 gap-y-2 text-sm">
        <a className="link" href="#comparison">Pretrained vs scratch</a>
        <a className="link" href="#errors">Error analysis</a>
        <a className="link" href="#uncertainty">Uncertainty</a>
        <a className="link" href="#training">Training</a>
      </nav>

      <section id="comparison" aria-labelledby="comparison-h" className="mt-12 scroll-mt-20">
        <h2 id="comparison-h" className="heading text-2xl">Pretrained encoder vs training from scratch</h2>
        <p className="mt-3 max-w-prose text-graphite">
          Same data, split, loss and budget. The ImageNet-initialised encoder raised mean Dice from{" "}
          {pm(S.metrics.dice)} to {pm(R.metrics.dice)}, and its results vary far less between patients.
        </p>
        <div className="mt-6"><PatientDumbbell a={S} b={R} /></div>
      </section>

      <section id="errors" aria-labelledby="errors-h" className="mt-16 scroll-mt-20">
        <h2 id="errors-h" className="heading text-2xl">Where the ResNet34 U-Net fails</h2>
        <div className="mt-6 grid gap-6 lg:grid-cols-[1.2fr_1fr]">
          <SizeBins m={R} />
          <dl className="figures space-y-5 self-start rounded-[6px] border border-rule bg-film-raised p-6">
            <Item k="Edge of the scan" v={`Dice ${fmt(ea.tumor_slices_by_position.edge.mean_dice, 2)}`} d={`Lesions in the first or last fifth of a scan (${ea.tumor_slices_by_position.edge.n} slices) score ${fmt(ea.tumor_slices_by_position.edge.mean_dice, 2)}, against ${fmt(ea.tumor_slices_by_position.middle.mean_dice, 2)} in the middle.`} />
            <Item k="False alarms" v={pct(ea.empty_slices.fp_slice_rate)} d={`${ea.empty_slices.fp_slices} of ${ea.empty_slices.n} tumor-free slices get a predicted region (median ${ea.empty_slices.median_fp_px} px).`} />
            <Item k="Worst 20 slices" v={`${ea.worst.kinds.missed ?? 0} missed`} d={`${ea.worst.kinds["false positive"] ?? 0} are false alarms and ${ea.worst.kinds.partial ?? 0} partial; ${ea.worst.edge_slice} of the 20 sit at the edge of a scan.`} />
          </dl>
        </div>
        <figure className="mt-6 overflow-hidden rounded-[6px] bg-lightbox p-3 sm:p-4">
          <Image src="/figures/worst20_resnet34.webp" alt="Grid of the 20 test slices with the largest error. Green outlines are expert masks, red are model predictions; most are lesions the model missed entirely or bright regions it flagged on tumor-free slices." width={1600} height={1000} className="h-auto w-full" sizes="(min-width: 1152px) 1100px, 94vw" />
          <figcaption className="mt-3 text-sm text-lightbox-text/80">
            The 20 slices with the most wrong pixels. Green is the expert outline, red is the model.
          </figcaption>
        </figure>
      </section>

      <section id="uncertainty" aria-labelledby="unc-h" className="mt-16 scroll-mt-20">
        <h2 id="unc-h" className="heading text-2xl">Does uncertainty point at the mistakes?</h2>
        <div className="mt-4 grid gap-8 lg:grid-cols-[1fr_1fr]">
          <div className="max-w-prose space-y-4 text-graphite">
            <p>
              With dropout left on, the model is run {u.mc_samples} times and the spread of its answers is
              measured as predictive entropy.
            </p>
            <p>
              <strong className="text-ink">At pixel level, mostly yes.</strong> Entropy separates wrong
              pixels from right ones with an AUROC of {fmt(u.pixel_auroc_entropy_vs_error, 2)} across{" "}
              {(u.pixel_sample_size / 1e6).toFixed(1)} million sampled pixels. Nearly all of that is the
              lesion border, where any outline is uncertain.
            </p>
            <p>
              <strong className="text-ink">At slice level, no.</strong> The correlation between a slice&rsquo;s
              uncertainty and its error is {fmt(sp.rho, 2)} (Spearman, p = {fmt(sp.p, 2)}, {sp.n_slices} tumor
              slices). The worst failures are lesions predicted as background with near-zero entropy:
              the model is confidently wrong. The uncertainty layer in the viewer shows where outlines
              are shaky, not whether to trust a slice.
            </p>
            <p>
              Averaging the samples or the flipped image changes Dice by under 0.005 (MC mean{" "}
              {pm(u.dice_mc_mean)}; flip averaging {pm(R.tta.dice)}).
            </p>
          </div>
          <dl className="figures grid grid-cols-2 gap-px self-start overflow-hidden rounded-[6px] border border-rule bg-rule text-sm">
            <Cell k="Pixel AUROC, entropy vs error" a={fmt(u.pixel_auroc_entropy_vs_error, 3)} b={fmt(S.uncertainty.pixel_auroc_entropy_vs_error, 3)} />
            <Cell k="Slice Spearman ρ" a={fmt(sp.rho, 2)} b={fmt(S.uncertainty.slice_spearman_entropy_vs_1_minus_dice.rho, 2)} />
            <Cell k="Calibration error (ECE)" a={fmt(u.ece_deterministic, 4)} b={fmt(S.uncertainty.ece_deterministic, 4)} />
            <Cell k="Dice, MC-dropout mean" a={fmt(u.dice_mc_mean.mean)} b={fmt(S.uncertainty.dice_mc_mean.mean)} />
          </dl>
        </div>
        <figure className="mt-8 overflow-hidden rounded-[6px] bg-lightbox p-3 sm:p-4">
          <Image src="/figures/explain_resnet34.webp" alt="Four test slices in rows: two failures with Dice 0 and two successes. Columns show the image with the expert mask, the prediction, the uncertainty map and the Grad-CAM map. The failures show almost no uncertainty and diffuse Grad-CAM." width={1200} height={1248} className="mx-auto h-auto w-full max-w-3xl" sizes="(min-width: 800px) 768px, 94vw" />
          <figcaption className="mx-auto mt-3 max-w-3xl text-sm text-lightbox-text/80">
            Top two rows: confident misses, with an empty prediction, flat uncertainty and diffuse Grad-CAM.
            Bottom two rows: good segmentations, where uncertainty traces the border and Grad-CAM peaks
            on the lesion. Grad-CAM comes from a 4 × 4 feature map, so it is coarse by construction.
          </figcaption>
        </figure>
      </section>

      <section id="training" aria-labelledby="training-h" className="mt-16 scroll-mt-20">
        <h2 id="training-h" className="heading text-2xl">Training</h2>
        <div className="mt-6"><TrainingCurves a={S} b={R} /></div>
        <p className="mt-4 max-w-prose text-sm text-graphite">
          The full recipe (256 px, 30 epochs) runs on a GPU with the notebook in{" "}
          <code className="text-ink">ml/notebooks/02_full_training_gpu.ipynb</code>; it has not been run for
          these numbers.
        </p>
      </section>
    </div>
  );
}

function Item({ k, v, d }: { k: string; v: string; d: string }) {
  return (
    <div className="border-b border-rule pb-5 last:border-0 last:pb-0">
      <dt className="flex items-baseline justify-between gap-3">
        <span className="heading">{k}</span>
        <span className="display text-xl">{v}</span>
      </dt>
      <dd className="mt-1 text-sm text-graphite">{d}</dd>
    </div>
  );
}

function Cell({ k, a, b }: { k: string; a: string; b: string }) {
  return (
    <div className="col-span-2 grid grid-cols-[1fr_auto_auto] items-baseline gap-4 bg-film-raised px-4 py-3">
      <dt className="text-graphite">{k}</dt>
      <dd className="font-semibold" aria-label={`ResNet34 ${a}`}><span className="sr-only">ResNet34 </span>{a}</dd>
      <dd className="text-graphite"><span className="sr-only">Scratch </span>{b}</dd>
    </div>
  );
}
