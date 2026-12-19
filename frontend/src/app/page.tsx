import Link from "next/link";

import { HeroSlice } from "@/components/hero-slice";
import { Button } from "@/components/ui/button";
import { fmt, pct, pm } from "@/lib/format";
import { median, results } from "@/lib/results";

const R = results.models.unet_resnet34;
const S = results.models.unet_scratch;
const D = results.comparison.dice;

const STEPS = [
  ["Decode", "Your slice becomes raw pixels. File names, EXIF and any other metadata are dropped before anything else happens."],
  ["Normalise", `Resized to ${R.serving.img_size} px and normalised exactly as during training, so the model sees what it learned from.`],
  ["Segment", "An ONNX export of the U-Net outputs a tumor probability for every pixel; 0.5 is the default cut-off."],
  ["Doubt", `${R.uncertainty.mc_samples} passes with dropout left on give a spread of answers. Where they disagree, the map lights up.`],
  ["Explain", "Grad-CAM shows which part of the image the deepest encoder layer leaned on. It is coarse, and the page says so."],
  ["Forget", "The pixels are deleted as soon as the model has read them; the result expires after 30 minutes."],
] as const;

export default function Home() {
  const medianDice = median(R.per_patient.map((p) => p.dice));
  const size = R.error_analysis.tumor_slices_by_size;
  const pos = R.error_analysis.tumor_slices_by_position;
  return (
    <>
      <section className="mx-auto grid max-w-6xl items-center gap-10 px-4 pb-16 pt-10 sm:px-6 md:pt-16 lg:grid-cols-[1.05fr_1fr] lg:gap-14">
        <div>
          <h1 className="display text-3xl sm:text-4xl">
            A U&#8209;Net reads one MRI slice and outlines the glioma.
          </h1>
          <p className="mt-6 max-w-prose text-lg text-graphite">
            NeuroSeg is a learning project. The model learned from 78 patients&rsquo; FLAIR scans and
            was tested on 16 it never saw. Try it on a held-out slice or your own image, then see
            exactly where it fails.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Button asChild size="lg">
              <Link href="/viewer">Open the viewer</Link>
            </Button>
            <Button asChild size="lg" variant="outline">
              <Link href="/insights">See where it fails</Link>
            </Button>
          </div>
          <p className="mt-8 max-w-prose border-l-2 border-caution pl-3 text-sm text-ink">
            Not a medical device. Nothing here is a diagnosis or should inform a clinical decision.
          </p>
        </div>
        <HeroSlice medianDice={medianDice} />
      </section>

      <section aria-labelledby="numbers" className="border-y border-rule bg-film-raised">
        <div className="mx-auto max-w-6xl px-4 py-14 sm:px-6">
          <h2 id="numbers" className="heading text-2xl">How well it works, on patients it never saw</h2>
          <p className="mt-3 max-w-prose text-graphite">
            Scores are per patient (all slices pooled), averaged over the {R.metrics.n_patients} test
            patients. Both models had a reduced CPU training budget; a GPU notebook reproduces the full run.
          </p>
          <div className="mt-8 overflow-x-auto">
            <table className="figures w-full min-w-[560px] border-collapse text-left text-sm">
              <caption className="sr-only">Test-set metrics, mean ± standard deviation across patients</caption>
              <thead>
                <tr className="border-b border-ink/30 text-graphite">
                  <th scope="col" className="py-2 pr-4 font-medium">Metric</th>
                  <th scope="col" className="py-2 pr-4 font-medium">ResNet34 U-Net</th>
                  <th scope="col" className="py-2 pr-4 font-medium">Scratch U-Net</th>
                  <th scope="col" className="py-2 font-medium">What it means</th>
                </tr>
              </thead>
              <tbody>
                <Row k="Dice" a={pm(R.metrics.dice)} b={pm(S.metrics.dice)} note="Overlap with the expert outline; 1 is perfect." strong />
                <Row k="Recall" a={pm(R.metrics.recall)} b={pm(S.metrics.recall)} note="Share of tumor pixels the model found." />
                <Row k="Precision" a={pm(R.metrics.precision)} b={pm(S.metrics.precision)} note="Share of flagged pixels that were tumor." />
                <Row k="False alarms" a={pct(R.metrics.fp_slice_rate.mean)} b={pct(S.metrics.fp_slice_rate.mean)} note="Tumor-free slices where it marked something." />
              </tbody>
            </table>
          </div>
          <p className="mt-6 max-w-prose text-sm text-graphite">
            Starting from ImageNet weights helped: +{fmt(D.mean_diff)} Dice (95% CI {fmt(D.ci95[0])} to{" "}
            {fmt(D.ci95[1])}, Wilcoxon p = {fmt(D.wilcoxon_p)}), better for {D.b_better_patients} of{" "}
            {D.n_patients} patients.
          </p>
        </div>
      </section>

      <section aria-labelledby="pipeline" className="mx-auto max-w-6xl px-4 py-16 sm:px-6">
        <h2 id="pipeline" className="heading text-2xl">What happens to a slice</h2>
        <ol className="mt-8 grid gap-x-10 gap-y-8 sm:grid-cols-2 lg:grid-cols-3">
          {STEPS.map(([title, body], i) => (
            <li key={title} className="grid grid-cols-[2.2rem_1fr] gap-x-2">
              <span className="display figures text-xl text-model" aria-hidden="true">{i + 1}</span>
              <div>
                <h3 className="heading text-lg">{title}</h3>
                <p className="mt-1.5 text-graphite">{body}</p>
              </div>
            </li>
          ))}
        </ol>
      </section>

      <section aria-labelledby="fails" className="mx-auto max-w-6xl px-4 sm:px-6">
        <div className="grid gap-10 rounded-[6px] border border-rule bg-film-raised p-6 sm:p-10 lg:grid-cols-[1fr_1.1fr]">
          <div>
            <h2 id="fails" className="heading text-2xl">Where it goes wrong</h2>
            <p className="mt-3 max-w-prose text-graphite">
              The average hides the failures that matter. They are listed on the results page,
              worst slices included.
            </p>
            <Button asChild variant="outline" className="mt-6">
              <Link href="/insights">Read the error analysis</Link>
            </Button>
          </div>
          <ul className="figures space-y-5">
            <Fact value={fmt(size[0].mean_dice, 2)} label={`Dice on small lesions (under 500 px). ${pct(size[0].missed_fraction, 0)} of them are missed entirely.`} />
            <Fact value={fmt(pos.edge.mean_dice, 2)} label={`Dice on the first and last fifth of a scan, against ${fmt(pos.middle.mean_dice, 2)} in the middle.`} />
            <Fact value={fmt(R.uncertainty.slice_spearman_entropy_vs_1_minus_dice.rho, 2)} label="Correlation between uncertainty and error per slice. Its worst misses are confident ones." />
          </ul>
        </div>
      </section>
    </>
  );
}

function Row({ k, a, b, note, strong }: { k: string; a: string; b: string; note: string; strong?: boolean }) {
  return (
    <tr className="border-b border-rule">
      <th scope="row" className="py-3 pr-4 font-medium">{k}</th>
      <td className={strong ? "py-3 pr-4 font-semibold" : "py-3 pr-4"}>{a}</td>
      <td className="py-3 pr-4 text-graphite">{b}</td>
      <td className="py-3 text-graphite">{note}</td>
    </tr>
  );
}

function Fact({ value, label }: { value: string; label: string }) {
  return (
    <li className="grid grid-cols-[5.5rem_1fr] items-baseline gap-4 border-b border-rule pb-5 last:border-0 last:pb-0">
      <span className="display text-2xl">{value}</span>
      <span className="text-graphite">{label}</span>
    </li>
  );
}
