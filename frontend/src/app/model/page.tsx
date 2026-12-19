import type { Metadata } from "next";

import { fmt, int, pct, pm } from "@/lib/format";
import { results } from "@/lib/results";

export const metadata: Metadata = {
  title: "Model card",
  description: "What the NeuroSeg models are, how they were trained and evaluated, and what they must not be used for.",
};

const R = results.models.unet_resnet34;
const S = results.models.unet_scratch;

export default function ModelPage() {
  const par = R.serving.parity;
  return (
    <article className="mx-auto max-w-3xl px-4 py-10 sm:px-6">
      <h1 className="display text-3xl">Model card</h1>
      <p className="mt-4 text-lg text-graphite">
        Two U-Nets that outline FLAIR abnormality from lower-grade gliomas on single axial MRI slices.
      </p>

      <aside className="mt-8 border-l-4 border-caution bg-[#FFF4E0] p-4 text-ink" aria-label="Intended use">
        <p className="font-semibold">Educational project. Not a medical device.</p>
        <p className="mt-1">
          The models are not validated for any clinical purpose. Do not use them, or anything derived from
          them, for diagnosis, treatment planning, triage or any decision about a person&rsquo;s care.
        </p>
      </aside>

      <Section title="Models">
        <table className="figures w-full text-left text-sm">
          <caption className="sr-only">Model specifications</caption>
          <thead>
            <tr className="border-b border-ink/30 text-graphite">
              <th scope="col" className="py-2 pr-4 font-medium"></th>
              <th scope="col" className="py-2 pr-4 font-medium">ResNet34 U-Net (served by default)</th>
              <th scope="col" className="py-2 font-medium">Scratch U-Net (baseline)</th>
            </tr>
          </thead>
          <tbody>
            <Tr k="Encoder" a="ResNet34, ImageNet weights" b="4-level conv encoder, random init" />
            <Tr k="Parameters" a={`${(R.serving.params / 1e6).toFixed(1)} M`} b={`${(S.serving.params / 1e6).toFixed(1)} M`} />
            <Tr k="Input" a={`${R.serving.img_size} × ${R.serving.img_size} × 3, ImageNet-normalised`} b="same" />
            <Tr k="Best epoch" a={`${R.serving.checkpoint_epoch} of 12`} b={`${S.serving.checkpoint_epoch} of 12`} />
            <Tr k="ONNX size" a={`${R.serving.onnx_mb} MB`} b={`${S.serving.onnx_mb} MB`} />
            <Tr k="Test Dice per patient" a={pm(R.metrics.dice)} b={pm(S.metrics.dice)} />
            <Tr k="Recall / precision" a={`${fmt(R.metrics.recall.mean)} / ${fmt(R.metrics.precision.mean)}`} b={`${fmt(S.metrics.recall.mean)} / ${fmt(S.metrics.precision.mean)}`} />
          </tbody>
        </table>
      </Section>

      <Section title="Data">
        <p>
          LGG MRI Segmentation (Buda et al., 2019), drawn from TCGA-LGG via The Cancer Imaging Archive:
          110 patients with lower-grade glioma, 3,929 slices with pre-contrast, FLAIR and post-contrast
          channels, and manual masks of the FLAIR abnormality. Split by patient into 78 training, 16
          validation and 16 test patients, stratified by tumor burden, so no patient appears in two splits.
          Licensed CC BY-NC-SA 4.0: non-commercial use only.
        </p>
      </Section>

      <Section title="Training">
        <p>
          Dice + binary cross-entropy loss, AdamW, one-cycle schedule, flips, small rotations, elastic and
          brightness/contrast augmentation, fixed seeds. Because this was trained on a laptop CPU, the
          recipe was reduced to 128 px, 12 epochs and half of the tumor-free slices. The full 256 px recipe is
          in a GPU notebook and has not been run for these numbers.
        </p>
      </Section>

      <Section title="Known limitations">
        <ul className="list-disc space-y-2 pl-5">
          <li>Small lesions: Dice {fmt(R.error_analysis.tumor_slices_by_size[0].mean_dice, 2)} below 500 px, with {pct(R.error_analysis.tumor_slices_by_size[0].missed_fraction, 0)} missed entirely.</li>
          <li>Edge slices: Dice {fmt(R.error_analysis.tumor_slices_by_position.edge.mean_dice, 2)} in the outer fifth of a scan, against {fmt(R.error_analysis.tumor_slices_by_position.middle.mean_dice, 2)} in the middle.</li>
          <li>Uncertainty does not flag bad slices (Spearman ρ = {fmt(R.uncertainty.slice_spearman_entropy_vs_1_minus_dice.rho, 2)}); the worst errors are confident.</li>
          <li>One dataset, one disease, one label definition, five TCGA institutions: no evidence it generalises to other scanners, protocols, sequences or pathologies.</li>
          <li>Grayscale uploads are copied into three channels, which the model never saw in training; the viewer warns when that happens.</li>
          <li>{R.metrics.n_patients} test patients give wide confidence intervals.</li>
        </ul>
      </Section>

      <Section title="Serving and verification">
        <p>
          The API runs an ONNX export of each model with ONNX Runtime. A second graph keeps dropout on for
          the uncertainty samples, and Grad-CAM runs a <code>torch.export</code> program with autograd. The
          export is checked against PyTorch on real test slices:
        </p>
        <ul className="figures mt-3 list-disc space-y-1 pl-5">
          <li>Largest probability difference, ONNX vs PyTorch: {Number(par.max_abs_prob_diff_onnx_vs_torch).toExponential(1)}</li>
          <li>Mask agreement: {pct(Number(par.mask_agreement_onnx_vs_torch), 2)}</li>
          <li>Uncertainty graph is stochastic: {par.mc_graph_is_stochastic ? "yes" : "no"}</li>
          <li>Largest Grad-CAM difference, exported vs eager: {Number(par.max_abs_cam_diff_exported_vs_eager).toFixed(1)}</li>
        </ul>
      </Section>

      <Section title="Privacy">
        <p>
          Uploads are decoded straight to pixels, so EXIF and any other metadata are discarded. The original
          file is never written to disk. The pixels are deleted the moment the worker reads them, and results
          expire after 30 minutes or when you delete them. Logs hold no file names, images or IP addresses.
        </p>
      </Section>

      <p className="mt-10 text-sm text-graphite">
        Test set: {R.metrics.n_patients} patients, {int(R.metrics.slice_level.n_slices)} slices,{" "}
        {int(R.metrics.slice_level.n_tumor_slices)} with tumor.
      </p>
    </article>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="mt-12">
      <h2 className="heading text-xl">{title}</h2>
      <div className="mt-3 leading-relaxed text-ink/90">{children}</div>
    </section>
  );
}

function Tr({ k, a, b }: { k: string; a: string; b: string }) {
  return (
    <tr className="border-b border-rule">
      <th scope="row" className="py-2.5 pr-4 font-medium">{k}</th>
      <td className="py-2.5 pr-4">{a}</td>
      <td className="py-2.5 text-graphite">{b}</td>
    </tr>
  );
}
