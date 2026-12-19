import Image from "next/image";

import { heroData } from "@/lib/results";

/**
 * The landing page's one orchestrated moment: the expert's outline, then the model's, trace in.
 * Pure CSS (pathLength=1 + stroke-dashoffset); prefers-reduced-motion shows the final frame.
 */
export function HeroSlice({ medianDice }: { medianDice: number }) {
  const s = heroData.size;
  return (
    <figure className="on-lightbox relative overflow-hidden rounded-[6px] bg-lightbox p-3 text-lightbox-text shadow-[0_30px_60px_-30px_rgba(14,26,36,0.6)] sm:p-4">
      <div className="relative aspect-square w-full overflow-hidden rounded-[3px]">
        <Image
          src="/hero/slice.webp"
          alt="Axial FLAIR MRI slice from a held-out test patient, with a large bright lesion in the left frontal lobe."
          fill
          priority
          sizes="(min-width: 1024px) 480px, 92vw"
          className="object-cover"
        />
        <svg viewBox={`0 0 ${s} ${s}`} className="absolute inset-0 h-full w-full" aria-hidden="true">
          <path d={heroData.expert} pathLength={1} className="trace" style={{ animationDelay: "0.3s" }} fill="none" stroke="#2FBF84" strokeWidth={2} strokeLinejoin="round" />
          {/* The model outline is dashed (identity is not colour-only), so it is revealed through an
              animated mask: a dash-offset trace on the path itself would overwrite its dash pattern. */}
          <mask id="model-reveal" maskUnits="userSpaceOnUse">
            <path d={heroData.model} pathLength={1} className="trace" style={{ animationDelay: "1.5s" }} fill="none" stroke="#fff" strokeWidth={5} />
          </mask>
          <path d={heroData.model} fill="none" stroke="#E5426F" strokeWidth={1.6} strokeDasharray="3 2.2" strokeLinejoin="round" mask="url(#model-reveal)" />
        </svg>
      </div>
      <figcaption className="mt-3 grid gap-2 text-xs sm:grid-cols-[auto_auto_1fr] sm:items-center sm:gap-5">
        <span className="flex items-center gap-2">
          <svg width="22" height="6" aria-hidden="true"><line x1="0" y1="3" x2="22" y2="3" stroke="#2FBF84" strokeWidth="2" /></svg>
          Expert outline
        </span>
        <span className="flex items-center gap-2">
          <svg width="22" height="6" aria-hidden="true"><line x1="0" y1="3" x2="22" y2="3" stroke="#E5426F" strokeWidth="2" strokeDasharray="4 3" /></svg>
          Model outline
        </span>
        <span className="figures text-lightbox-text/70 sm:text-right">
          Dice {heroData.dice.toFixed(2)} on this slice, one of its best. Median per patient: {medianDice.toFixed(2)}.
        </span>
      </figcaption>
    </figure>
  );
}
