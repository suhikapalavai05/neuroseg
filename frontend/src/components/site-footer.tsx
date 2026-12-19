import Link from "next/link";

export function SiteFooter() {
  return (
    <footer className="mt-24 border-t border-rule bg-film-deep/60">
      <div className="mx-auto grid max-w-6xl gap-8 px-4 py-10 text-sm text-graphite sm:px-6 md:grid-cols-[1.4fr_1fr]">
        <div className="space-y-3">
          <p className="max-w-prose text-ink">
            <strong className="font-semibold">NeuroSeg is a learning project, not a medical device.</strong>{" "}
            Its outputs are not a diagnosis and must not be used for any clinical decision.
          </p>
          <p className="max-w-prose">
            Images: LGG MRI Segmentation dataset (Buda et al., 2019; TCGA-LGG via The Cancer
            Imaging Archive), CC BY-NC-SA 4.0. Uploaded slices are reduced to pixels, all metadata is
            dropped, and results are deleted after 30 minutes.
          </p>
        </div>
        <ul className="flex flex-wrap gap-x-5 gap-y-2 md:justify-end">
          <li><Link className="link" href="/viewer">Viewer</Link></li>
          <li><Link className="link" href="/insights">Results</Link></li>
          <li><Link className="link" href="/model">Model card</Link></li>
          <li><a className="link" href="/api/docs">API docs</a></li>
        </ul>
      </div>
    </footer>
  );
}
