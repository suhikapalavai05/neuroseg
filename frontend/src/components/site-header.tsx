"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { cn } from "@/lib/cn";

const NAV = [
  { href: "/viewer", label: "Viewer" },
  { href: "/insights", label: "Results" },
  { href: "/model", label: "Model card" },
];

export function SiteHeader() {
  const path = usePathname();
  return (
    <header className="border-b border-rule bg-film/90 backdrop-blur supports-[backdrop-filter]:bg-film/75 sticky top-0 z-40">
      <div className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-3 px-4 sm:px-6">
        <Link href="/" className="flex items-center gap-2.5" aria-label="NeuroSeg home">
          <Mark />
          <span className="heading text-[1.05rem]">NeuroSeg</span>
        </Link>
        <nav aria-label="Main">
          <ul className="flex items-center gap-0.5 sm:gap-2">
            {NAV.map((n) => {
              const active = path?.startsWith(n.href);
              return (
                <li key={n.href}>
                  <Link
                    href={n.href}
                    aria-current={active ? "page" : undefined}
                    className={cn(
                      "whitespace-nowrap rounded-[3px] px-1.5 py-1.5 text-[0.85rem] text-graphite transition-colors hover:text-ink sm:px-3 sm:text-sm",
                      active && "text-ink underline decoration-model decoration-2 underline-offset-[6px]",
                    )}
                  >
                    {n.label}
                  </Link>
                </li>
              );
            })}
          </ul>
        </nav>
      </div>
    </header>
  );
}

/** A slice outline with a contour inside: the product in one glyph. */
function Mark() {
  return (
    <svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true">
      <rect x="1" y="1" width="24" height="24" rx="3" fill="#0E1A24" />
      <ellipse cx="13" cy="13.5" rx="7.5" ry="9" fill="none" stroke="#8a9aa8" strokeWidth="1.4" />
      <path d="M11 9.5c2.6-1 5 .4 4.8 3-.2 2.4-2.8 3.4-4.6 2.3-1.7-1-1.9-4.5-.2-5.3z" fill="none" stroke="#E5426F" strokeWidth="1.6" />
    </svg>
  );
}
