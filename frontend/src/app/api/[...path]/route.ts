// Same-origin proxy to the FastAPI service. The target is read at runtime, so one image works
// in docker-compose (http://api:8000) and locally (http://localhost:8000).
import type { NextRequest } from "next/server";

export const dynamic = "force-dynamic";
export const runtime = "nodejs";

const TARGET = (process.env.NEUROSEG_API_URL ?? "http://localhost:8000").replace(/\/$/, "");
const PASS_REQUEST = ["content-type", "content-length", "x-request-id", "accept"];
const PASS_RESPONSE = [
  "content-type",
  "cache-control",
  "retry-after",
  "x-request-id",
  "x-ratelimit-remaining",
];

async function proxy(req: NextRequest, { params }: { params: { path: string[] } }) {
  const path = params.path.map(encodeURIComponent).join("/");
  const url = `${TARGET}/api/${path}${req.nextUrl.search}`;
  const headers = new Headers();
  for (const h of PASS_REQUEST) {
    const v = req.headers.get(h);
    if (v) headers.set(h, v);
  }
  const fwd = req.headers.get("x-forwarded-for") ?? req.ip;
  if (fwd) headers.set("x-forwarded-for", fwd);

  let upstream: Response;
  try {
    upstream = await fetch(url, {
      method: req.method,
      headers,
      body: req.method === "GET" || req.method === "HEAD" ? undefined : req.body,
      // @ts-expect-error -- required by Node fetch for streamed request bodies
      duplex: "half",
      cache: "no-store",
      redirect: "manual",
    });
  } catch {
    return Response.json({ detail: "api unavailable" }, { status: 502 });
  }
  const out = new Headers();
  for (const h of PASS_RESPONSE) {
    const v = upstream.headers.get(h);
    if (v) out.set(h, v);
  }
  return new Response(upstream.body, { status: upstream.status, headers: out });
}

export { proxy as GET, proxy as POST, proxy as DELETE };
