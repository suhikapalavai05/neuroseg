import Link from "next/link";

export default function NotFound() {
  return (
    <div className="mx-auto max-w-xl px-4 py-24 text-center">
      <h1 className="display text-3xl">No such page</h1>
      <p className="mt-4 text-graphite">The address does not match anything here.</p>
      <Link href="/" className="link mt-6 inline-block">Go to the start page</Link>
    </div>
  );
}
