import type { Metadata } from "next";

import { ViewerApp } from "@/components/viewer/viewer-app";

export const metadata: Metadata = {
  title: "Viewer",
  description: "Segment a held-out MRI slice or your own image, with uncertainty and Grad-CAM layers.",
};

export default function ViewerPage() {
  return (
    <>
      <h1 className="sr-only">Segmentation viewer</h1>
      <ViewerApp />
    </>
  );
}
