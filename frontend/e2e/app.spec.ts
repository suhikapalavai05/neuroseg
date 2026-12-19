import { expect, test, type Page } from "@playwright/test";
import fs from "node:fs";
import path from "node:path";

const fx = (f: string) => fs.readFileSync(path.join(__dirname, "fixtures", f));

async function mockApi(page: Page, opts: { failSegment?: number } = {}) {
  await page.route("**/api/demo", (r) => r.fulfill({ contentType: "application/json", body: fx("demo.json") }));
  await page.route("**/api/models", (r) => r.fulfill({ contentType: "application/json", body: fx("models.json") }));
  await page.route("**/api/demo/*/image.png", (r) => {
    const id = r.request().url().match(/case-\d+/)![0];
    return r.fulfill({ contentType: "image/png", body: fx(`${id}.png`) });
  });
  await page.route("**/api/segment", (r) =>
    opts.failSegment
      ? r.fulfill({ status: opts.failSegment, contentType: "application/json", body: JSON.stringify({ detail: "rate limit exceeded" }), headers: { "Retry-After": "30" } })
      : r.fulfill({ status: 202, contentType: "application/json", body: JSON.stringify({ job_id: "a".repeat(32), status: "queued", status_url: "", result_url: "", expires_in_s: 1800 }) }),
  );
  await page.route("**/api/jobs/*", (r) =>
    r.request().method() === "DELETE"
      ? r.fulfill({ status: 204 })
      : r.fulfill({ contentType: "application/json", body: JSON.stringify({ job_id: "a".repeat(32), status: "done", model: "unet_resnet34", source: "demo:case-01", created_at: 0, started_at: 0, finished_at: 1, queue_position: null, error: null }) }),
  );
  await page.route("**/api/results/*", (r) => r.fulfill({ contentType: "application/json", body: fx("result.json") }));
}

test("landing page states what it is and what it is not", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toContainText("outlines the glioma");
  await expect(page.getByText("Not a medical device").first()).toBeVisible();
  await expect(page.getByRole("table")).toContainText("0.738");
});

test("viewer segments a demo slice and compares with the expert", async ({ page }) => {
  await mockApi(page);
  await page.goto("/viewer");
  await page.getByRole("button", { name: /Large lesion/ }).click();
  await page.getByRole("button", { name: "Segment this slice" }).click();
  await expect(page.getByText("Dice vs expert")).toBeVisible();
  const canvas = page.getByRole("img", { name: /model's outline/ });
  await expect(canvas).toBeVisible();

  // threshold is re-applied in the browser: raising it shrinks the predicted area
  const area = page.locator("dt", { hasText: "Predicted area" }).locator("xpath=following-sibling::dd");
  const before = await area.textContent();
  const thumb = page.getByRole("slider", { name: "Threshold" });
  await thumb.focus();
  for (let i = 0; i < 40; i++) await page.keyboard.press("ArrowRight");
  await expect(area).not.toHaveText(before ?? "");

  await page.getByRole("tab", { name: "Uncertainty" }).click();
  await expect(page.getByText("Uncertainty (entropy)")).toBeVisible();

  const download = page.waitForEvent("download");
  await page.getByRole("button", { name: "Save PNG" }).click();
  expect((await download).suggestedFilename()).toMatch(/^neuroseg-\d+\.png$/);
});

test("viewer explains a rate-limit error in plain words", async ({ page }) => {
  await mockApi(page, { failSegment: 429 });
  await page.goto("/viewer");
  await page.getByRole("button", { name: "Segment this slice" }).click();
  await expect(page.getByRole("alert").filter({ hasText: "Too many requests" })).toBeVisible();
});

test("results and model card pages render their key facts", async ({ page }) => {
  await page.goto("/insights");
  await expect(page.getByRole("heading", { name: "Does uncertainty point at the mistakes?" })).toBeVisible();
  await page.goto("/model");
  await expect(page.getByText("Educational project. Not a medical device.")).toBeVisible();
});

test("no horizontal overflow on any page", async ({ page }) => {
  for (const p of ["/", "/viewer", "/insights", "/model"]) {
    await page.goto(p);
    const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    expect(overflow, p).toBeLessThanOrEqual(0);
  }
});
