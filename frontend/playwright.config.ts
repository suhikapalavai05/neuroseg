import { defineConfig, devices } from "@playwright/test";

// The API is mocked in the tests (see e2e/fixtures, captured from the real service), so this
// runs in CI without the model files. Start the production build with `npm run build` first.
export default defineConfig({
  testDir: "e2e",
  timeout: 30_000,
  retries: process.env.CI ? 1 : 0,
  use: { baseURL: "http://localhost:3100", trace: "retain-on-failure" },
  webServer: {
    command: "npx next start -p 3100",
    url: "http://localhost:3100",
    reuseExistingServer: !process.env.CI,
    env: { NEUROSEG_API_URL: "http://127.0.0.1:9" },
  },
  projects: [
    { name: "desktop", use: { ...devices["Desktop Chrome"] } },
    { name: "mobile", use: { ...devices["Pixel 7"] } },
  ],
});
