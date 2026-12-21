/* Use with a freshly started local server. All uploaded inputs are fictional. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

const root = path.resolve(__dirname, "..");
const url = process.env.REVIEW_URL || "http://127.0.0.1:8000";
const screenshots = path.join(root, "reports", "engine-ui");
fs.mkdirSync(screenshots, {recursive: true});
const corpus = JSON.parse(fs.readFileSync(path.join(root, "data/labels/engine.json"), "utf-8"));
const rows = [
  corpus.records.find(row => row.property === "0-0" && row.type === "Sale deed"),
  corpus.records.find(row => row.property === "0-0" && row.type === "Property tax assessment"),
  corpus.records.find(row => row.property === "0-1" && row.type === "Sale deed"),
];

async function capture(page, name) {
  await page.evaluate(async () => { await document.fonts.ready; window.scrollTo(0, 0); });
  await page.screenshot({path: path.join(screenshots, name + ".png"), fullPage: true});
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), page.viewportSize().width);
}

async function run() {
  const browser = await chromium.launch({executablePath: process.env.REVIEW_CHROME});
  try {
    const page = await browser.newPage({viewport: {width: 1440, height: 900}});
    const errors = [];
    page.on("pageerror", error => errors.push(error));
    await page.goto(url);
    const names = ["fern-sale-deed.pdf", "fern-tax-assessment.pdf", "neighbor-sale-deed.pdf"];
    const selected = page.waitForEvent("filechooser");
    await page.getByRole("button", {name: "Choose PDFs", exact: true}).click();
    await (await selected).setFiles(rows.map((row, index) => ({name: names[index], mimeType: "application/pdf",
      buffer: fs.readFileSync(path.join(root, "data/engine", row.file))})));
    await page.getByText("3 of 3 ready", {exact: true}).waitFor();
    await page.getByRole("button", {name: "Compare documents", exact: true}).last().click();
    await page.getByRole("region", {name: "Comparison results"}).waitFor();
    assert.equal(await page.locator(".result-card").count(), 3);
    assert.equal(await page.locator(".updated").count(), 0);
    const id = await page.evaluate(() => localStorage.getItem("document-intelligence-check"));
    const state = await (await page.request.get(url + "/api/case?case_id=" + id)).json();
    const report = await (await page.request.get(url + "/api/engine-evaluation")).json();
    assert.ok(state.pairs.every(pair => pair.current.model_id === report.model.algorithm));
    assert.ok(state.pairs.some(pair => pair.current.decision !== "link"));
    await capture(page, "comparison");
    const positive = page.locator(".result-card").filter({hasText: names[0]}).filter({hasText: names[1]});
    await positive.getByRole("button", {name: "See why"}).click();
    await page.getByText(/Model score/).waitFor();
    await page.getByRole("rowheader", {name: "Property area", exact: true}).waitFor();
    await page.getByRole("rowheader", {name: /^Recorded owner/}).waitFor();
    await capture(page, "evidence");
    await page.getByRole("button", {name: /View Plot number in fern-sale-deed.pdf/}).click();
    await page.locator(".paper img").evaluate(image => image.decode());
    await page.locator(".highlight").first().waitFor();
    await capture(page, "highlight");
    await page.getByRole("button", {name: "Back to comparison", exact: true}).click();
    await page.getByRole("button", {name: "Back to results", exact: true}).click();

    await page.getByRole("button", {name: "Search documents", exact: true}).click();
    await page.getByLabel("Search query").fill("Fern Road");
    for (const mode of ["keyword", "semantic", "hybrid"]) {
      await page.getByLabel("Method").selectOption(mode);
      const searchResponse = page.waitForResponse(response => response.url().includes("/api/case/search") && response.ok());
      await page.getByRole("button", {name: "Search", exact: true}).click();
      const result = await (await searchResponse).json();
      assert.equal(result.method, mode);
      assert.ok(result.results.length && result.results.every(row => names.includes(row.name)));
    }
    await page.locator(".search-hit").first().waitFor();
    await capture(page, "search");
    await page.locator(".search-hit").first().getByRole("button", {name: "Open source"}).click();
    await page.getByRole("region", {name: "Source PDF"}).waitFor();
    await page.getByRole("button", {name: "Back to search", exact: true}).click();
    assert.equal(await page.getByLabel("Search query").inputValue(), "Fern Road");
    await page.setViewportSize({width: 390, height: 844});
    await capture(page, "search-mobile");
    await page.getByRole("button", {name: "Back to check", exact: true}).click();
    await page.getByRole("button", {name: "View timeline", exact: true}).click();
    assert.equal(await page.locator(".timeline-item").count(), 3);
    await page.getByRole("button", {name: "How it works", exact: true}).click();
    await page.getByRole("button", {name: "View engine evaluation"}).click();
    await page.getByRole("heading", {name: "Engine evaluation", exact: true}).waitFor();
    await page.getByRole("heading", {name: "Document search", exact: true}).waitFor();
    await page.setViewportSize({width: 1440, height: 900});
    await capture(page, "evaluation");
    await page.getByRole("button", {name: "Back to check", exact: true}).click();
    await page.getByRole("heading", {name: "Timeline", exact: true}).waitFor();
    assert.deepEqual(errors, []);
    console.log("Engine browser passed: supervised scores, field evidence, 3 search modes, source/back, timeline, evaluation and mobile.");
  } finally {
    await browser.close();
  }
}

run().catch(error => { console.error(error); process.exitCode = 1; });

