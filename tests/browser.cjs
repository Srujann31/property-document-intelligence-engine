/* Run against a freshly seeded server. Uses synthetic PDFs and Chromium. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require("playwright");

const root = path.resolve(__dirname, "..");
const url = process.env.REVIEW_URL || "http://127.0.0.1:8108";
const reports = path.join(root, "reports");
const demo = (name) => path.join(root, "data/demo", name);
const fixture = (name) => path.join(root, "data/pdfs", name);
const initial = ["deed.pdf", "tax.pdf", "survey.pdf"];

async function state(page) {
  const id = await page.evaluate(() => localStorage.getItem("document-intelligence-check"));
  const response = await page.request.get(url + "/api/case?case_id=" + id);
  assert.ok(response.ok());
  return response.json();
}

async function upload(page, files) {
  await page.locator('input[type="file"]').setInputFiles(files);
}

async function drop(page, paths) {
  const files = paths.map(filename => ({
    name: path.basename(filename),
    bytes: fs.readFileSync(filename).toString("base64"),
  }));
  const data = await page.evaluateHandle(entries => {
    const transfer = new DataTransfer();
    for (const file of entries) {
      const bytes = Uint8Array.from(atob(file.bytes), char => char.charCodeAt(0));
      transfer.items.add(new File([bytes], file.name, {type: "application/pdf"}));
    }
    return transfer;
  }, files);
  await page.locator(".drop-area").dispatchEvent("dragenter", {dataTransfer: data});
  await page.locator(".drop-area").dispatchEvent("drop", {dataTransfer: data});
  await data.dispose();
}

async function filesReady(page, ready, total) {
  await page.getByText(ready + " of " + total + " ready", {exact: true}).waitFor();
}

async function compare(page, count) {
  await page.getByRole("button", {name: "Compare documents", exact: true}).last().click();
  await page.getByRole("region", {name: "Comparison results"}).waitFor();
  assert.equal(await page.locator(".result-card").count(), count);
  assert.equal(new Set(await page.locator(".result-card").evaluateAll(cards => cards.map(card => card.dataset.pair))).size, count);
}

async function narrow(page) {
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
}

async function run() {
  const browser = await chromium.launch({executablePath: process.env.REVIEW_CHROME, headless: true});
  try {
    const page = await browser.newPage({viewport: {width: 1280, height: 850}});
    const errors = [];
    page.on("pageerror", error => errors.push(error));
    await page.goto(url);
    await page.getByRole("heading", {name: "Check property documents"}).waitFor();
    const input = page.locator('input[type="file"]');
    assert.equal(await input.getAttribute("accept"), ".pdf,application/pdf");
    assert.equal(await input.evaluate(item => item.multiple), true);

    // Hold the first request so all names and distinct queue states are observable.
    let release;
    const gate = new Promise(resolve => { release = resolve; });
    await page.route("**/api/uploads?*", async route => { await gate; await route.continue(); }, {times: 1});
    await page.evaluate(() => {
      window.pickerEvents = [];
      document.addEventListener("change", event => {
        if (event.target.matches('input[type="file"]')) window.pickerEvents.push(event.target.files.length);
      }, true);
    });
    const chooser = page.waitForEvent("filechooser");
    await page.getByRole("button", {name: "Choose PDFs", exact: true}).click();
    const picker = await chooser;
    assert.equal(picker.isMultiple(), true);
    await picker.setFiles(initial.map(demo));
    assert.deepEqual(await page.evaluate(() => window.pickerEvents), [3]);
    for (const filename of initial) await page.getByText(filename, {exact: true}).waitFor();
    await page.getByText("Reading", {exact: true}).waitFor();
    assert.equal(await page.getByText("Waiting", {exact: true}).count(), 2);
    release();
    await filesReady(page, 3, 3);
    const firstCase = await state(page);
    assert.deepEqual(firstCase.documents.map(doc => doc.source_name).sort(), initial.slice().sort());
    assert.ok(firstCase.documents.every(doc => doc.id.startsWith(firstCase.id + "-")));
    const firstId = firstCase.id;
    await page.screenshot({path: path.join(reports, "upload-multiple.png")});
    await compare(page, 3);
    const initialPairs = (await state(page)).pairs;
    const ids = new Set(firstCase.documents.map(doc => doc.id));
    assert.ok(initialPairs.every(pair => ids.has(pair.left) && ids.has(pair.right) && pair.left !== pair.right));
    await page.screenshot({path: path.join(reports, "comparison-results.png")});

    const target = page.locator(".result-card").filter({hasText: "survey.pdf"}).filter({hasText: "tax.pdf"});
    await page.setViewportSize({width: 390, height: 844});
    await narrow(page);
    await page.screenshot({path: path.join(reports, "comparison-mobile.png")});
    await page.setViewportSize({width: 1280, height: 850});
    await target.getByRole("button", {name: "See why"}).click();
    await page.getByRole("heading", {name: "See why", exact: true}).waitFor();
    await page.screenshot({path: path.join(reports, "evidence-desktop.png")});
    await page.setViewportSize({width: 390, height: 844});
    await narrow(page);
    await page.screenshot({path: path.join(reports, "evidence-mobile.png")});
    await page.getByRole("button", {name: /View Plot number in survey.pdf/}).click();
    await page.getByText("Page 2 of 2", {exact: true}).waitFor();
    await page.locator(".paper img").evaluate(img => img.decode());
    await page.locator(".highlight").first().waitFor();
    const offset = () => page.locator(".highlight").first().evaluate(element => {
      const box = element.getBoundingClientRect(), paper = element.parentElement.getBoundingClientRect();
      assertInside(box, paper);
      return (box.left - paper.left) / paper.width;
      function assertInside(box, paper) {
        if (box.left < paper.left || box.right > paper.right || box.top < paper.top || box.bottom > paper.bottom) {
          throw new Error("Highlight outside PDF page.");
        }
      }
    });
    const beforeZoom = await offset();
    await page.getByRole("button", {name: "Zoom in"}).click();
    assert.ok(Math.abs(await offset() - beforeZoom) < 0.001);
    await page.getByRole("button", {name: "Fit width"}).click();
    await narrow(page);
    await page.getByRole("button", {name: "Fix a reading mistake"}).click();
    await page.getByLabel("Corrected value").fill("17/2");
    await page.getByRole("button", {name: "Save correction"}).click();
    await page.getByText("Reading corrected. Comparisons have been updated.", {exact: true}).waitFor();
    await page.getByRole("button", {name: "Back to comparison", exact: true}).click();
    await page.getByRole("heading", {name: "What changed", exact: true}).waitFor();
    assert.match(await page.locator(".why-summary").innerText(), /Likely same property/);
    await page.getByRole("button", {name: "Back to results", exact: true}).click();
    assert.equal((await state(page)).id, firstId);

    await page.getByRole("button", {name: "Back to PDFs", exact: true}).click();
    await page.getByRole("button", {name: "Remove survey.pdf", exact: true}).click();
    let dialog = page.getByRole("dialog", {name: "Remove document?"});
    await dialog.getByText("survey.pdf", {exact: true}).waitFor();
    await dialog.getByRole("button", {name: "Cancel", exact: true}).click();
    assert.equal(await page.locator(".file-row").count(), 3);
    await page.getByRole("button", {name: "Remove survey.pdf", exact: true}).click();
    await dialog.getByRole("button", {name: "Remove document", exact: true}).click();
    await filesReady(page, 2, 2);
    assert.equal((await state(page)).pairs.length, 1);
    await compare(page, 1);
    await page.reload();
    await page.getByRole("region", {name: "Comparison results"}).waitFor();
    assert.equal(await page.locator(".result-card").count(), 1);
    const afterRemoval = await state(page);
    assert.equal(afterRemoval.id, firstId);
    assert.equal(afterRemoval.documents.length, 2);
    assert.equal(afterRemoval.pairs.length, 1);

    await page.getByRole("button", {name: "Start a new check", exact: true}).click();
    assert.equal(await page.locator(".file-row").count(), 0);
    await page.getByRole("button", {name: "Choose PDFs", exact: true}).waitFor();
    await page.screenshot({path: path.join(reports, "upload-mobile.png")});
    await narrow(page);
    const dropped = ["S01_digital.pdf", "S02_digital.pdf", "S03_digital.pdf"];
    await drop(page, dropped.map(fixture));
    await filesReady(page, 3, 3);
    const dropCheck = await state(page);
    assert.notEqual(dropCheck.id, firstId);
    assert.deepEqual(dropCheck.documents.map(doc => doc.source_name).sort(), dropped.slice().sort());
    await compare(page, 3);
    assert.equal(await page.getByText("Needs a closer look", {exact: true}).count(), 3);
    const addPicker = page.waitForEvent("filechooser");
    await page.getByRole("button", {name: "Add more PDFs", exact: true}).click();
    const secondChooser = await addPicker;
    assert.equal(secondChooser.isMultiple(), true);
    await secondChooser.setFiles([demo("deed.pdf"), demo("tax.pdf")]);
    await filesReady(page, 5, 5);
    assert.equal((await state(page)).id, dropCheck.id);
    for (const filename of dropped) await page.getByText(filename, {exact: true}).waitFor();
    assert.equal((await state(page)).documents.length, 5);
    await compare(page, 10);

    await page.getByRole("button", {name: "Start a new check", exact: true}).click();
    const counts = {};
    await page.route("**/api/uploads?*", async route => {
      const multipart = route.request().postDataBuffer().toString("latin1");
      const name = multipart.match(/filename="([^"]+)"/)[1];
      counts[name] = (counts[name] || 0) + 1;
      if (name === "neighbor.pdf" && counts[name] === 1) {
        await route.fulfill({status: 503, json: {detail: "Temporary read failure. Try again."}});
      } else await route.continue();
    });
    await upload(page, [demo("deed.pdf"), demo("tax.pdf"), demo("neighbor.pdf")]);
    await filesReady(page, 2, 3);
    await page.getByText("Temporary read failure. Try again.", {exact: true}).waitFor();
    await compare(page, 1);
    await page.getByText(/Excluded from the comparison: neighbor.pdf/).waitFor();
    await page.getByRole("button", {name: "Back to PDFs", exact: true}).click();
    await page.getByRole("button", {name: "Retry neighbor.pdf", exact: true}).click();
    await filesReady(page, 3, 3);
    assert.deepEqual(counts, {"deed.pdf": 1, "tax.pdf": 1, "neighbor.pdf": 2});
    assert.equal((await state(page)).documents.length, 3);
    await page.unroute("**/api/uploads?*");
    await compare(page, 3);

    await page.getByRole("button", {name: "View timeline", exact: true}).click();
    await page.getByRole("heading", {name: "Timeline", exact: true}).waitFor();
    assert.equal(await page.locator(".timeline-item").count(), 3);
    await page.getByRole("button", {name: "How it works", exact: true}).click();
    await page.getByText("LayoutLMv3 · Awaiting training", {exact: true}).waitFor();
    await page.getByLabel("Test set").selectOption("stress");
    assert.match(await page.getByRole("row", {name: /Extracted · logistic/}).innerText(), /31/);
    await page.getByRole("button", {name: "Close dialog", exact: true}).click();

    await page.getByRole("button", {name: "Start a new check", exact: true}).click();
    assert.equal(await page.locator(".file-row").count(), 0);
    await page.getByRole("button", {name: "Open a saved check", exact: true}).click();
    dialog = page.getByRole("dialog", {name: "Open a saved check"});
    await dialog.getByRole("button", {name: firstCase.title, exact: true}).click();
    await filesReady(page, 2, 2);
    assert.equal((await state(page)).id, firstId);
    await page.getByRole("button", {name: "Start a new check", exact: true}).click();
    await upload(page, [demo("deed.pdf")]);
    await filesReady(page, 1, 1);
    await page.getByText("Add one more PDF to compare.", {exact: true}).waitFor();
    await page.getByRole("button", {name: "Try sample documents", exact: true}).click();
    await filesReady(page, 5, 5);
    assert.equal((await state(page)).id, "fern-road");
    assert.deepEqual(errors, []);
    console.log("Browser passed: one picker event with three PDFs, three-file drop, append batch, isolated retry, removal and refresh, source correction, saved checks, timeline, evaluation, and mobile widths.");
  } finally {
    await browser.close();
  }
}

run().catch(error => { console.error(error); process.exitCode = 1; });

