// node shots.mjs <page.html> <name>: looks at a page at three widths, in light and dark, and asks axe about each one.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { chromium } from "playwright";

const axe = readFileSync("node_modules/axe-core/axe.min.js", "utf8");
const [given, name] = process.argv.slice(2), file = resolve(given);
const out = "shots";
const PIECE = 1500;
const browser = await chromium.launch();

async function photograph(page, label, width) {
  const height = await page.evaluate(() => document.documentElement.scrollHeight);
  for (let i = 0; i * PIECE < height; i++) {
    const clip = { x: 0, y: i * PIECE, width, height: Math.min(PIECE, height - i * PIECE) };
    await page.screenshot({ path: `${out}/${label}-${String(i).padStart(2, "0")}.png`, fullPage: true, clip });
  }
  return height;
}

for (const scheme of ["light", "dark"]) {
  for (const width of [360, 768, 1280]) {
    const context = await browser.newContext({ viewport: { width, height: 900 }, colorScheme: scheme, bypassCSP: true });
    const page = await context.newPage();
    const asked = [], said = [];
    page.on("request", (one) => { if (!one.url().startsWith("file://")) asked.push(one.url()); });
    page.on("console", (one) => said.push(one.text()));
    page.on("pageerror", (one) => said.push(String(one)));
    await page.goto(`file://${file}`);
    const height = await photograph(page, `${name}-${width}-${scheme}`, width);
    const wide = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
    // Closed parts are not looked at, so everything is open for axe.
    await page.evaluate(() => { for (const one of document.querySelectorAll("details")) one.open = true; });
    const over = await page.evaluate(() => {
      const box = (one) => one.getBoundingClientRect();
      const cut = [...document.querySelectorAll("caption")].filter((one) => {
        const words = document.createRange();
        words.selectNodeContents(one);
        return box(words).right > box(one.closest(".wide")).right + 1;
      });
      const pairs = [];
      for (const chart of document.querySelectorAll(".chart")) {
        const words = [...chart.querySelectorAll("text")];
        words.forEach((a, i) => { for (const b of words.slice(i + 1)) {
          const p = box(a), q = box(b);
          const wide = Math.min(p.right, q.right) - Math.max(p.left, q.left), high = Math.min(p.bottom, q.bottom) - Math.max(p.top, q.top);
          if (wide > 1 && high > 3) pairs.push(`${a.textContent} / ${b.textContent}`);
        } });
        for (const one of words) if (box(one).left < box(chart).left - 1 || box(one).right > box(chart).right + 1) pairs.push(`out of the chart: ${one.textContent}`);
      }
      return { cut: cut.length, pairs };
    });
    console.log(`${name} ${width} ${scheme}: ${over.cut} captions cut, ${over.pairs.length} words on others ${JSON.stringify(over.pairs.slice(0, 6))}`);
    await page.evaluate(axe);
    const found = await page.evaluate(async () => {
      const told = await window.axe.run(document, { resultTypes: ["violations", "incomplete"] });
      const short = (one) => ({ id: one.id, impact: one.impact, nodes: one.nodes.length, first: one.nodes[0].target.join(" "), why: one.nodes[0].failureSummary?.slice(0, 200) });
      return { version: told.testEngine.version, passes: told.passes.length, violations: told.violations.map(short), incomplete: told.incomplete.map(short) };
    });
    console.log(`${name} ${width} ${scheme}: axe ${found.version}, ${found.passes} rules passed, ${found.violations.length} violations, ${found.incomplete.length} to look at; ` +
      `${wide > 0 ? `${wide} px too wide` : "no sideways scroll"}; ${height} px high; ${asked.length} requests outside; ${said.length} messages`);
    for (const one of found.violations) console.log(`  VIOLATION ${JSON.stringify(one)}`);
    for (const one of found.incomplete) console.log(`  look at ${JSON.stringify(one)}`);
    for (const one of [...asked, ...said]) console.log(`  ${one}`);
    await context.close();
  }
}
// Without colour, and with the few colours that Windows leaves to those who ask for contrast.
for (const [label, options, style] of [["gray", {}, "html{filter:grayscale(1)}"], ["forced", { forcedColors: "active" }, ""]]) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, bypassCSP: true, ...options });
  const page = await context.newPage();
  await page.goto(`file://${file}`);
  if (style) await page.addStyleTag({ content: style });
  await photograph(page, `${name}-${label}`, 1280);
  await context.close();
}
await browser.close();
