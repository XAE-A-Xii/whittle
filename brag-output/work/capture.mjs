// Capture video.html frame by frame with the installed Chrome.
//   node capture.mjs stills 1.2 4.4 ...   -> stills/t_<time>.jpg
//   node capture.mjs full                 -> frames/f_00000.jpg … (30 fps, 20 s)
import { chromium } from "playwright-core";
import { mkdirSync } from "node:fs";
import { fileURLToPath } from "node:url";
import path from "node:path";

const here = path.dirname(fileURLToPath(import.meta.url));
const [mode, ...times] = process.argv.slice(2);
const FPS = 30, DURATION = Number(process.env.DURATION || 20);
const VIDEO = process.env.VIDEO || "video.html", OUT = process.env.OUT || "frames", STILLS = process.env.STILLS || "stills";

const browser = await chromium.launch({ executablePath: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" });
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } });
await page.goto("file://" + path.join(here, VIDEO));
await page.evaluate(() => document.fonts.ready);

async function shot(t, file) {
  await page.evaluate((t) => window.render(t), t);
  await page.evaluate(() => document.fonts.ready);
  await page.screenshot({ path: file, type: "jpeg", quality: 92 });
}

if (mode === "stills") {
  mkdirSync(path.join(here, STILLS), { recursive: true });
  for (const t of times) await shot(Number(t), path.join(here, STILLS, `t_${t}.jpg`));
} else {
  mkdirSync(path.join(here, OUT), { recursive: true });
  for (let f = 0; f < FPS * DURATION; f++) {
    await shot(f / FPS, path.join(here, OUT, `f_${String(f).padStart(5, "0")}.jpg`));
    if (f % 60 === 0) process.stdout.write(`${f / FPS}s `);
  }
}
await browser.close();
console.log("\ndone");
