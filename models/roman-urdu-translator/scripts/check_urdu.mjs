/**
 * Prove web/urdu.js romanises identically to urdu.py.
 *
 *   python scripts/check_urdu.py     # writes the cases + expected output
 *   node scripts/check_urdu.mjs      # runs them through the JS port
 *
 * A transliterator that is subtly wrong does not throw. It hands the model a
 * slightly different sentence, the model dutifully translates that, and the
 * bug looks like "the model is bad at Urdu script".
 */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import { Transliterator } from "../web/urdu.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, "..");

const spec = JSON.parse(readFileSync(join(ROOT, "web/model/urdu.json"), "utf8"));
const wordMap = JSON.parse(readFileSync(join(ROOT, "web/model/roman_urdu_map.json"), "utf8"));
const cases = JSON.parse(readFileSync(join(HERE, ".urdu-cases.json"), "utf8"));

const engine = new Transliterator(spec, wordMap);

let fails = 0;
for (const c of cases) {
  const detected = engine.hasUrdu(c.text);
  const normalized = engine.normalize(c.text);
  const romanised = engine.transliterate(normalized);

  const problems = [];
  if (detected !== c.hasUrdu) problems.push(`hasUrdu ${detected} != ${c.hasUrdu}`);
  if (normalized !== c.normalized)
    problems.push(`normalize ${JSON.stringify(normalized)} != ${JSON.stringify(c.normalized)}`);
  if (romanised !== c.romanised)
    problems.push(`romanise ${JSON.stringify(romanised)} != ${JSON.stringify(c.romanised)}`);

  if (problems.length) {
    fails += 1;
    if (fails <= 6) {
      console.log(`  ${JSON.stringify(c.text)}`);
      for (const p of problems) console.log(`     ${p}`);
    }
  }
}

console.log(`\n${cases.length} cases: ${cases.length - fails} match`);
if (fails) {
  console.error(`FAILED: ${fails} mismatches`);
  process.exit(1);
}
console.log("transliterator parity ok");
