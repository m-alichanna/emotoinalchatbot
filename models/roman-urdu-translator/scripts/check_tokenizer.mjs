/**
 * Prove the JavaScript tokenizer agrees with the Rust one.
 *
 *   python scripts/check_tokenizer.py       # writes the cases + expected ids
 *   node scripts/check_tokenizer.mjs        # encodes them here and compares
 *
 * A tokenizer that is subtly wrong does not throw. It produces slightly
 * different ids, the model decodes something slightly odd, and the bug looks
 * like "the model is a bit worse in the browser". So the JS port is checked
 * against the reference on every string rather than spot-checked, and any
 * disagreement is a hard failure.
 */

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

import { Tokenizer } from "../web/tokenizer.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, "..");

const spec = JSON.parse(readFileSync(join(ROOT, "web/model/tokenizer.json"), "utf8"));
const cases = JSON.parse(readFileSync(join(HERE, ".tokenizer-cases.json"), "utf8"));

const tokenizer = new Tokenizer(spec);

let encodeFails = 0;
let decodeFails = 0;
const shown = [];

for (const { text, ids, decoded } of cases) {
  const got = tokenizer.encode(text);
  if (got.length !== ids.length || got.some((v, i) => v !== ids[i])) {
    encodeFails += 1;
    if (shown.length < 5) {
      shown.push(
        `  encode ${JSON.stringify(text)}\n` +
          `    rust: [${ids.slice(0, 14)}${ids.length > 14 ? ", …" : ""}]\n` +
          `    js  : [${got.slice(0, 14)}${got.length > 14 ? ", …" : ""}]`,
      );
    }
  }

  const back = tokenizer.decode(ids);
  if (back !== decoded) {
    decodeFails += 1;
    if (shown.length < 5) {
      shown.push(
        `  decode ${JSON.stringify(text)}\n` +
          `    rust: ${JSON.stringify(decoded)}\n` +
          `    js  : ${JSON.stringify(back)}`,
      );
    }
  }
}

for (const line of shown) console.log(line);

const total = cases.length;
console.log(
  `\n${total} cases: ${total - encodeFails} encode match, ${total - decodeFails} decode match`,
);

if (encodeFails || decodeFails) {
  console.error(`FAILED: ${encodeFails} encode, ${decodeFails} decode mismatches`);
  process.exit(1);
}
console.log("tokenizer parity ok");
