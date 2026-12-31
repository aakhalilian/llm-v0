/*
Run the page's code in Node, so Python can compare it with PyTorch.
Used by tests/test_web.py and scripts/export_web.py; the page itself never loads it.

    node web/check.js <weights.safetensors> <config.json> <tokenizer.json> < request.json > answer.json

request: {texts: [string], prompts: [[id]], greedy: number, sampling: [{logits, temperature, topK, topP}]}
answer:  {ids, decoded, logits (after each prompt), greedy (ids), choices, tokensPerSecond}
*/

import { readFileSync } from "node:fs";
import { Model } from "./model.js";
import { nextTokenChoices } from "./sampling.js";
import { Tokenizer } from "./tokenizer.js";
import { parseSafetensors } from "./weights.js";

const [weightsPath, configPath, tokenizerPath] = process.argv.slice(2);
const request = JSON.parse(readFileSync(0, "utf-8"));   // 0 = standard input
const answer = {};

const tokenizer = new Tokenizer(JSON.parse(readFileSync(tokenizerPath, "utf-8")));
answer.ids = request.texts.map((text) => tokenizer.encode(text));
answer.decoded = answer.ids.map((ids) => tokenizer.decode(ids));
answer.choices = (request.sampling ?? []).map(({ logits, ...options }) => nextTokenChoices(logits, options));

if (request.prompts.length > 0) {
  const file = readFileSync(weightsPath);
  const buffer = file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
  const model = new Model(JSON.parse(readFileSync(configPath, "utf-8")).model, parseSafetensors(buffer));
  answer.logits = [];
  answer.greedy = [];
  let seconds = 0;
  let steps = 0;
  for (const prompt of request.prompts) {
    model.rewind(0);
    let logits = null;
    prompt.forEach((id, index) => { logits = model.forward(id, index === prompt.length - 1); });
    answer.logits.push(Array.from(logits));
    const generated = [];
    const started = performance.now();
    for (let step = 0; step < request.greedy; step++) {
      const [{ id }] = nextTokenChoices(logits, { temperature: 0 });
      generated.push(id);
      logits = model.forward(id);
      steps++;
    }
    seconds += (performance.now() - started) / 1000;
    answer.greedy.push(generated);
  }
  answer.tokensPerSecond = steps / seconds;
}
process.stdout.write(JSON.stringify(answer));
