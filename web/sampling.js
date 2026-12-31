/*
Choosing the next token: temperature, then top-k, then top-p, as in llm/sampling.py.
*/

/**
 * The tokens that may be chosen, most likely first: [{id, probability}, ...],
 * with probabilities that add up to 1.
 */
export function nextTokenChoices(logits, { temperature, topK, topP }) {
  if (temperature === 0) {                       // greedy: always the most likely token
    let best = 0;
    for (let id = 1; id < logits.length; id++) if (logits[id] > logits[best]) best = id;
    return [{ id: best, probability: 1 }];
  }

  // Top-k: keep the k largest logits. (0 keeps them all.)
  let smallestKept = -Infinity;
  if (topK > 0 && topK < logits.length) {
    const sorted = Float32Array.from(logits).sort();   // a copy, smallest first
    smallestKept = sorted[sorted.length - topK];
  }
  let choices = [];
  for (let id = 0; id < logits.length; id++) {
    if (logits[id] >= smallestKept) choices.push({ id, logit: logits[id] / temperature });
  }
  choices.sort((a, b) => b.logit - a.logit);
  softmax(choices);

  // Top-p: keep the smallest set of most likely tokens that adds up to at
  // least p. A token stays while the ones BEFORE it haven't reached p yet.
  if (topP < 1) {
    let before = 0;
    let kept = 0;
    while (kept < choices.length && before < topP) {
      before += choices[kept].probability;
      kept++;
    }
    choices = choices.slice(0, kept);
    softmax(choices);   // share the removed probability among the rest
  }
  return choices.map(({ id, probability }) => ({ id, probability }));
}

/** Pick one at random, by probability. random: a number from 0 up to 1. */
export function pickToken(choices, random = Math.random()) {
  let remaining = random;
  for (const choice of choices) {
    remaining -= choice.probability;
    if (remaining < 0) return choice.id;
  }
  return choices[choices.length - 1].id;   // only reached through rounding
}

function softmax(choices) {
  const largest = choices[0].logit;   // choices are sorted, so the first is the largest
  let total = 0;
  for (const choice of choices) {
    choice.probability = Math.exp(choice.logit - largest);
    total += choice.probability;
  }
  for (const choice of choices) choice.probability /= total;
}
