/*
From a conversation to a streamed reply: the chat template (llm/chat_template.py)
plus the generation loop (space/inference.py).

    <|endoftext|> <|user|> question <|end|> <|assistant|> reply <|end|> ...
*/

import { nextTokenChoices, pickToken } from "./sampling.js";

/** messages: [{role: "user" | "assistant", content}], ending with a user message. Returns token ids. */
export function renderPrompt(tokenizer, messages) {
  const special = (token) => tokenizer.specialIds.get(token);
  const ids = [special("<|endoftext|>")];
  for (const { role, content } of messages) {
    ids.push(special(`<|${role}|>`), ...tokenizer.encode(content.trim()), special("<|end|>"));
  }
  ids.push(special("<|assistant|>"));   // "your turn"
  return ids;
}

/** Drop the oldest question-and-answer pairs until the prompt fits in `budget` tokens. */
export function fitConversation(tokenizer, messages, budget) {
  let kept = messages;
  while (renderPrompt(tokenizer, kept).length > budget) {
    if (kept.length <= 1) throw new Error("That message is too long for this model. Try a shorter one.");
    kept = kept.slice(kept.length > 2 ? 2 : 1);
  }
  return kept;
}

/** Holds the model plus the list of tokens its KV cache was built from. */
export class ChatSession {
  constructor(model, tokenizer) {
    this.model = model;
    this.tokenizer = tokenizer;
    this.cachedIds = [];
  }

  /**
   * Generate a reply. An async generator that yields, in order:
   *   {type: "reading", done, total}   while the prompt goes through the model
   *   {type: "text", text}             a new piece of the reply
   * and returns {tokens, finished}; finished is false if maxNewTokens cut the reply off.
   */
  async *reply(messages, { maxNewTokens = 200, temperature = 0.7, topK = 50, topP = 0.9 } = {}) {
    const { model, tokenizer } = this;
    const budget = model.contextLength - maxNewTokens;
    const prompt = renderPrompt(tokenizer, fitConversation(tokenizer, messages, budget));

    // The cache still holds the earlier turns. Keep the part that is identical
    // and read only what's new, so a long chat doesn't get slower each turn.
    // (Always re-run at least the last token: we need its logits.)
    let same = 0;
    while (same < prompt.length - 1 && same < this.cachedIds.length && prompt[same] === this.cachedIds[same]) same++;
    model.rewind(same);
    this.cachedIds.length = same;

    let logits = null;
    for (let i = same; i < prompt.length; i++) {
      logits = this.run(prompt[i], i === prompt.length - 1);
      yield { type: "reading", done: i + 1 - same, total: prompt.length - same };
    }

    // stream: true holds back a character until all its bytes have arrived
    // (an emoji can be split across several tokens).
    const decoder = new TextDecoder("utf-8", { ignoreBOM: true });
    let tokens = 0;
    while (tokens < maxNewTokens) {
      const id = pickToken(nextTokenChoices(logits, { temperature, topK, topP }));
      if (tokenizer.isSpecial(id)) return { tokens, finished: true };   // <|end|>: the reply is complete
      tokens++;
      yield { type: "text", text: decoder.decode(tokenizer.decodeBytes([id]), { stream: true }) };
      if (tokens < maxNewTokens) logits = this.run(id, true);
    }
    return { tokens, finished: false };
  }

  run(id, wantLogits) {
    const logits = this.model.forward(id, wantLogits);
    this.cachedIds.push(id);
    return logits;
  }
}
