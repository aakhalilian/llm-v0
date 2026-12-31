/*
Byte-level BPE in JavaScript: the same encode and decode as llm/tokenizer.py.

It reads the same tokenizer.json, and tests/test_web.py checks that both give
identical ids. Token ids: 0-255 are raw bytes, 256+r is the token made by
merge number r, and the special tokens come after all merges.
*/

/*
MIX_SPLIT_PATTERN from llm/tokenizer.py, rewritten for JavaScript's regex engine:

  - Python's ?+ and ++ ("possessive": never give back what they matched) don't exist in JavaScript.
    Plain ? and + match the same text here. In [^\r\n\p{L}\p{N}]?\p{L}+, giving back the optional
    character can't help, because it isn't a letter and a letter must come next.
  - (?i:...) isn't supported by every browser yet, so both cases are spelled out. The odd ones out,
    \u017f, are "long s", which Unicode treats as a lowercase form of S.
  - \s covers slightly different characters in the two languages. Python's `regex` uses the Unicode
    White_Space property, so we name that property directly.
*/
const SPACE = "\\p{White_Space}";
const SPLIT_PATTERN = new RegExp(
  "'(?:[sdmtSDMT\\u017f]|[lL][lL]|[vV][eE]|[rR][eE])" +   // contractions: 's 'll 've ...
  "|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+" +                      // a word, with one optional leading non-letter
  "|\\p{N}" +                                             // ONE digit
  `| ?[^${SPACE}\\p{L}\\p{N}]+[\\r\\n]*` +                // punctuation and symbols
  `|${SPACE}*[\\r\\n]` +                                  // line breaks
  `|${SPACE}+(?!${`[^${SPACE}]`})` +                      // whitespace, leaving the last space for the next word
  `|${SPACE}+`,
  "gu");

// The exact pattern the translation above was made from. If a tokenizer file
// ever comes with another one, refuse it instead of silently splitting wrongly.
const EXPECTED_PYTHON_PATTERN = String.raw`'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+`;

const NUM_BYTE_TOKENS = 256;

export class Tokenizer {
  /** data: the parsed tokenizer.json. */
  constructor(data) {
    if (data.format !== "llm-v0-byte-bpe") throw new Error("not an llm-v0 tokenizer file");
    if (data.split_pattern !== EXPECTED_PYTHON_PATTERN) throw new Error("unknown split pattern");

    // A pair of ids -> the rank of its merge. JavaScript Maps compare arrays by
    // identity, not content, so the pair is packed into one number instead.
    this.mergeRanks = new Map();
    // id -> the bytes it stands for. A merged token's bytes are its parents' bytes joined.
    this.idToBytes = [];
    for (let byte = 0; byte < NUM_BYTE_TOKENS; byte++) this.idToBytes.push(Uint8Array.of(byte));
    data.merges.forEach(([first, second], rank) => {
      this.mergeRanks.set(pairKey(first, second), rank);
      this.idToBytes.push(joinBytes([this.idToBytes[first], this.idToBytes[second]]));
    });

    this.specialIds = new Map();
    data.special_tokens.forEach((token, offset) => {
      this.specialIds.set(token, this.idToBytes.length + offset);
    });
    this.firstSpecialId = this.idToBytes.length;   // every id from here on is a special token
    this.vocabSize = this.idToBytes.length + data.special_tokens.length;
    if (this.vocabSize !== data.vocab_size) throw new Error("vocab size doesn't match the merges");
  }

  isSpecial(id) {
    return id >= this.firstSpecialId;
  }

  /**
   * Text -> ids. Text that looks like a special token ("<|end|>") is encoded as
   * ordinary characters, so a user can't type a control token.
   */
  encode(text) {
    const ids = [];
    for (const chunk of text.match(SPLIT_PATTERN) ?? []) {
      for (const id of this.encodeChunk(chunk)) ids.push(id);
    }
    return ids;
  }

  /** One chunk: start from bytes, then keep applying the earliest-learned merge that fits. */
  encodeChunk(chunk) {
    let ids = Array.from(new TextEncoder().encode(chunk));   // UTF-8 bytes
    while (ids.length >= 2) {
      let bestRank = Infinity;
      let bestKey = -1;
      for (let i = 0; i + 1 < ids.length; i++) {
        const key = pairKey(ids[i], ids[i + 1]);
        const rank = this.mergeRanks.get(key);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestKey = key;
        }
      }
      if (bestRank === Infinity) break;   // nothing left to merge

      // Replace every occurrence of that pair, left to right, never overlapping.
      const merged = [];
      for (let i = 0; i < ids.length; i++) {
        if (i + 1 < ids.length && pairKey(ids[i], ids[i + 1]) === bestKey) {
          merged.push(NUM_BYTE_TOKENS + bestRank);
          i++;   // skip the second half of the pair
        } else {
          merged.push(ids[i]);
        }
      }
      ids = merged;
    }
    return ids;
  }

  /** Ordinary (non-special) ids -> their raw bytes. */
  decodeBytes(ids) {
    return joinBytes(ids.map((id) => this.idToBytes[id]));
  }

  /** Ids -> text. Bytes that aren't valid UTF-8 become U+FFFD, as in Python. */
  decode(ids) {
    // ignoreBOM: keep a leading U+FEFF. By default TextDecoder drops it.
    return new TextDecoder("utf-8", { ignoreBOM: true }).decode(this.decodeBytes(ids));
  }
}

function pairKey(first, second) {
  return first * 65536 + second;   // ids are below 65536, so every pair gets its own number
}

function joinBytes(parts) {
  const joined = new Uint8Array(parts.reduce((total, part) => total + part.length, 0));
  let offset = 0;
  for (const part of parts) {
    joined.set(part, offset);
    offset += part.length;
  }
  return joined;
}
