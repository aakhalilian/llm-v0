/*
The transformer in plain JavaScript: llm/model.py, llm/attention.py, llm/rope.py,
llm/norms.py and llm/mlp.py, for generation only.

It runs ONE token at a time and keeps every earlier token's keys and values in
a KV cache, like forward_cached() in Python. For the token at position t:

    h = embedding[token]
    12 times:  h += attention(norm(h))        looks at positions 0..t
               h += mlp(norm(h))              works on this token alone
    logits = embedding · norm(h)              one score per vocabulary token

There is no batch dimension and no causal mask: future tokens aren't in the
cache yet, so there is nothing to hide.

It supports exactly the architecture of the published model (RoPE, RMSNorm,
SwiGLU, QK-norm, tied embeddings), not every flag in llm/config.py.
*/

import { Matrix, getTensor } from "./weights.js";

const NORM_EPSILON = 1e-6;   // the same as RMSNorm in llm/norms.py

const SUPPORTED = {
  attention: "mha", position: "rope", norm: "rmsnorm", mlp: "swiglu",
  qk_norm: true, tie_weights: true, n_kv_head: 0,
};

export class Model {
  /** config: the "model" part of config.json. tensors: from parseSafetensors(). */
  constructor(config, tensors) {
    for (const [option, value] of Object.entries(SUPPORTED)) {
      if (config[option] !== value) throw new Error(`this page can't run a model with ${option}=${config[option]}`);
    }
    this.contextLength = config.context_length;
    this.width = config.d_model;
    this.headCount = config.n_head;
    this.headWidth = config.d_model / config.n_head;

    const vector = (name) => (tensors.has(name) ? getTensor(tensors, name).data : null);
    const linear = (name) => ({ weight: new Matrix(tensors, `${name}.weight`), bias: vector(`${name}.bias`) });

    // Row i is token i's input vector AND what its output score is measured against (weight tying).
    this.embedding = new Matrix(tensors, "token_embedding.weight");
    this.finalNorm = getTensor(tensors, "final_norm.weight").data;
    this.blocks = [];
    for (let layer = 0; layer < config.n_layer; layer++) {
      const prefix = `blocks.${layer}`;
      this.blocks.push({
        attentionNorm: getTensor(tensors, `${prefix}.attention_norm.weight`).data,
        queryKeyValue: linear(`${prefix}.attention.qkv_projection`),
        queryNorm: getTensor(tensors, `${prefix}.attention.query_norm.weight`).data,
        keyNorm: getTensor(tensors, `${prefix}.attention.key_norm.weight`).data,
        attentionOutput: linear(`${prefix}.attention.output_projection`),
        mlpNorm: getTensor(tensors, `${prefix}.mlp_norm.weight`).data,
        gate: linear(`${prefix}.mlp.gate_projection`),
        up: linear(`${prefix}.mlp.up_projection`),
        down: linear(`${prefix}.mlp.down_projection`),
        // The KV cache: one key and one value vector (all heads side by side) per position.
        cachedKeys: new Float32Array(this.contextLength * this.width),
        cachedValues: new Float32Array(this.contextLength * this.width),
      });
    }
    this.cacheLength = 0;   // how many tokens the cache holds = the next token's position

    this.prepareRotations(config.rope_base);

    // Work space, allocated once so that generating creates no garbage to collect.
    const hiddenWidth = this.blocks[0].gate.weight.rows;
    this.hidden = new Float32Array(this.width);              // h, the residual stream
    this.normed = new Float32Array(this.width);
    this.queryKeyValue = new Float32Array(3 * this.width);
    this.attended = new Float32Array(this.width);
    this.update = new Float32Array(this.width);              // what a sub-layer adds to h
    this.gateValues = new Float32Array(hiddenWidth);
    this.upValues = new Float32Array(hiddenWidth);
    this.attentionWeights = new Float32Array(this.contextLength);
    this.logits = new Float32Array(this.embedding.rows);
  }

  /** RoPE: cos and sin of position * theta_i, for every position and every pair of dimensions. */
  prepareRotations(base) {
    const half = this.headWidth / 2;
    this.cos = new Float32Array(this.contextLength * half);
    this.sin = new Float32Array(this.contextLength * half);
    for (let position = 0; position < this.contextLength; position++) {
      for (let pair = 0; pair < half; pair++) {
        // Math.fround rounds to 32 bits, to get the same angles as PyTorch.
        const frequency = Math.fround(base ** ((-2 * pair) / this.headWidth));
        const angle = Math.fround(position * frequency);
        this.cos[position * half + pair] = Math.cos(angle);
        this.sin[position * half + pair] = Math.sin(angle);
      }
    }
  }

  /** Forget everything after the first `length` tokens. */
  rewind(length) {
    this.cacheLength = Math.min(this.cacheLength, length);
  }

  /**
   * Run the next token through the model and add it to the cache.
   * Returns the logits for the token after it, or null if wantLogits is false:
   * while reading a prompt only the last token's logits matter, and skipping
   * the rest saves a quarter of the work. The array is reused by the next call.
   */
  forward(tokenId, wantLogits = true) {
    if (this.cacheLength >= this.contextLength) throw new Error("the context is full");
    const { hidden, normed, update } = this;

    this.embedding.readRow(tokenId, hidden);
    for (const block of this.blocks) {
      rmsNorm(hidden, block.attentionNorm, normed);
      this.attention(block, normed, update);
      addInto(hidden, update);

      rmsNorm(hidden, block.mlpNorm, normed);
      this.mlp(block, normed, update);
      addInto(hidden, update);
    }
    this.cacheLength++;

    if (!wantLogits) return null;
    rmsNorm(hidden, this.finalNorm, normed);
    this.embedding.multiply(normed, null, this.logits);
    return this.logits;
  }

  attention(block, x, out) {
    const { width, headCount, headWidth, attended, attentionWeights } = this;
    const position = this.cacheLength;

    // One matrix computes query, key and value together, one after the other.
    block.queryKeyValue.weight.multiply(x, block.queryKeyValue.bias, this.queryKeyValue);
    const query = this.queryKeyValue.subarray(0, width);
    const key = this.queryKeyValue.subarray(width, 2 * width);
    const value = this.queryKeyValue.subarray(2 * width);

    // QK-norm first, then RoPE, per head. Values get neither.
    for (let start = 0; start < width; start += headWidth) {
      const headQuery = query.subarray(start, start + headWidth);
      const headKey = key.subarray(start, start + headWidth);
      rmsNorm(headQuery, block.queryNorm, headQuery);
      rmsNorm(headKey, block.keyNorm, headKey);
      this.rotate(headQuery, position);
      this.rotate(headKey, position);
    }
    block.cachedKeys.set(key, position * width);
    block.cachedValues.set(value, position * width);

    const keys = block.cachedKeys;
    const values = block.cachedValues;
    const scoreScale = 1 / Math.sqrt(headWidth);
    attended.fill(0);
    for (let head = 0; head < headCount; head++) {
      const headStart = head * headWidth;

      // How well this head's query matches the key at every position so far.
      let largest = -Infinity;
      for (let past = 0; past <= position; past++) {
        const keyStart = past * width + headStart;
        let score = 0;
        for (let i = 0; i < headWidth; i++) score += query[headStart + i] * keys[keyStart + i];
        score *= scoreScale;
        attentionWeights[past] = score;
        if (score > largest) largest = score;
      }

      // Softmax. Subtracting the largest score keeps exp() from overflowing and changes nothing else.
      let total = 0;
      for (let past = 0; past <= position; past++) {
        attentionWeights[past] = Math.exp(attentionWeights[past] - largest);
        total += attentionWeights[past];
      }

      // The weighted average of the values.
      for (let past = 0; past <= position; past++) {
        const weight = attentionWeights[past] / total;
        const valueStart = past * width + headStart;
        for (let i = 0; i < headWidth; i++) attended[headStart + i] += weight * values[valueStart + i];
      }
    }
    block.attentionOutput.weight.multiply(attended, block.attentionOutput.bias, out);
  }

  /** RoPE: turn each pair (x[i], x[i + half]) by an angle that depends on the position. */
  rotate(x, position) {
    const half = this.headWidth / 2;
    for (let i = 0; i < half; i++) {
      const cos = this.cos[position * half + i];
      const sin = this.sin[position * half + i];
      const first = x[i];
      const second = x[i + half];
      x[i] = first * cos - second * sin;
      x[i + half] = first * sin + second * cos;
    }
  }

  /** SwiGLU: down( SiLU(gate(x)) * up(x) ). */
  mlp(block, x, out) {
    const { gateValues, upValues } = this;
    block.gate.weight.multiply(x, block.gate.bias, gateValues);
    block.up.weight.multiply(x, block.up.bias, upValues);
    for (let i = 0; i < gateValues.length; i++) {
      const silu = gateValues[i] / (1 + Math.exp(-gateValues[i]));   // z * sigmoid(z)
      gateValues[i] = silu * upValues[i];
    }
    block.down.weight.multiply(gateValues, block.down.bias, out);
  }
}

/** out = x / sqrt(mean(x²) + eps) * weight. out may be x itself. */
function rmsNorm(x, weight, out) {
  let sumOfSquares = 0;
  for (let i = 0; i < x.length; i++) sumOfSquares += x[i] * x[i];
  const inverseSize = 1 / Math.sqrt(sumOfSquares / x.length + NORM_EPSILON);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * inverseSize * weight[i];
}

function addInto(target, source) {
  for (let i = 0; i < target.length; i++) target[i] += source[i];
}
