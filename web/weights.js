/*
Reading the weights: the safetensors file format, and 8-bit matrices.

A .safetensors file is very simple:
    8 bytes      N, the length of the header (little-endian integer)
    N bytes      JSON: tensor name -> {dtype, shape, data_offsets: [start, end]}
    the rest     every tensor's raw numbers, back to back

8-BIT WEIGHTS (made by scripts/export_web.py)
Each row of a weight matrix is stored as whole numbers from -127 to 127 plus
one ordinary float for the row, its scale:

    weight[row][col]  ≈  scale[row] * int8[row][col]

One byte per weight instead of four, so the download is 4x smaller. Vectors
(norm weights and biases) are tiny, so they stay ordinary 32-bit floats.
*/

/** The file's bytes -> Map of name -> {data: Float32Array | Int8Array, shape}. */
export function parseSafetensors(buffer) {
  const headerLength = Number(new DataView(buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, headerLength)));
  const dataStart = 8 + headerLength;

  const tensors = new Map();
  for (const [name, info] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    const start = dataStart + info.data_offsets[0];
    const count = info.shape.reduce((product, size) => product * size, 1);
    // These arrays are views into the file's own memory: nothing is copied.
    if (info.dtype === "F32") {
      tensors.set(name, { data: new Float32Array(buffer, start, count), shape: info.shape });
    } else if (info.dtype === "I8") {
      tensors.set(name, { data: new Int8Array(buffer, start, count), shape: info.shape });
    } else {
      throw new Error(`${name}: unsupported number type ${info.dtype}`);
    }
  }
  return tensors;
}

/** One weight matrix, stored row by row. scales is null for 32-bit float weights. */
export class Matrix {
  constructor(tensors, name) {
    const { data, shape } = getTensor(tensors, name);
    this.data = data;
    [this.rows, this.columns] = shape;
    this.scales = data instanceof Int8Array ? getTensor(tensors, `${name}.scale`).data : null;
  }

  /** out = matrix * x, plus bias if there is one. Each output is one row's dot product with x. */
  multiply(x, bias, out) {
    // Two copies of the loop, one per number type: JavaScript engines compile
    // a loop to much faster code when it only ever sees one kind of array.
    if (this.scales) multiplyInt8(this.data, this.scales, this.rows, this.columns, x, out);
    else multiplyFloat32(this.data, this.rows, this.columns, x, out);
    if (bias) for (let row = 0; row < this.rows; row++) out[row] += bias[row];
  }

  /** Copy one row into out (the embedding lookup). */
  readRow(row, out) {
    const start = row * this.columns;
    const scale = this.scales ? this.scales[row] : 1;
    for (let column = 0; column < this.columns; column++) out[column] = this.data[start + column] * scale;
  }
}

export function getTensor(tensors, name) {
  const tensor = tensors.get(name);
  if (!tensor) throw new Error(`the weights file has no ${name}`);
  return tensor;
}

/*
Nearly all of the time goes into these two loops: 110 million multiplications
per token. They add up four running sums instead of one because the CPU can
then work on four multiplications at once; with a single sum, each addition
has to wait for the previous one. (Every matrix here has a multiple of 4 columns.)
*/
function multiplyInt8(data, scales, rows, columns, x, out) {
  let position = 0;
  for (let row = 0; row < rows; row++) {
    let sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
    for (let column = 0; column < columns; column += 4, position += 4) {
      sum0 += data[position] * x[column];
      sum1 += data[position + 1] * x[column + 1];
      sum2 += data[position + 2] * x[column + 2];
      sum3 += data[position + 3] * x[column + 3];
    }
    out[row] = (sum0 + sum1 + sum2 + sum3) * scales[row];
  }
}

function multiplyFloat32(data, rows, columns, x, out) {
  let position = 0;
  for (let row = 0; row < rows; row++) {
    let sum0 = 0, sum1 = 0, sum2 = 0, sum3 = 0;
    for (let column = 0; column < columns; column += 4, position += 4) {
      sum0 += data[position] * x[column];
      sum1 += data[position + 1] * x[column + 1];
      sum2 += data[position + 2] * x[column + 2];
      sum3 += data[position + 3] * x[column + 3];
    }
    out[row] = sum0 + sum1 + sum2 + sum3;
  }
}
