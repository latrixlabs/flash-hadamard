// Chart data for the performance pages: the measurements reported in the tables on those pages.

export type Tone = 'blue' | 'orange' | 'red' | 'green' | 'violet' | 'teal' | 'sky' | 'gray'

export interface Series {
  name: string
  tone: Tone
  values: (number | null)[]
}

export interface ChartSpec {
  type: 'line' | 'bar'
  title: string
  note?: string
  unit: string
  xLabel?: string
  categories: string[]
  series: Series[]
  /** Horizontal reference line, e.g. the memcpy roofline. */
  reference?: { label: string; value: number }
  /** Logarithmic value axis. */
  log?: boolean
  /** Lower values are better (latency). */
  lowerIsBetter?: boolean
}

const dims = ['128', '256', '512', '1K', '4K', '8K', '16K', '32K', '64K']

export const charts = {
  'roofline-gh200': {
    type: 'line',
    title: 'GH200: full-row transform throughput',
    note: 'BF16, 256 MiB working set, L2 flushed',
    unit: 'GB/s',
    xLabel: 'Transform dimension',
    categories: dims,
    reference: { label: 'cudaMemcpyAsync', value: 3576.4 },
    series: [
      { name: 'flash-hadamard', tone: 'blue', values: [3545, 3542, 3522, 3518, 3491, 3501, 3467, 3362, 3139] },
      { name: 'Meta HadaCore', tone: 'orange', values: [3294, 3297, 3276, 3285, 3280, 2743, 2593, 1846, null] },
      { name: 'Dao-AILab fast-hadamard-transform', tone: 'red', values: [846, 1681, 3282, 3120, 2336, 2288, 2069, 1414, null] },
    ],
  },
  'roofline-rtx5090': {
    type: 'line',
    title: 'RTX 5090: full-row transform throughput',
    note: '256 MiB working set, L2 flushed',
    unit: 'GB/s',
    xLabel: 'Transform dimension',
    categories: dims,
    reference: { label: 'cudaMemcpyAsync', value: 1523.6 },
    series: [
      { name: 'BF16', tone: 'blue', values: [1535.1, 1538.1, 1521.2, 1524.7, 1524.3, 1525.9, 1529.0, 1526.0, 1524.0] },
      { name: 'FP16', tone: 'green', values: [1535.4, 1536.1, 1520.6, 1526.3, 1524.5, 1522.6, 1528.8, 1526.0, 1487.4] },
      { name: 'FP32', tone: 'orange', values: [1536.9, 1531.9, 1525.7, 1527.4, 1528.6, 1526.0, 1528.1, 1529.3, 1538.7] },
    ],
  },
  'roofline-b300': {
    type: 'line',
    title: 'B200 and B300: full-row transform throughput',
    note: '512 MiB working set, L2 flushed',
    unit: 'GB/s',
    xLabel: 'Transform dimension',
    categories: dims,
    reference: { label: 'cudaMemcpyAsync (B300)', value: 6763.8 },
    series: [
      { name: 'B300 BF16', tone: 'blue', values: [6817.5, 6816.8, 6821.7, 6839.8, 6951.6, 6910.5, 6817.8, 6830.5, 5245.8] },
      { name: 'B300 FP16', tone: 'green', values: [6816.6, 6818.1, 6817.7, 6825.7, 6948.8, 6917.5, 6813.2, 6830.7, 5239.5] },
      { name: 'B300 FP32', tone: 'orange', values: [6510.5, 6828.8, 6789.4, 6791.6, 6368.5, 5444.3, 6019.7, 4538.3, 4192.4] },
      { name: 'B200 BF16', tone: 'violet', values: [6860.4, 6859.5, 6863.4, 6893.8, 7021.8, 7004.2, 6851.5, 6831.1, 5000.3] },
    ],
  },
  producers: {
    type: 'bar',
    title: 'Single-pass producers',
    note: 'Effective bandwidth by GPU',
    unit: 'GB/s',
    categories: ['H128\n→ FP8', 'RMSNorm + H128\n→ FP8', 'H32\n→ MXFP4', 'H128\n→ NVFP4', 'Fused H4096\n→ FP8', 'RoPE\n+ H128', 'QuaRot\nH36'],
    series: [
      { name: 'RTX 5090', tone: 'violet', values: [1579.4, 1538.6, 1654.7, 1635.4, 1555.6, 1525.0, 1533.7] },
      { name: 'GH200', tone: 'blue', values: [3468.9, 3287.0, 3414.0, 2820.9, 3283.6, 3511.6, 3268.8] },
      { name: 'B200', tone: 'orange', values: [5643.9, 5367.7, 4439.9, 4719.7, 4318.6, 6007.5, 5413.3] },
      { name: 'B300', tone: 'green', values: [5688.3, 5439.8, 4482.3, 4751.4, 4413.0, 6284.6, 5759.3] },
    ],
  },
  'decode-latency': {
    type: 'bar',
    title: 'Small-batch decode latency',
    note: 'b = 1, BF16',
    unit: 'µs',
    xLabel: 'Hidden dimension',
    lowerIsBetter: true,
    categories: ['4,096', '16,384', '32,768'],
    series: [
      { name: 'RTX 5090, C++', tone: 'violet', values: [1.45, 1.58, 4.09] },
      { name: 'GH200, CUDA Graph', tone: 'blue', values: [1.6, 1.8, 2.51] },
      { name: 'B300, C++', tone: 'green', values: [1.73, 2.2, 6.15] },
      { name: 'B200, C++', tone: 'orange', values: [2.38, 2.38, 6.13] },
      { name: 'B300, eager', tone: 'sky', values: [3.37, 3.42, 6.18] },
      { name: 'GH200, eager', tone: 'teal', values: [3.61, 3.66, 3.66] },
      { name: 'Meta HadaCore (GH200)', tone: 'gray', values: [3.71, 5.19, 9.91] },
      { name: 'Dao-AILab fast-hadamard-transform (GH200)', tone: 'red', values: [9.08, 9.28, 10.27] },
    ],
  },
  'decode-producer': {
    type: 'bar',
    title: 'DeepSeek-V3 eager decode producer',
    note: 'Residual + RMSNorm + H128 → FP8, one token',
    unit: 'µs',
    log: true,
    lowerIsBetter: true,
    categories: ['GH200', 'RTX 5090', 'B200', 'B300'],
    series: [
      { name: 'flash-hadamard, single pass', tone: 'blue', values: [4.16, 3.86, 5.03, 6.26] },
      { name: 'Unfused PyTorch, five ops', tone: 'gray', values: [110.66, 100.77, 129.93, 87.95] },
    ],
  },
} satisfies Record<string, ChartSpec>

export type ChartId = keyof typeof charts

export interface RankSpec {
  title: string
  note?: string
  unit: string
  rows: { label: string; detail?: string; value: number; tone: Tone }[]
}

export const rankings = {
  'speedup-b300': {
    title: 'B300: speedup from fusion and 4-bit GEMM',
    note: 'Against the unfused PyTorch sequence, or against the BF16 GEMM for the last two rows',
    unit: '×',
    rows: [
      { label: 'RoPE (NeoX) + H128 → FP8', detail: 'Operator 6', value: 16.78, tone: 'blue' },
      { label: 'RMSNorm + H128 → FP8, prefill', detail: '512 MiB', value: 16.12, tone: 'blue' },
      { label: 'RMSNorm + H128 → FP8, decode', detail: 'one token', value: 14.05, tone: 'blue' },
      { label: 'RoPE (interleaved) + H128', detail: 'Operator 6, BF16', value: 10.55, tone: 'blue' },
      { label: 'MoE gather + SwiGLU → FP8', detail: 'Operator 7', value: 7.14, tone: 'blue' },
      { label: 'MXFP4 GEMM with H32', detail: '3,759 TF/s', value: 2.11, tone: 'orange' },
      { label: 'NVFP4 GEMM with H128', detail: '3,111 TF/s', value: 1.75, tone: 'orange' },
    ],
  },
} satisfies Record<string, RankSpec>

export type RankId = keyof typeof rankings
