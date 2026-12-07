<script setup lang="ts">
// Sylvester H_16 in latrixlabs.com cross-stitches (+1 stitched, -1 pale), with
// unstructured input dissolving into it from the left. Same motif as the README banner.
// The scatter fades by shrinking, never by opacity (translucent orange turns brown on black).
const props = withDefaults(defineProps<{ spread?: number }>(), { spread: 10 })

const N = 16
const CELL = 16
const SPREAD = props.spread
const LEFT = SPREAD + 1

function isPlus(i: number, j: number): boolean {
  let x = i & j
  let bits = 0
  while (x) {
    bits += x & 1
    x >>= 1
  }
  return bits % 2 === 0
}

function mulberry32(seed: number): () => number {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function stitch(col: number, row: number, scale = 1): string {
  const h = 0.28 * CELL * scale
  // Centre of the open area between grid lines: x in [1, 16), y in [0, 15) of each cell.
  const cx = col * CELL + CELL / 2 + 0.5
  const cy = row * CELL + CELL / 2 - 0.5
  const n = (v: number) => +v.toFixed(2)
  return `M${n(cx - h)} ${n(cy - h)}L${n(cx + h)} ${n(cy + h)}M${n(cx + h)} ${n(cy - h)}L${n(cx - h)} ${n(cy + h)}`
}

let plus = ''
let minus = ''
for (let i = 0; i < N; i++) {
  for (let j = 0; j < N; j++) {
    if (isPlus(i, j)) plus += stitch(LEFT + j, i)
    else minus += stitch(LEFT + j, i)
  }
}

const rnd = mulberry32(7)
const candidates: [number, number, number][] = []
for (let i = 0; i < N; i++) {
  for (let d = 2; d <= SPREAD + 1; d++) {
    const f = 1 - (d - 2) / SPREAD
    if (rnd() < 0.55 * f ** 1.8) candidates.push([LEFT - d, i, f])
  }
}
const outlierIdx = new Set<number>()
while (outlierIdx.size < Math.min(3, candidates.length)) {
  outlierIdx.add(Math.floor(rnd() * candidates.length))
}

let scatter = ''
let outliers = ''
candidates.forEach(([col, row, f], k) => {
  if (outlierIdx.has(k)) outliers += stitch(col, row)
  else scatter += stitch(col, row, 0.45 + 0.55 * f)
})

const width = (LEFT + N) * CELL
const height = N * CELL
</script>

<template>
  <svg
    class="lx-art"
    :viewBox="`0 0 ${width} ${height}`"
    :width="width"
    :height="height"
    role="img"
    aria-label="Sylvester Hadamard matrix H16 drawn as cross-stitches"
  >
    <g fill="none" :stroke-width="0.24 * CELL" stroke-linecap="round">
      <path class="scatter" :d="scatter" />
      <path class="outlier" :d="outliers" />
      <path class="minus" :d="minus" />
      <path class="plus" :d="plus" />
    </g>
  </svg>
</template>

<style scoped>
.lx-art {
  display: block;
  flex: none;
  max-width: none;
}

.plus {
  stroke: var(--lx-stitch-plus);
}

.minus {
  stroke: var(--lx-stitch-minus);
}

.scatter {
  stroke: var(--lx-stitch-scatter);
}

.outlier {
  stroke: var(--lx-stitch-outlier);
}
</style>
