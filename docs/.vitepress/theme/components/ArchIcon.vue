<script setup lang="ts">
import { glyphs, type Glyph } from '../data/glyphs'

export type ArchTone = 'ink' | 'blue' | 'green' | 'orange' | 'red'

export type ArchGlyph = Glyph | 'hadamard'

defineProps<{ glyph: ArchGlyph; tone: ArchTone }>()

// +1 entries of the Sylvester H_4.
const h4 = [
  [1, 1, 1, 1],
  [1, 0, 1, 0],
  [1, 1, 0, 0],
  [1, 0, 0, 1],
]
</script>

<template>
  <svg class="arch-icon" :class="`tone-${tone}`" viewBox="0 0 40 40" width="40" height="40" aria-hidden="true">
    <rect class="badge" width="40" height="40" rx="8" />
    <g transform="translate(8 8)">
      <template v-if="glyph === 'hadamard'">
        <template v-for="(row, r) in h4" :key="r">
          <template v-for="(plus, c) in row" :key="c">
            <rect v-if="plus" class="cell" :x="1 + c * 6" :y="1 + r * 6" width="4" height="4" rx="1" />
          </template>
        </template>
      </template>
      <path v-else class="stroke" :d="glyphs[glyph]" />
    </g>
  </svg>
</template>

<style scoped>
.arch-icon {
  display: block;
  flex: none;
}

.badge {
  fill: var(--tone);
}

.stroke {
  fill: none;
  stroke: var(--tone-fg);
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.cell {
  fill: var(--tone-fg);
}

.tone-ink {
  --tone: #0f0f0e;
  --tone-fg: #ffffff;
}

.tone-blue {
  --tone: var(--lx-blue-1);
  --tone-fg: #ffffff;
}

.tone-green {
  --tone: var(--lx-green-1);
  --tone-fg: #ffffff;
}

.tone-orange {
  --tone: var(--lx-orange-1);
  --tone-fg: #ffffff;
}

.tone-red {
  --tone: var(--lx-red-1);
  --tone-fg: #ffffff;
}

.dark .tone-ink {
  --tone: #f6f5f3;
  --tone-fg: #0f0f0e;
}
</style>
