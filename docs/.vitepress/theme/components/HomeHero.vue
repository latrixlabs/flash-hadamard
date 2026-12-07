<script setup lang="ts">
import { withBase } from 'vitepress'
import HadamardArt from './HadamardArt.vue'
</script>

<template>
  <section class="lx-hero">
    <div class="lx-hero__text">
      <slot />
      <div class="lx-hero__actions">
        <a class="lx-btn lx-btn--primary" :href="withBase('/quick-start-guide')">Quick Start</a>
        <a class="lx-btn" :href="withBase('/reference/python-api')">Python API</a>
      </div>
    </div>
    <div class="lx-hero__art" aria-hidden="true">
      <HadamardArt class="art-l" :spread="10" />
      <HadamardArt class="art-m" :spread="6" />
      <HadamardArt class="art-s" :spread="3" />
      <HadamardArt class="art-xs" :spread="0" />
    </div>
  </section>
</template>

<style scoped>
.lx-hero {
  --cell: 16px;
  container-type: inline-size;
  position: relative;
  margin: 0 0 40px;
  border: 1px solid var(--vp-c-divider);
  border-radius: var(--lx-radius);
  overflow: hidden;
  background-color: var(--vp-c-bg);
  /* Grid lattice anchored to the top-right corner, with the card border as its outer
     line: vertical lines occupy the first pixel of each cell, horizontal lines the last.
     The stitch art sits on the same lattice (see HadamardArt.vue). */
  background-image:
    linear-gradient(to right, var(--lx-grid) 1px, transparent 1px),
    linear-gradient(to top, var(--lx-grid) 1px, transparent 1px);
  background-size: var(--cell) var(--cell);
  background-position: right 0 top 0;
  background-clip: padding-box;
}

.lx-hero :deep(.header-anchor) {
  display: none;
}

/* Layering: grid < grid fade < stitch art < text. Text and art never overlap; narrower
   heroes switch to an art variant with fewer scatter columns instead. */
.lx-hero::before {
  content: '';
  position: absolute;
  z-index: 0;
  inset: 0;
  background: linear-gradient(
    to right,
    color-mix(in srgb, var(--vp-c-bg) 65%, transparent) calc(14 * var(--cell)),
    transparent calc(26 * var(--cell))
  );
  pointer-events: none;
}

.lx-hero__art {
  position: absolute;
  z-index: 1;
  top: calc(2 * var(--cell));
  right: calc(2 * var(--cell));
}

.art-m,
.art-s,
.art-xs {
  display: none;
}

.lx-hero__text {
  position: relative;
  z-index: 2;
  display: flex;
  flex-direction: column;
  justify-content: center;
  padding: calc(2 * var(--cell));
  max-width: calc(23 * var(--cell) - 4px);
  min-height: calc(20 * var(--cell) - 1px);
}

.lx-hero__text :slotted(h1) {
  margin: 0;
  padding: 0;
  border: 0;
  font-size: 40px;
  line-height: 1.05;
  font-weight: 560;
  letter-spacing: -0.04em;
  overflow-wrap: normal;
}

.lx-hero__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 28px;
}

.lx-btn {
  display: inline-flex;
  align-items: center;
  height: 36px;
  padding: 0 16px;
  border: 1px solid var(--vp-c-border);
  border-radius: var(--lx-radius);
  background: var(--vp-c-bg);
  color: var(--vp-c-text-1);
  font-size: 14px;
  font-weight: 500;
  text-decoration: none;
  transition: background-color 0.2s, border-color 0.2s;
}

.lx-btn:hover {
  border-color: var(--vp-c-text-3);
  color: var(--vp-c-text-1);
}

.lx-btn--primary {
  border-color: transparent;
  background: var(--vp-button-brand-bg);
  color: var(--vp-button-brand-text);
}

.lx-btn--primary:hover {
  border-color: transparent;
  background: var(--vp-button-brand-hover-bg);
  color: var(--vp-button-brand-hover-text);
}

/* Inner width needed = text column (364px) + art ((spread + 17) cells) + 2 margin cells:
   L 828, M 764, S 716, XS (matrix only) 668. */
@container (max-width: 827px) {
  .art-l {
    display: none;
  }

  .art-m {
    display: block;
  }
}

@container (max-width: 763px) {
  .art-m {
    display: none;
  }

  .art-s {
    display: block;
  }
}

@container (max-width: 715px) {
  .art-s {
    display: none;
  }

  .art-xs {
    display: block;
  }
}

@container (max-width: 667px) {
  .lx-hero__art {
    display: none;
  }

  .lx-hero__text {
    max-width: none;
    min-height: 0;
  }

  .lx-hero::before {
    background: color-mix(in srgb, var(--vp-c-bg) 60%, transparent);
  }
}

@container (max-width: 520px) {
  .lx-hero__text :slotted(h1) {
    font-size: 32px;
  }
}
</style>
