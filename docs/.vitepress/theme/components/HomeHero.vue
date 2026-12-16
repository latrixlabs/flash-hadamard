<script setup lang="ts">
import { withBase } from 'vitepress'
</script>

<template>
  <section class="lx-hero">
    <div class="lx-hero__layout">
      <div class="lx-hero__text">
        <div class="lx-hero__label"><span aria-hidden="true">░▒▓█</span> Computation</div>
        <slot />
        <div class="lx-hero__actions">
          <a class="lx-btn lx-btn--primary" :href="withBase('/quick-start-guide')">Quick Start</a>
          <a class="lx-btn" :href="withBase('/reference/python-api')">Python API</a>
        </div>
      </div>
      <div class="lx-hero__art" aria-hidden="true"></div>
    </div>
  </section>
</template>

<style scoped>
.lx-hero {
  container-type: inline-size;
  margin-bottom: 40px;
  border: 1px solid var(--lx-figure-rule);
  border-radius: var(--lx-radius);
  background: var(--vp-c-bg);
  overflow: hidden;
}

.lx-hero__layout {
  display: grid;
  grid-template-columns: 48% 52%;
  align-items: center;
}

.lx-hero__text {
  padding: 5cqw 0 5cqw 5cqw;
}

.lx-hero__label {
  display: flex;
  align-items: center;
  gap: 10px;
  color: var(--lx-computation);
  font-size: 13px;
  font-weight: 500;
}

.lx-hero__label span { letter-spacing: 2px; }
.lx-hero :deep(.header-anchor) { display: none; }

.lx-hero__text :slotted(h1) {
  margin: 18px 0 0;
  padding: 0;
  border: 0;
  font: 520 min(5.6cqw, 56px)/1.05 var(--vp-font-family-base);
  letter-spacing: -0.055em;
  overflow-wrap: normal;
}

.lx-hero__actions {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-top: 26px;
}

.lx-btn {
  display: inline-flex;
  align-items: center;
  height: 38px;
  padding: 0 14px;
  border: 1px solid var(--lx-figure-rule);
  border-radius: var(--lx-radius);
  color: var(--vp-c-text-1);
  font-size: 14px;
  font-weight: 500;
  text-decoration: none;
}

.lx-btn--primary {
  background: var(--vp-c-text-1);
  border-color: var(--vp-c-text-1);
  color: var(--vp-c-bg);
}

.lx-btn:is(:hover, :focus-visible) {
  background: var(--lx-computation);
  border-color: var(--lx-computation);
  color: var(--vp-c-bg);
}

.lx-hero__art {
  aspect-ratio: 680 / 420;
  background: url('../../../source/_static/brand/transform-light.svg') center / contain no-repeat;
}

.dark .lx-hero__art {
  background-image: url('../../../source/_static/brand/transform-dark.svg');
}

@container (max-width: 580px) {
  .lx-hero__layout { grid-template-columns: 100%; }
  .lx-hero__text { padding: 20px 7cqw 10px; }
  .lx-hero__text :slotted(h1) { font-size: min(11cqw, 44px); }
  .lx-hero__actions { margin-top: 20px; }
  .lx-hero__art { width: min(100%, 380px); justify-self: center; }
}
</style>
