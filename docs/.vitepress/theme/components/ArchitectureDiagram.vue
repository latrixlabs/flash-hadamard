<script setup lang="ts">
import { withBase } from 'vitepress'
import ArchIcon from './ArchIcon.vue'
import { apps, bindings, core, kernels, matrices, python, stacks } from '../data/architecture'
</script>

<template>
  <figure class="lx-arch">
    <div class="canvas">
      <div class="center">
        <section class="box">
          <h4>Inference stacks</h4>
          <ul>
            <li v-for="[name, logo] in stacks" :key="name">
              <i class="logo"><b :style="{ '--mark': `url(${withBase(logo)})` }" /></i><span>{{ name }}</span>
            </li>
          </ul>
        </section>

        <div class="arrows"><i class="arrow"><b>calls</b></i></div>

        <div class="frame">
          <p class="frame__label">flash-hadamard</p>

          <section class="box">
            <h4>{{ python.title }}</h4>
            <ul>
              <li v-for="[name, glyph] in python.items" :key="name">
                <ArchIcon :glyph="glyph" :tone="python.tone" /><span>{{ name }}</span>
              </li>
            </ul>
          </section>

          <div class="arrows">
            <i class="arrow" style="--x: calc(var(--slot) / -2)"><b>eager</b></i>
            <i class="arrow" style="--x: calc(var(--slot) / 2)"><b>compile, autograd</b></i>
          </div>

          <section class="box">
            <h4>{{ bindings.title }}</h4>
            <ul>
              <li v-for="[name, glyph] in bindings.items" :key="name">
                <ArchIcon :glyph="glyph" :tone="bindings.tone" /><span>{{ name }}</span>
              </li>
            </ul>
          </section>

          <div class="arrows"><i class="arrow" /></div>

          <section class="box">
            <h4>{{ core.title }}</h4>
            <ul>
              <li v-for="[name, glyph] in core.items" :key="name">
                <ArchIcon :glyph="glyph" :tone="core.tone" /><span>{{ name }}</span>
              </li>
            </ul>
          </section>

          <div class="arrows"><i class="arrow"><b>by compute capability</b></i></div>

          <section class="box">
            <h4>{{ kernels.title }}</h4>
            <ul>
              <li v-for="[name, glyph] in kernels.items" :key="name">
                <ArchIcon :glyph="glyph" :tone="kernels.tone" /><span>{{ name }}</span>
              </li>
            </ul>
          </section>
        </div>
      </div>

      <section class="box side side--left">
        <h4>{{ matrices.title }}</h4>
        <ul>
          <li v-for="[name, glyph] in matrices.items" :key="name">
            <ArchIcon :glyph="glyph" :tone="matrices.tone" /><span>{{ name }}</span>
          </li>
        </ul>
      </section>
      <i class="harrow harrow--right"><b>H<sub>q</sub></b></i>

      <section class="box side side--right">
        <h4>{{ apps.title }}</h4>
        <ul>
          <li v-for="[name, glyph] in apps.items" :key="name">
            <ArchIcon :glyph="glyph" :tone="apps.tone" /><span>{{ name }}</span>
          </li>
        </ul>
      </section>
      <i class="harrow harrow--left"><b>links</b></i>
    </div>
  </figure>
</template>

<style scoped>
/* One 8px unit, one 2px line weight, one 8px radius. Every size and position below is
   derived from these variables, so boxes, arrows and icons land on whole pixels. */
.lx-arch {
  --slot: min(88px, calc((100cqw - 64px) / 4)); /* one icon + label */
  --pad: 16px; /* box and frame padding, measured from the outer edge */
  --line: 2px;
  --box-w: calc(4 * var(--slot) + 2 * var(--pad));
  --box-h: 128px; /* pad + title 16 + 16 + icon 40 + 8 + label 16 + pad */
  --gap: 48px; /* every arrow: 40px shaft + 8px head */
  --side-w: calc(var(--slot) + 2 * var(--pad));
  --side-gap: calc(var(--gap) - var(--pad));
  --side-h: calc(2 * var(--box-h) + var(--gap));
  --y-python: calc(var(--box-h) + 2 * var(--gap)); /* stacks box, arrow, frame header */
  --pitch: calc(var(--box-h) + var(--gap));

  --c-box: color-mix(in srgb, var(--vp-c-text-1) 18%, var(--vp-c-bg));
  --c-line: color-mix(in srgb, var(--vp-c-text-1) 62%, var(--vp-c-bg));

  container-type: inline-size;
  margin: 32px 0;
}

.canvas {
  position: relative;
  width: calc(var(--box-w) + 2 * var(--pad) + 2 * var(--side-gap) + 2 * var(--side-w));
  margin: 0 auto;
}

.center {
  width: calc(var(--box-w) + 2 * var(--pad));
  margin: 0 auto;
}

/* ---------------------------------------------------------------- boxes */

.box {
  box-sizing: border-box;
  width: var(--box-w);
  height: var(--box-h);
  margin: 0 auto;
  padding: calc(var(--pad) - var(--line));
  border: var(--line) solid var(--c-box);
  border-radius: var(--lx-radius);
  background: var(--vp-c-bg);
}

.box h4 {
  margin: 0 0 16px;
  font-size: 13px;
  line-height: 16px;
  font-weight: 600;
  letter-spacing: 0;
  color: var(--vp-c-text-1);
}

.box ul {
  display: flex;
  justify-content: center;
  margin: 0;
  padding: 0;
  list-style: none;
}

.box li {
  display: flex;
  flex-direction: column;
  align-items: center;
  width: var(--slot);
  margin: 0;
}

.box li span {
  margin-top: 8px;
  font-size: 12.5px;
  line-height: 16px;
  font-weight: 500;
  white-space: nowrap;
  color: var(--vp-c-text-1);
}

/* Project marks: the logo file is used as a mask, so it takes the badge's foreground
   colour and matches the stroke icons in both themes. */
.logo {
  --tone: #0f0f0e;
  --tone-fg: #ffffff;
  display: grid;
  place-items: center;
  width: 40px;
  height: 40px;
  border-radius: var(--lx-radius);
  background: var(--tone);
}

.dark .logo {
  --tone: #f6f5f3;
  --tone-fg: #0f0f0e;
}

.logo b {
  width: 24px;
  height: 24px;
  background: var(--tone-fg);
  -webkit-mask: var(--mark) center / contain no-repeat;
  mask: var(--mark) center / contain no-repeat;
}

/* ---------------------------------------------------------------- frame */

.frame {
  box-sizing: border-box;
  padding: calc(var(--pad) - var(--line));
  border: var(--line) dashed var(--c-box);
  border-radius: var(--lx-radius);
}

.frame__label {
  height: 16px;
  margin: 0 0 16px;
  font-size: 13px;
  line-height: 16px;
  font-weight: 600;
  color: var(--vp-c-text-1);
}

/* ---------------------------------------------------------------- arrows */

.arrows {
  position: relative;
  height: var(--gap);
}

.arrow,
.harrow {
  position: absolute;
  font-style: normal;
}

.arrow b,
.harrow b {
  position: absolute;
  font-size: 12px;
  line-height: 16px;
  font-weight: 500;
  white-space: nowrap;
  color: var(--vp-c-text-2);
}

.arrow::before,
.arrow::after,
.harrow::before,
.harrow::after {
  content: '';
  position: absolute;
}

/* down: 40px shaft, 8px head whose tip touches the next box */
.arrow {
  top: 0;
  left: calc(50% + var(--x, 0px));
  width: 0;
  height: var(--gap);
}

.arrow::before {
  top: 0;
  left: calc(var(--line) / -2);
  width: var(--line);
  height: calc(var(--gap) - 8px);
  background: var(--c-line);
}

.arrow::after {
  top: calc(var(--gap) - 8px);
  left: -5px;
  border-top: 8px solid var(--c-line);
  border-right: 5px solid transparent;
  border-left: 5px solid transparent;
}

.arrow b {
  top: 12px;
  left: 12px;
}

/* sideways: same shaft and head, drawn over the dashed frame */
.harrow {
  z-index: 1;
  width: var(--gap);
  height: 0;
}

.harrow::before {
  top: calc(var(--line) / -2);
  width: calc(var(--gap) - 8px);
  height: var(--line);
  background: var(--c-line);
}

.harrow::after {
  top: -5px;
  border-top: 5px solid transparent;
  border-bottom: 5px solid transparent;
}

.harrow b {
  bottom: 6px;
  width: var(--side-gap);
  text-align: center;
}

.harrow--right {
  top: calc(var(--y-python) + var(--box-h) / 2);
  left: var(--side-w);
}

.harrow--right::before {
  left: 0;
}

.harrow--right::after {
  left: calc(var(--gap) - 8px);
  border-left: 8px solid var(--c-line);
}

.harrow--right b {
  left: 0;
}

.harrow--left {
  top: calc(var(--y-python) + 2 * var(--pitch) + var(--box-h) / 2);
  right: var(--side-w);
}

.harrow--left::before {
  left: 8px;
}

.harrow--left::after {
  left: 0;
  border-right: 8px solid var(--c-line);
}

.harrow--left b {
  right: 0;
}

/* ---------------------------------------------------------------- side boxes */

.side {
  position: absolute;
  width: var(--side-w);
  height: var(--side-h);
}

.side ul {
  flex-direction: column;
  gap: 24px;
}

.side--left {
  top: var(--y-python);
  left: 0;
}

.side--right {
  top: calc(var(--y-python) + 2 * var(--pitch));
  right: 0;
}

/* ---------------------------------------------------------------- narrow */

@container (max-width: 719px) {
  .canvas {
    width: calc(var(--box-w) + 2 * var(--pad));
  }

  .side {
    position: static;
    width: var(--box-w);
    height: var(--box-h);
    margin-top: var(--pad);
  }

  .side ul {
    flex-direction: row;
    gap: 0;
  }

  .harrow {
    display: none;
  }
}
</style>
