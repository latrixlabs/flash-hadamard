// Boxes of the architecture diagram on the overview page. ArchitectureDiagram.vue draws
// them; markdown.ts lists them in the Markdown copy of the page.
import type { ArchGlyph, ArchTone } from '../components/ArchIcon.vue'

export interface Layer {
  title: string
  tone: ArchTone
  items: [name: string, glyph: ArchGlyph][]
}

// External projects carry their own marks, drawn in one colour inside the same badge as
// every other icon (docs/source/public/logos). DeepGEMM has no mark of its own, so it
// uses the one of DeepSeek, which publishes it.
export const stacks: [name: string, logo: string][] = [
  ['vLLM', '/logos/vllm.svg'],
  ['SGLang', '/logos/sglang.png'],
  ['DeepGEMM', '/logos/deepseek.svg'],
  ['PyTorch', '/logos/pytorch.svg'],
]

export const python: Layer = {
  title: 'Python API',
  tone: 'blue',
  items: [
    ['Operators', 'function'],
    ['Layers', 'layers'],
    ['Integrations', 'plug'],
    ['Compat', 'swap'],
  ],
}

export const bindings: Layer = {
  title: 'PyTorch bindings',
  tone: 'blue',
  items: [
    ['Fast path', 'bolt'],
    ['Custom ops', 'graph'],
  ],
}

export const core: Layer = {
  title: 'C++20 core',
  tone: 'green',
  items: [
    ['ABI', 'code'],
    ['Dispatch', 'dispatch'],
  ],
}

export const kernels: Layer = {
  title: 'Kernel backends',
  tone: 'orange',
  items: [
    ['Ampere', 'chip'],
    ['Ada', 'chip'],
    ['Hopper', 'chip'],
    ['Blackwell', 'chip'],
  ],
}

export const matrices: Layer = {
  title: 'Matrices',
  tone: 'red',
  items: [
    ['Sylvester', 'hadamard'],
    ['Catalogs', 'table'],
    ['Custom', 'brackets'],
  ],
}

export const apps: Layer = {
  title: 'C++ apps',
  tone: 'green',
  items: [
    ['Engines', 'terminal'],
    ['Tests', 'check'],
    ['Benchmarks', 'gauge'],
  ],
}
