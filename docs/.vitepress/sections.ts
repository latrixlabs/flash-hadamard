// Single source of truth for the documentation tree: drives both the sidebar
// (config.mts) and the section index on the home page (DocSections.vue).

import type { Glyph } from './theme/data/glyphs'

export interface DocPage {
  text: string
  link: string
  /** Sub-pages: a collapsible group in the sidebar and cards on the parent page. */
  items?: (DocPage & { summary: string; glyph: Glyph })[]
}

export type SectionTone = 'blue' | 'violet' | 'orange' | 'nvidia' | 'teal' | 'ink'

export interface DocSection {
  title: string
  /** Accent colour of the section: sidebar mark, active indicator, link underlines. */
  tone: SectionTone
  items: DocPage[]
}

export const sections: DocSection[] = [
  {
    title: 'Getting Started',
    tone: 'blue',
    items: [
      { text: 'Quick Start', link: '/quick-start-guide' },
      { text: 'Build & Installation', link: '/installation/build-from-source' },
    ],
  },
  {
    title: 'Core Features',
    tone: 'violet',
    items: [
      { text: 'Catalogs & Exact Autograd', link: '/features/catalogs-and-autograd' },
      { text: 'Quantization Producers', link: '/features/quantization-producers' },
      { text: 'RoPE, MoE & Integrations', link: '/features/rope-moe-and-integrations' },
    ],
  },
  {
    title: 'Architecture',
    tone: 'orange',
    items: [
      { text: 'System & ABI Overview', link: '/architecture/overview' },
      { text: 'Multi-Architecture Dispatch', link: '/architecture/multi-arch-dispatch' },
      { text: 'Hopper Kernels', link: '/architecture/hopper-kernels' },
      { text: 'Blackwell Kernels', link: '/architecture/blackwell-kernels' },
    ],
  },
  {
    title: 'Performance',
    tone: 'nvidia',
    items: [
      {
        text: 'Library Comparison',
        link: '/performance/three-way-comparison',
        items: [
          { text: 'Methodology', link: '/performance/comparison/methodology', glyph: 'check', summary: 'How the three libraries were built, timed and checked.' },
          { text: 'Results', link: '/performance/comparison/results', glyph: 'gauge', summary: 'Throughput and decode latency on eight GPUs, and where each library leads.' },
          { text: 'Autograd and Accuracy', link: '/performance/comparison/accuracy', glyph: 'graph', summary: 'Non-power-of-two sizes, gradient checks and error against an FP64 reference.' },
        ],
      },
      { text: 'Hopper', link: '/performance/gh200-benchmarks' },
      {
        text: 'Blackwell',
        link: '/performance/blackwell-benchmarks',
        items: [
          { text: 'B300', link: '/performance/blackwell/b300', glyph: 'gpu-rack', summary: 'Datacenter GPU with HBM3e: throughput, producers and 4-bit GEMM.' },
          { text: 'B200', link: '/performance/blackwell/b200', glyph: 'gpu-rack', summary: 'Datacenter GPU with HBM3e: throughput, catalogs and producers.' },
          { text: 'RTX PRO', link: '/performance/blackwell/rtx-pro', glyph: 'gpu-workstation', summary: 'Workstation cards: RTX PRO 6000, 5000, 4500 and 4000.' },
          { text: 'RTX 5090', link: '/performance/blackwell/rtx-5090', glyph: 'gpu-card', summary: 'Consumer card: throughput, decode latency, catalogs and producers.' },
          { text: 'DGX Spark GB10', link: '/performance/blackwell/dgx-spark', glyph: 'gpu-soc', summary: 'Unified memory system: roofline, L2 sweep and zero-copy.' },
        ],
      },
      { text: 'Ada Lovelace', link: '/performance/ada-benchmarks' },
      { text: 'Ampere', link: '/performance/ampere-benchmarks' },
      { text: 'Qwen4-35B-A3B & Blackwell Rivals', link: '/performance/qwen4-35b-a3b' },
    ],
  },
  {
    title: 'Reference',
    tone: 'teal',
    items: [
      {
        text: 'Python API',
        link: '/reference/python-api',
        items: [
          { text: 'Operators', link: '/reference/python/operators', glyph: 'function', summary: 'The transform and producer functions, with every argument.' },
          { text: 'Integrations', link: '/reference/python/integrations', glyph: 'plug', summary: 'Wrappers for F.scaled_mm, vLLM and SGLang, and offline rotation.' },
          { text: 'Layers and Utilities', link: '/reference/python/layers-and-utilities', glyph: 'layers', summary: 'nn.Module layers, catalog helpers and runtime introspection.' },
        ],
      },
      { text: 'C++20 / CUDA ABI', link: '/reference/cpp-abi' },
      { text: 'Migration', link: '/reference/migration-from-dao' },
    ],
  },
  {
    title: 'Developer Guide',
    tone: 'ink',
    items: [{ text: 'Testing & Sanitizers', link: '/developer/testing-and-sanitizers' }],
  },
]
