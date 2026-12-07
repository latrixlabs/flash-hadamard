// Markdown copy of a page for "Copy page": the page source with everything that only
// exists as a component written out as text (charts as tables of their data, the
// architecture diagram as a list, page cards as links) and with absolute URLs.
import { sections } from '../sections'
import { apps, bindings, core, kernels, matrices, python, stacks, type Layer } from './data/architecture'
import { charts, rankings, type ChartSpec, type RankSpec } from './data/benchmarks'

export interface PageContext {
  /** Absolute URL of the page. */
  url: string
  /** Absolute URL of a site link such as '/quick-start-guide'. */
  site: (link: string) => string
  /** Absolute URL of an image on the page, by alt text (image files are renamed by the build). */
  image: (alt: string) => string | undefined
  /** First line of the copy, e.g. 'flash-hadamard v0.5.0 documentation'. */
  label: string
}

const cell = (text: string) => text.replace(/\s*\n\s*/g, ' ').replace(/\|/g, '\\|')
const row = (cells: string[]) => `| ${cells.join(' | ')} |`

function table(head: string[], rows: string[][], numericFrom: number): string {
  const rule = head.map((_, i) => (i >= numericFrom ? '---:' : '---'))
  return [row(head.map(cell)), row(rule), ...rows.map((r) => row(r.map(cell)))].join('\n')
}

function chart(spec: ChartSpec): string {
  const about = [spec.unit, spec.note, spec.lowerIsBetter ? 'lower is better' : ''].filter(Boolean).join('; ')
  const rows = spec.categories.map((c, i) => [c, ...spec.series.map((s) => (s.values[i] == null ? 'not measured' : String(s.values[i])))])
  const out = [`**${spec.title}** (${about})`, '', table([spec.xLabel ?? '', ...spec.series.map((s) => s.name)], rows, 1)]
  if (spec.reference) out.push('', `Reference line: ${spec.reference.label}, ${spec.reference.value} ${spec.unit}.`)
  return out.join('\n')
}

function ranking(spec: RankSpec): string {
  const rows = spec.rows.map((r) => [r.label, r.detail ?? '', `${r.value}${spec.unit}`])
  return [`**${spec.title}**${spec.note ? ` (${spec.note})` : ''}`, '', table(['Item', 'Detail', 'Value'], rows, 2)].join('\n')
}

function diagram(): string {
  const names = (items: [string, string][]) => items.map(([name]) => name).join(', ')
  const layer = (l: Layer, detail = '') => `${l.title}${detail}: ${names(l.items)}`
  return [
    `- Inference stacks (${names(stacks)}) call flash-hadamard.`,
    '- Inside flash-hadamard, each layer calls the one below it:',
    `  1. ${layer(python)}`,
    `  2. ${layer(bindings, ' (eager calls take the fast path; compile and autograd take the custom ops)')}`,
    `  3. ${layer(core)}`,
    `  4. ${layer(kernels, ', chosen by compute capability')}`,
    `- ${matrices.title} (${names(matrices.items)}) supply the matrix H_q to the ${python.title}.`,
    `- ${apps.title} (${names(apps.items)}) link the ${core.title} directly.`,
  ].join('\n')
}

function component(name: string, attrs: string, ctx: PageContext): string | undefined {
  const attr = (key: string) => attrs.match(new RegExp(`${key}="([^"]*)"`))?.[1] ?? ''
  switch (name) {
    case 'BenchChart':
      return chart(charts[attr('id') as keyof typeof charts])
    case 'RankChart':
      return ranking(rankings[attr('id') as keyof typeof rankings])
    case 'ArchitectureDiagram':
      return diagram()
    case 'PageCards': {
      const pages = sections.flatMap((s) => s.items).find((p) => p.link === attr('parent'))?.items ?? []
      return pages.map((p) => `- [${p.text}](${ctx.site(p.link)}): ${p.summary}`).join('\n')
    }
    case 'DocSections':
      return sections
        .map((s) => [`### ${s.title}`, '', ...s.items.map((p) => `- [${p.text}](${ctx.site(p.link)})`)].join('\n'))
        .join('\n\n')
  }
}

function links(line: string, ctx: PageContext): string {
  return line.replace(/(!?)\[([^\]]*)\]\(([^)\s]+)\)/g, (match, bang: string, text: string, href: string) => {
    if (/^([a-z][a-z0-9+.-]*:|#)/i.test(href)) return match
    const page = href.replace(/\.md(?=#|$)/, '').replace(/(^|\/)index(?=#|$)/, '$1')
    const url = (bang && ctx.image(text)) || new URL(page, ctx.url).href
    return `${bang}[${text}](${url})`
  })
}

export function pageMarkdown(source: string, ctx: PageContext): string {
  const out: string[] = []
  let fence = ''
  for (const line of source.replace(/^---\n[\s\S]*?\n---\n/, '').split('\n')) {
    const mark = line.match(/^\s*(`{3,}|~{3,})/)?.[1]
    if (mark && (!fence || mark.startsWith(fence))) fence = fence ? '' : mark
    if (fence || mark) {
      out.push(line)
      continue
    }
    const tag = line.match(/^<\/?([A-Z]\w*)\b([^>]*)>\s*$/)
    if (tag) {
      const text = component(tag[1], tag[2], ctx)
      if (text) out.push(text)
      continue
    }
    out.push(links(line, ctx))
  }
  const body = out.join('\n').replace(/\n{3,}/g, '\n\n').trim()
  return `<!-- ${ctx.label}: ${ctx.url} -->\n\n${body}\n`
}
