#!/usr/bin/env node
// Builds one version of the documentation and places it in the published site tree
// (the layout is described in .vitepress/versions.ts).
//
//   node scripts/publish.mjs release --site <dir>   pinned copy at v<major.minor>/, and
//                                                   the site root if it is the newest line
//   node scripts/publish.mjs dev --site <dir>       main-branch copy at dev/
//
// The version comes from pyproject.toml; --release X.Y.Z overrides it. <dir> is the
// directory served at /flash-hadamard/ (a checkout of the gh-pages branch in CI).
import { execFileSync } from 'node:child_process'
import { cpSync, existsSync, mkdirSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const docs = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const vitepress = join(docs, 'node_modules/vitepress/bin/vitepress.js')

function fail(message) {
  console.error(`publish: ${message}`)
  process.exit(1)
}

const args = process.argv.slice(2)
const channel = args[0]
const option = (name) => (args.includes(name) ? args[args.indexOf(name) + 1] : undefined)
if (channel !== 'release' && channel !== 'dev') fail('usage: publish.mjs <release|dev> --site <dir> [--release X.Y.Z]')
if (!option('--site')) fail('--site <dir> is required')
const site = resolve(option('--site'))

const pyproject = readFileSync(join(docs, '../pyproject.toml'), 'utf8')
const release = option('--release') ?? pyproject.match(/^version\s*=\s*"([^"]+)"/m)?.[1]
const parts = release?.match(/^(\d+)\.(\d+)\.(\d+)(?:\.post\d+)?$/)
if (channel === 'release' && !parts) fail(`"${release}" is not a final X.Y.Z version; pre-releases are only published as dev`)
const line = parts ? `${parts[1]}.${parts[2]}` : undefined
const baseRelease = parts ? `${parts[1]}.${parts[2]}.${parts[3]}` : release

// Entries of the site root that do not belong to the latest release's build.
const isVersionDir = (name) => name === 'dev' || /^v\d+\.\d+$/.test(name)
const isKept = (name) => isVersionDir(name) || ['.git', '.nojekyll', 'CNAME', 'versions.json'].includes(name)

function build(id) {
  const out = join(docs, 'build/publish', id)
  rmSync(out, { recursive: true, force: true })
  const env = { ...process.env, DOCS_VERSION: id === 'latest' ? '' : id, DOCS_RELEASE: baseRelease }
  execFileSync(process.execPath, [vitepress, 'build', '--outDir', out], { cwd: docs, env, stdio: 'inherit' })
  return out
}

function place(out, dir) {
  rmSync(join(site, dir), { recursive: true, force: true })
  cpSync(out, join(site, dir), { recursive: true })
}

mkdirSync(site, { recursive: true })
const manifestPath = join(site, 'versions.json')
const manifest = existsSync(manifestPath) ? JSON.parse(readFileSync(manifestPath, 'utf8')) : { latest: null, versions: [], dev: false }

if (channel === 'dev') {
  place(build('dev'), 'dev')
  manifest.dev = true
} else {
  place(build(line), `v${line}`)
  const newestFirst = (a, b) => {
    const [x, y] = [a.id.split('.').map(Number), b.id.split('.').map(Number)]
    return y[0] - x[0] || y[1] - x[1]
  }
  manifest.versions = [...manifest.versions.filter((v) => v.id !== line), { id: line, release: baseRelease }].sort(newestFirst)
  manifest.latest = manifest.versions[0].id

  if (manifest.latest === line) {
    const out = build('latest')
    const clash = readdirSync(out).find(isVersionDir)
    if (clash) fail(`the build has a top-level "${clash}", which is reserved for a version directory`)
    for (const name of readdirSync(site)) if (!isKept(name)) rmSync(join(site, name), { recursive: true, force: true })
    cpSync(out, site, { recursive: true })
  }
}

writeFileSync(manifestPath, JSON.stringify(manifest, null, 2) + '\n')
writeFileSync(join(site, '.nojekyll'), '') // GitHub Pages: serve the files as they are
console.log(`publish: ${channel === 'dev' ? 'dev' : `v${release}`} -> ${site} (latest: ${manifest.latest ?? 'none'})`)
