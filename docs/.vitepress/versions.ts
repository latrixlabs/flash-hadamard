// Versioned documentation. The published site holds several builds side by side:
//
//   /flash-hadamard/          latest release
//   /flash-hadamard/v0.5/     one pinned copy per release line (patch releases overwrite it)
//   /flash-hadamard/dev/      main branch
//   /flash-hadamard/versions.json
//
// scripts/publish.mjs assembles that tree; the theme reads versions.json at run time, so
// copies built long ago still list the releases that came after them.

export const siteOrigin = 'https://docs.latrixlabs.com'
export const siteRoot = '/flash-hadamard/'

/** Which copy a build is: 'latest', a release line such as '0.5', or 'dev'. */
export type BuildId = string

export interface DocsBuild {
  id: BuildId
  /** Package version the pages were built from, e.g. '0.5.0'. */
  release: string
}

export interface VersionManifest {
  /** Release line served at the site root. */
  latest: string
  /** Release lines, newest first. */
  versions: { id: string; release: string }[]
  /** Whether a main-branch build is published. */
  dev: boolean
}

export function buildPath(id: BuildId): string {
  if (id === 'latest') return siteRoot
  return id === 'dev' ? `${siteRoot}dev/` : `${siteRoot}v${id}/`
}
