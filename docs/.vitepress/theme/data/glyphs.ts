// Line icons shared by the architecture diagram and the page cards.
// Every glyph is drawn on a 24px grid with one 2px round stroke, the same weight as the
// boxes and arrows of the diagram.
export const glyphs = {
  server: 'M4 4h16v6H4zM4 14h16v6H4zM8 7h.01M8 17h.01',
  gemm: 'M10 14H3V3h11v7M10 10h11v11H10z',
  cube: 'M12 3l8 4.5v9L12 21l-8-4.5v-9zM4 7.5l8 4.5 8-4.5M12 12v9',
  function: 'M16 5c-2.5-.6-3.7.6-4.1 2.7L10 17.3c-.4 2.1-1.6 3.3-4 2.7M8 11h8',
  layers: 'M12 3l9 5-9 5-9-5zM3 13l9 5 9-5',
  plug: 'M9 2v5M15 2v5M6 7h12v4a6 6 0 0 1-12 0zM12 17v5',
  swap: 'M4 8h15M15 4l4 4-4 4M20 16H5M9 12l-4 4 4 4',
  bolt: 'M13 2L5 14h6l-1 8 8-12h-6z',
  graph:
    'M3.5 6a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0-5 0M15.5 6a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0-5 0M9.5 18a2.5 2.5 0 1 0 5 0a2.5 2.5 0 1 0-5 0M8.5 6h7M7.1 8.3l3.8 7.4M16.9 8.3l-3.8 7.4',
  code: 'M8 7l-5 5 5 5M16 7l5 5-5 5M14 4l-4 16',
  dispatch: 'M3 12h18M9 12l6-7h6M9 12l6 7h6',
  chip: 'M7 7h10v10H7zM10 2v3M14 2v3M10 19v3M14 19v3M2 10h3M2 14h3M19 10h3M19 14h3',
  table: 'M3 5h18v14H3zM3 10h18M9 10v9',
  brackets: 'M8 4H5v16h3M16 4h3v16h-3M12 9v6M9 12h6',
  terminal: 'M3 5h18v14H3zM7 10l3 2-3 2M13 15h4',
  check: 'M3 12a9 9 0 1 0 18 0a9 9 0 1 0-18 0M8 12l3 3 5-6',
  gauge: 'M5.6 18.4a9 9 0 1 1 12.8 0M12 12l4-4',
  // Hardware icons for the benchmark pages and the copy button, from Lucide (lucide.dev, ISC licence).
  'gpu-rack': 'M4 2h16a2 2 0 0 1 2 2v4a2 2 0 0 1 -2 2h-16a2 2 0 0 1 -2 -2v-4a2 2 0 0 1 2 -2zM4 14h16a2 2 0 0 1 2 2v4a2 2 0 0 1 -2 2h-16a2 2 0 0 1 -2 -2v-4a2 2 0 0 1 2 -2zM6 6L6.01 6M6 18L6.01 18',
  'gpu-workstation': 'M7 2h10a2 2 0 0 1 2 2v16a2 2 0 0 1 -2 2h-10a2 2 0 0 1 -2 -2v-16a2 2 0 0 1 2 -2zM15 14h.01M9 6h6M9 10h6',
  'gpu-card': 'M2 17h18a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2H2M2 21V3M7 17v3a1 1 0 0 0 1 1h5a1 1 0 0 0 1-1v-3M14 11a2 2 0 1 0 4 0a2 2 0 1 0 -4 0M6 11a2 2 0 1 0 4 0a2 2 0 1 0 -4 0',
  'gpu-soc': 'M12 20v2M12 2v2M17 20v2M17 2v2M2 12h2M2 17h2M2 7h2M20 12h2M20 17h2M20 7h2M7 20v2M7 2v2M6 4h12a2 2 0 0 1 2 2v12a2 2 0 0 1 -2 2h-12a2 2 0 0 1 -2 -2v-12a2 2 0 0 1 2 -2zM9 8h6a1 1 0 0 1 1 1v6a1 1 0 0 1 -1 1h-6a1 1 0 0 1 -1 -1v-6a1 1 0 0 1 1 -1z',
  copy: 'M10 8h10a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H10a2 2 0 0 1-2-2V10a2 2 0 0 1 2-2zM4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2',
  tick: 'M20 6 9 17l-5-5',
} as const

export type Glyph = keyof typeof glyphs
