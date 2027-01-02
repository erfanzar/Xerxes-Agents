// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement, ReactNode } from 'react'

const P = (d: string): ReactElement => <path d={d} />

/** The phone's line icons, drawn on one 24px grid. */
const GLYPHS = {
  command: P('M5 7l5.5 5L5 17M12.5 17H19'),
  question: P('M9 9a3 3 0 1 1 4.5 2.6c-1 .6-1.5 1.2-1.5 2.4M12 18h.01'),
  plan: P('M5 7h14M5 12h11M5 17h7'),
  hidden: P('M4 4l16 16M9.9 5.6A9 9 0 0 1 12 5.4c5 0 8 4.6 8.8 6.6a13 13 0 0 1-2.6 3.7M6.2 7.7A13 13 0 0 0 3.2 12c.8 2 3.8 6.6 8.8 6.6 1.4 0 2.7-.4 3.8-.9'),
  check: P('M6.5 12.5l3.7 3.7 7.3-7.7'),
  cross: P('M8 8l8 8M16 8l-8 8'),
  cloud: P('M4 4l16 16M8.5 8.2A5.5 5.5 0 0 0 7 19h9.5M19.6 17.6A4 4 0 0 0 17 11a5.5 5.5 0 0 0-4.8-4'),
  back: P('M14.5 5.5L8 12l6.5 6.5'),
  chev: P('M9.5 6l6 6-6 6'),
  down: P('M6 9.5l6 6 6-6'),
  plus: P('M12 5v14M5 12h14'),
  more: <path d="M6 12h.01M12 12h.01M18 12h.01" strokeWidth={2.8} />,
  close: P('M6.5 6.5l11 11M17.5 6.5l-11 11'),
  inbox: P('M3.5 13.5 6 5.5h12l2.5 8v3.7a1.8 1.8 0 0 1-1.8 1.8H5.3a1.8 1.8 0 0 1-1.8-1.8v-3.7Zm0 0h5l1.4 2.4h4.2l1.4-2.4h5'),
  tasks: P('M9 6h11M9 12h11M9 18h11M4.5 6h.01M4.5 12h.01M4.5 18h.01'),
  pulse: P('M3 12h4l2.5-6 5 12 2.5-6h4'),
  you: <><circle cx="12" cy="8" r="3.8" /><path d="M4.5 20c.8-3.8 3.8-5.8 7.5-5.8s6.7 2 7.5 5.8" /></>,
  search: <><circle cx="10.5" cy="10.5" r="6" /><path d="M15 15l4.5 4.5" /></>,
  filter: P('M4 7h16M7 12h10M10 17h4'),
  diff: P('M12 4.5v8M8 8.500h8M8 18h8'),
  agents: <><circle cx="12" cy="5.5" r="2.5" /><circle cx="6" cy="18.5" r="2.5" /><circle cx="18" cy="18.5" r="2.5" /><path d="M12 8v4M6 16v-2.5A1.5 1.5 0 0 1 7.5 12h9a1.5 1.5 0 0 1 1.5 1.5V16" /></>,
  tune: <><path d="M4 8h9M18 8h2M4 16h2M11 16h9" /><circle cx="15.5" cy="8" r="2.3" /><circle cx="8.5" cy="16" r="2.3" /></>,
  mic: <><rect x="9" y="3" width="6" height="11" rx="3" /><path d="M5.5 11.5a6.5 6.5 0 0 0 13 0M12 18v3" /></>,
  micoff: P('M4 4l16 16M9 9v2a3 3 0 0 0 4.5 2.6M15 11V6a3 3 0 0 0-5.7-1.3M5.5 11.5a6.5 6.5 0 0 0 10 5.5M12 18v3'),
  wave: P('M4 10.5v3M8 7.5v9M12 4.5v15M16 7.5v9M20 10.5v3'),
  up: P('M12 19V5.5M6 11.3l6-6 6 6'),
  stop: <rect x="7.5" y="7.5" width="9" height="9" rx="1.8" fill="currentColor" />,
  chat: P('M5 5.5h14a1.5 1.5 0 0 1 1.5 1.5v8a1.5 1.5 0 0 1-1.5 1.5h-7L8 20v-3.5H5A1.5 1.5 0 0 1 3.5 15V7A1.5 1.5 0 0 1 5 5.5Z'),
  end: <path d="M3 15.500q-1.500-1.800 0-4.200c4.500-5 13.500-5 18 0q1.500 2.400 0 4.200l-3.600-.8q-.9-.2-.9-1.800v-1.700q-4.500-1.600-9 0v1.700q0 1.600-.9 1.800z" fill="currentColor" stroke="none" />,
  laptop: <><rect x="4.5" y="5" width="15" height="10.5" rx="1.8" /><path d="M2.5 19h19" /></>,
  phone: <><rect x="7" y="3" width="10" height="18" rx="2.4" /><path d="M11 18h2" /></>,
  bell: P('M6 16.5V11a6 6 0 0 1 12 0v5.5l1.5 1.5h-15L6 16.5ZM10 20.500h4'),
  shield: P('M12 3.5l7 2.5v5.5c0 4.5-3 7.5-7 9-4-1.5-7-4.5-7-9V6l7-2.5Z'),
  eye: <><path d="M3.2 12C4 10 7 5.4 12 5.4s8 4.6 8.800 6.600c-.8 2-3.800 6.600-8.800 6.600S4 14 3.200 12Z" /><circle cx="12" cy="12" r="2.6" /></>,
  auto: P('M5 12a7 7 0 0 1 12-5l2 2M19 12a7 7 0 0 1-12 5l-2-2M19 4.500V9h-4.500M5 19.500V15h4.500'),
  chip: <><rect x="6.5" y="6.5" width="11" height="11" rx="2" /><path d="M9.5 3.500v3M14.500 3.500v3M9.500 17.500v3M14.500 17.500v3M3.500 9.500h3M3.500 14.500h3M17.500 9.500h3M17.500 14.500h3" /></>,
  file: P('M7 3.500h7l4 4V19a1.500 1.500 0 0 1-1.500 1.500h-9.500A1.500 1.500 0 0 1 5.500 19V5A1.500 1.500 0 0 1 7 3.500ZM14 3.500V8h4'),
  pen: P('M5 19l1-4L16.500 4.500l3 3L9 18l-4 1Z'),
  trash: P('M5 7h14M10 7V4.500h4V7M7 7l1 12.500h8L17 7'),
  flag: P('M6 21V4.500h11l-2 4 2 4H6'),
  cam: <><path d="M4 8.500A1.500 1.500 0 0 1 5.500 7h2L9 5h6l1.500 2h2A1.500 1.500 0 0 1 20 8.500v8a1.500 1.500 0 0 1-1.500 1.500h-13A1.500 1.500 0 0 1 4 16.500v-8Z" /><circle cx="12" cy="12.3" r="3" /></>,
  img: <><rect x="4" y="5" width="16" height="14" rx="2.2" /><path d="M4.500 16l4.500-4 3.500 3 2.500-2 4.500 4" /><path d="M9 9h.01" strokeWidth={2.4} /></>,
  qr: <><path d="M4 9V5.500A1.500 1.500 0 0 1 5.500 4H9M15 4h3.500A1.500 1.500 0 0 1 20 5.500V9M20 15v3.500a1.500 1.500 0 0 1-1.500 1.500H15M9 20H5.500A1.500 1.500 0 0 1 4 18.500V15" /><path d="M9 9h2v2H9zM13 9h2v2h-2zM9 13h2v2H9zM14 14h1v1" /></>,
} satisfies Readonly<Record<string, ReactNode>>

export type GlyphName = keyof typeof GLYPHS

export function Glyph({ name, size = 22 }: { name: GlyphName; size?: number }): ReactElement {
  return (
    <svg className="glyph" viewBox="0 0 24 24" width={size} height={size} fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {GLYPHS[name]}
    </svg>
  )
}

/** Solid tile: something is waiting for a person. Nothing else in the app uses it. */
export function NeedsTile({ name }: { name: GlyphName }): ReactElement {
  return <span className="needs-tile" aria-hidden="true"><Glyph name={name} size={18} /></span>
}
