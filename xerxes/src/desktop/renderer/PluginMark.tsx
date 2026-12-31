// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ReactElement } from 'react'
import { brandMarks, type BrandMark } from './brandMarks.js'

// Brand inks stay fixed; monochrome silhouettes and local artwork follow the shell.
const ink = {
  mono: 'var(--x-title, currentColor)', skill: 'var(--x-working)', plugin: 'var(--x-done)',
  white: 'var(--mark-white)', black: 'var(--mark-black)', linear: 'var(--mark-linear)',
  blue: 'var(--mark-blue)', red: 'var(--mark-red)', yellow: 'var(--mark-yellow)', green: 'var(--mark-green)',
  deepBlue: 'var(--mark-deep-blue)', deepRed: 'var(--mark-deep-red)', fold: 'var(--mark-fold)',
  figma: ['var(--figma-1)', 'var(--figma-2)', 'var(--figma-3)', 'var(--figma-4)', 'var(--figma-5)'],
  slack: ['var(--slack-1)', 'var(--slack-2)', 'var(--slack-3)', 'var(--slack-4)'],
  canva: 'var(--mark-canva)', aqua: 'var(--mark-aqua)', atlassian: 'var(--mark-atlassian)', sky: 'var(--mark-sky)',
  supabase: 'var(--mark-supabase)', pine: 'var(--mark-pine)', stripe: 'var(--mark-stripe)', cloud: 'var(--mark-cloud)', sun: 'var(--mark-sun)',
  neon: 'var(--mark-neon)', context7: 'var(--mark-context7)', wiki: 'var(--mark-wiki)', microsoft: ['var(--ms-1)', 'var(--ms-2)', 'var(--ms-3)', 'var(--ms-4)'],
  dropbox: 'var(--mark-dropbox)', discord: 'var(--mark-discord)', asana: 'var(--mark-asana)',
  monogram: ['var(--monogram-1)', 'var(--monogram-2)', 'var(--monogram-3)', 'var(--monogram-4)', 'var(--monogram-5)'],
} as const

// A shared 24-unit grid without paint-server IDs keeps repeated gallery rows independent.
const artwork = {
  linear: <path fill={ink.linear} d="M3.3 5.3A11 11 0 0 1 18.7 20.7ZM2.4 6.7 17.3 21.6q-1.3.8-2.9 1.1L1.3 9.6q.3-1.6 1.1-2.9M1 11.6 12.4 23A11 11 0 0 1 1 11.6" />,
  notion: <g fill={ink.black}>
    <path d="M2 3 16 1.8q1-.1 2 .6l4 3v15.3L6 22 2 17.6Z" fill={ink.white} stroke={ink.black} strokeWidth="1.5" strokeLinejoin="round" />
    <path d="M1.5 3 6 6.5 22 5v1.7L6.7 8v14L1.5 18ZM8 9.6l3.9-.3 5.1 7V9.9l-1.3-.1v-1l4.2-.4v1l-1.2.4v9l-2.3.4-5.5-7.5v6.6l1.5.1v1l-4.4.4v-1l1.3-.4v-7.7L8 10.6Z" />
  </g>,
  github: <path d="M12 1a11 11 0 0 0-3.5 21.4c.5.2.8 0 .8-.5v-2c-3.3.7-4-1.5-4-1.5-.5-1.3-1.4-1.7-1.4-1.7-1-.7.1-.7.1-.7 1.1.1 1.8 1.2 1.8 1.2 1 1.8 2.7 1.3 3.5 1 .1-.7.4-1.2.8-1.5-2.7-.3-5.5-1.3-5.5-5.8 0-1.3.5-2.4 1.3-3.2-.2-.5-.6-1.7.1-3.3 0 0 1-.3 3.4 1.2a12 12 0 0 1 5.2 0C17 4.1 18 4.4 18 4.4c.7 1.6.3 2.8.1 3.3.8.8 1.3 1.9 1.3 3.2 0 4.5-2.8 5.5-5.5 5.8.5.4.9 1.2.9 2.3v2.9c0 .5.3.7.8.5A11 11 0 0 0 12 1" />,
  google: <g>
    <path fill={ink.red} d="M2.1 7.2A11 11 0 0 1 19.5 4l-3.2 3.1a6.6 6.6 0 0 0-10.6 2.8Z" />
    <path fill={ink.yellow} d="M2.1 7.2 5.7 10a6.6 6.6 0 0 0 0 4l-3.6 2.8a11 11 0 0 1 0-9.6" />
    <path fill={ink.green} d="M2.1 16.8 5.7 14a6.6 6.6 0 0 0 10.4 3.2l3.6 2.8a11 11 0 0 1-17.6-3.2" />
    <path fill={ink.blue} d="M12 10h10.5q1 6-2.8 10l-3.6-2.8q1.6-1 1.9-3H12Z" />
  </g>,
  gmail: <g>
    <path fill={ink.blue} d="M1 7v12q0 1.5 1.5 1.5H6V10Z" />
    <path fill={ink.green} d="M23 7v12q0 1.5-1.5 1.5H18V10Z" />
    <path fill={ink.red} d="M6 5.3 12 10l6-4.7V11l-6 4.6L6 11Z" />
    <path fill={ink.deepRed} d="M1 7.3V6a2.5 2.5 0 0 1 4-2l1 1v6Z" />
    <path fill={ink.yellow} d="M23 7.3V6a2.5 2.5 0 0 0-4-2l-1 1v6Z" />
  </g>,
  calendar: <g>
    <path fill={ink.white} d="M5 5h14v14H5Z" />
    <path fill={ink.blue} d="M2 18V4q0-2 2-2h14v4H6v12Z" />
    <path fill={ink.red} d="M18 2h2q2 0 2 2v2h-4Zm0 16h4l-4 4Z" />
    <path fill={ink.yellow} d="M18 6h4v12h-4Z" />
    <path fill={ink.green} d="M2 18h16v4H4q-2 0-2-2Z" />
    <path stroke={ink.deepBlue} strokeWidth="1.5" fill="none" d="M8 10c1-3 6 0 2 2 4 .8 0 5-2 2m5-4 2-1.3V16" />
  </g>,
  docs: <g>
    <path fill={ink.blue} d="M4 3q0-2 2-2h8l6 6v14q0 2-2 2H6q-2 0-2-2Z" />
    <path fill={ink.fold} d="M14 1v6h6Z" />
    <path stroke={ink.white} strokeWidth="1.5" d="M8 11h8m-8 3h8m-8 3h6" />
  </g>,
  drive: <g>
    <path fill={ink.green} d="M9 2h6L4 21l-3-5Z" />
    <path fill={ink.yellow} d="M9 2h6l8 14-3 5Z" />
    <path fill={ink.blue} d="M1 16h22l-3 5H4Z" />
    <path fill={ink.deepBlue} d="M1 16h6l-3 5Z" /><path fill={ink.red} d="M17 16h6l-3 5Z" />
  </g>,
  figma: <g>
    <path fill={ink.figma[0]} d="M12 1H8.3a3.7 3.7 0 0 0 0 7.4H12Z" />
    <path fill={ink.figma[1]} d="M12 1h3.7a3.7 3.7 0 0 1 0 7.4H12Z" />
    <path fill={ink.figma[2]} d="M12 8.3H8.3a3.7 3.7 0 0 0 0 7.4H12Z" />
    <circle fill={ink.figma[3]} cx="15.7" cy="12" r="3.7" />
    <path fill={ink.figma[4]} d="M12 15.6H8.3a3.7 3.7 0 1 0 3.7 3.7Z" />
  </g>,
  slack: <g>{ink.slack.map((fill, i) => <path key={fill} fill={fill} transform={`rotate(${90 * i} 12 12)`}
    d="M9 11H3.5a2.3 2.3 0 1 1 0-4.6H9a2.3 2.3 0 0 1 0 4.6m2.3-5.7H9A2.3 2.3 0 1 1 11.3 3Z" />)}</g>,
  canva: <g>
    <circle fill={ink.canva} cx="12" cy="12" r="11" />
    <path fill={ink.aqua} d="M1.6 15.6A11 11 0 0 1 22.4 8.4C13 5 10 19 1.6 15.6" />
    <path fill={ink.white} d="M16.6 13.5c-1.3 4.4-9.7 7.4-7.1-1.5 1.7-5.7 7.6-7.8 5.1-2.7-.8 1.8 2 1.5 2.5-1 .9-5.6-8.3-3.7-10.2 4.1-2.2 9.5 9.3 8.1 10.6 1.3Z" />
  </g>,
  atlassian: <g>
    <path fill={ink.sky} d="M6.7 10 1 21h10c0-4.7-1.4-8-4.3-11" />
    <path fill={ink.atlassian} d="M12 1.5c-3.6 5.9-2.8 11.2 2 19.5h9Z" />
  </g>,
  jira: <g>
    <path fill={ink.atlassian} d="M10 2h12v12h-2a4 4 0 0 1-4-4V8h-2a4 4 0 0 1-4-4Z" />
    <path fill={ink.sky} d="M6 7h11v11h-2q-4 0-4-4v-1h-1q-4 0-4-4Z" />
    <path fill={ink.atlassian} d="M2 12h10v10h-2q-4 0-4-4-4 0-4-4Z" />
  </g>,
  supabase: <g>
    <path fill={ink.pine} d="M11 10h10q1.7 0 .7 1.5L12.5 23q-1.2 1-1.2-1Z" />
    <path fill={ink.supabase} d="M13 14H3q-1.7 0-.7-1.5L11.5 1q1.2-1 1.2 1Z" />
  </g>,
  vercel: <path d="M12 2 23.5 22H.5Z" />,
  stripe: <path fill={ink.stripe} d="M18.5 2.8v5.3c-3.3-1.8-8.2-2.1-8.2-.1 0 2.6 9.1 1.4 9.1 8.2 0 6.5-7.4 8.2-14 5.2V16c3.9 2.3 8.4 2.5 8.4.5 0-2.7-9-1.5-9-8.2 0-6.1 6.9-8.1 13.7-5.5" />,
  cloudflare: <g>
    <path fill={ink.cloud} d="M.5 18a4 4 0 0 1 2.9-3.9A3 3 0 0 1 6 10a6 6 0 0 1 11.8.7l-1.1 3.6L9 15l7.2.7-.9 2.3Z" />
    <path fill={ink.sun} d="M17.9 14.3 19 11q4.6 1 4.5 7h-7l.8-2.4 4-.6Z" />
  </g>,
  sentry: <path stroke={ink.mono} strokeWidth="2.1" fill="none" strokeLinejoin="round" d="M5 21H3a1.6 1.6 0 0 1-1.3-2.4L4 15a9 9 0 0 1 4 6h4.5A13.5 13.5 0 0 0 6 11l2.2-3.7A18 18 0 0 1 17 21h4a1.6 1.6 0 0 0 1.3-2.4l-9-15.5a1.5 1.5 0 0 0-2.6 0l-1 1.7" />,
  neon: <path stroke={ink.neon} strokeWidth="3.6" fill="none" strokeLinejoin="round" d="M3 19V5q0-2 2-2h14q2 0 2 2v14q0 2-1.5.5L10 10v9q0 2-2 2H5q-2 0-2-2Z" />,
  context7: <path fill={ink.context7} d="M2 3h20v4L12 22H6L16 7H2Zm0 7h9l-3 4H2Z" />,
  deepwiki: <g fill={ink.wiki}>
    <path d="M1 4q6-1 10 2v15q-4-3-10-2Zm22 0q-6-1-10 2v15q4-3 10-2Z" />
    <path fill={ink.white} d="M18 6q.5 4 4 5-3.5 1-4 5-1-4-4-5 3-1 4-5" />
  </g>,
  microsoft: <g>{ink.microsoft.map((fill, i) => <rect key={fill} fill={fill} x={2 + i % 2 * 10.5} y={i < 2 ? 2 : 12.5} width="9.5" height="9.5" />)}</g>,
  dropbox: <path fill={ink.dropbox} d="M1 5.5 6.5 2 12 5.5 6.5 9Zm11 0L17.5 2 23 5.5 17.5 9ZM1 12.5 6.5 9l5.5 3.5L6.5 16Zm11 0L17.5 9l5.5 3.5-5.5 3.5ZM6.5 18 12 14.5l5.5 3.5-5.5 3.5Z" />,
  discord: <path fill={ink.discord} fillRule="evenodd" d="M5 5q2-1 4-1.5l.8 1.6q2.2-.4 4.4 0l.8-1.6Q17 4 19 5q4 6 4 12.5-2.6 2-6 3l-1.3-2q1.4-.5 2.5-1.4-6.2 2.5-12.4 0 1.1.9 2.5 1.4l-1.3 2q-3.4-1-6-3Q1 11 5 5m5 7.5a2 2.4 0 1 0-4 0 2 2.4 0 0 0 4 0m8 0a2 2.4 0 1 0-4 0 2 2.4 0 0 0 4 0" />,
  asana: <g fill={ink.asana}><circle cx="12" cy="6.5" r="4.6" /><circle cx="6" cy="17" r="4.6" /><circle cx="18" cy="17" r="4.6" /></g>,
} satisfies Record<string, ReactElement>

function brand({ transform, paths }: BrandMark): ReactElement {
  return <g {...(transform === undefined ? {} : { transform })}>{paths.map(([name, d]) =>
    <path key={d} fill={name === 'mono' ? ink.mono : `var(--mark-${name})`} d={d} />)}</g>
}
const brands = Object.fromEntries(Object.entries(brandMarks).map(([id, mark]) => [id, brand(mark)])) as Record<keyof typeof brandMarks, ReactElement>

const providers = new Map<string, ReactElement>(Object.entries({
  ...artwork, ...brands, openaidocs: brands.openai, awsknowledge: brands.aws, mondaycom: brands.monday,
  googlemail: artwork.gmail, googlecalendar: artwork.calendar, googledocs: artwork.docs,
  googledrive: artwork.drive, googleworkspace: artwork.google, microsoftlearn: artwork.microsoft,
  microsoft365: artwork.microsoft, atlassianrovo: artwork.atlassian, confluence: artwork.atlassian,
}))

function provider(key: string) {
  return providers.get(key.toLowerCase().replace(/[\s._-]/g, ''))
}

function monogram(name: string) {
  const letter = name.match(/[\p{L}\p{N}]/u)?.[0]?.toUpperCase() ?? '?'
  const color = ink.monogram[letter.charCodeAt(0) % ink.monogram.length]
  return <g>
    <circle fill={color} cx="12" cy="12" r="10.5" />
    <text fill={ink.white} x="12" y="17" textAnchor="middle" fontFamily="system-ui, sans-serif" fontSize="14" fontWeight="600">{letter}</text>
  </g>
}

const skill = <g fill={ink.skill}>
  <path d="M10 3C11 10 12 11 19 12 12 13 11 14 10 22 9 14 8 13 1 12 8 11 9 10 10 3" />
  <path d="M19 1q.5 4 4 4.5-3.5.5-4 4.5-.5-4-4-4.5Q18.5 5 19 1M19 16l3 3-3 3-3-3Z" opacity=".7" />
</g>
const plugin = <g fill={ink.plugin}>
  <path d="m12 1 10 5.5L12 12 2 6.5Z" opacity=".65" />
  <path d="M2 8.5 11 13.5V23L2 18Z" />
  <path d="M22 8.5 13 13.5V23L22 18Z" opacity=".82" />
</g>

export function PluginMark({ id, name, size = 28, kind = 'connector' }: {
  id: string; name: string; size?: number; kind?: 'connector' | 'skill' | 'plugin'
}): ReactElement {
  const mark = kind === 'skill' ? skill : kind === 'plugin' ? plugin
    : provider(id) ?? provider(name) ?? monogram(name.trim() || id)
  return <svg className="plugin-mark" aria-hidden="true" width={size} height={size} viewBox="0 0 24 24" fill={ink.mono}>{mark}</svg>
}
