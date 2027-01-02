// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'

import { describe, expect, it } from 'vitest'

const MOBILE = join(import.meta.dirname, '..')
const SOURCE = readFileSync(join(MOBILE, 'mobile.css'), 'utf8').replace(/\/\*[\s\S]*?\*\//g, '')
interface Rule { readonly selector: string; readonly body: string; readonly media: string | undefined }

function parseRules(text: string, media: string | undefined, into: Rule[] = []): Rule[] {
  for (let i = 0; i < text.length; ) {
    const open = text.indexOf('{', i); if (open < 0) break
    const prelude = text.slice(i, open).trim(); let depth = 1, end = open + 1
    while (end < text.length && depth > 0) { if (text[end] === '{') depth++; else if (text[end] === '}') depth--; end++ }
    const inner = text.slice(open + 1, end - 1)
    if (prelude.startsWith('@media')) parseRules(inner, prelude, into)
    else if (!prelude.startsWith('@')) into.push({ selector: prelude, body: inner, media })
    i = end
  }
  return into
}
const decls = (body: string) => {
  const out = new Map<string, string>()
  for (const part of body.split(';')) { const c = part.indexOf(':'); if (c >= 0) out.set(part.slice(0, c).trim(), part.slice(c + 1).trim()) }
  return out
}
const RULES = parseRules(SOURCE, undefined)
const darkRule = RULES.find(r => r.selector === ':root' && r.media === undefined && r.body.includes('--x-screen'))
const lightRule = RULES.find(r => r.selector === ':root' && r.media !== undefined && /prefers-color-scheme:\s*light/.test(r.media))
const DARK = decls(darkRule?.body ?? ''), LIGHT = decls(lightRule?.body ?? '')
const ERROR_RED = { dark: 'e08e8e', light: 'a33a3a' } as const, ERROR_TOKENS = new Set(['--x-danger', '--voice-danger'])
/** The only other hues: the main action of a screen, and added lines in a diff. */
const HUES: Readonly<Record<string, readonly string[]>> = { '--x-go': ['#346bf1', '#1b4ed8'], '--x-add': ['#6cb17b', '#3e8c50'] }
const rgb = (hex: string): [number, number, number] => {
  const d = hex.replace(/^#/, '').toLowerCase(), f = d.length <= 4 ? d.slice(0, 3).split('').map(c => c + c).join('') : d.slice(0, 6)
  return [0, 2, 4].map(i => Number.parseInt(f.slice(i, i + 2), 16)) as [number, number, number]
}
const lum = (hex: string) => {
  const [r, g, b] = rgb(hex).map(v => { const c = v / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4 }) as [number, number, number]
  return 0.2126 * r + 0.7152 * g + 0.0722 * b
}
const contrast = (a: string, b: string) => { const [hi, lo] = [lum(a), lum(b)].sort((x, y) => y - x) as [number, number]; return (hi + 0.05) / (lo + 0.05) }
const opaque = (scheme: Map<string, string>, token: string): string => {
  const v = scheme.get(token) ?? DARK.get(token); expect(v, `${token} is defined`).toBeDefined(); expect(v, `${token} is an opaque hex colour`).toMatch(/^#[0-9a-f]{6}$/i); return v!
}
const REQUIRED_TOKENS = ['--x-backdrop', '--x-screen', '--x-card', '--x-chip', '--x-selected', '--x-sunken', '--x-hairline', '--x-input', '--x-title', '--x-prose', '--x-secondary', '--x-meta', '--x-faint', '--x-accent', '--x-on-accent', '--x-needs', '--x-needs-text', '--x-done', '--x-activity', '--x-danger', '--x-on-danger', '--x-focus', '--x-ring', '--sh-xs', '--sh-sm', '--sh-lg']
const TEXT_TOKENS = ['--x-title', '--x-prose', '--x-secondary', '--x-meta', '--x-needs-text', '--x-danger']
const SURFACE_TOKENS = ['--x-backdrop', '--x-screen', '--x-card', '--x-chip', '--x-selected']
const ruleDecls = (sel: string) => decls(RULES.find(r => r.selector === sel)?.body ?? '')

describe('Shading monochrome theme tokens', () => {
  it('defines every token for dark (the default) and light', () => {
    expect(darkRule, 'a :root token block').toBeDefined(); expect(lightRule, 'a prefers-color-scheme: light :root block').toBeDefined()
    for (const t of REQUIRED_TOKENS) { expect(DARK.has(t), `dark ${t}`).toBe(true); expect(LIGHT.has(t), `light ${t}`).toBe(true) }
    expect([DARK.get('color-scheme'), LIGHT.get('color-scheme')]).toEqual(['dark', 'light'])
  })
  it('uses only neutral greys, except the documented error red, main action and added lines', () => {
    const offenders: string[] = []
    for (const rule of RULES) for (const [prop, val] of decls(rule.body)) for (const m of val.matchAll(/#([0-9a-f]{3,8})\b/gi)) {
      const [r, g, b] = rgb(m[1]!); if (Math.max(r, g, b) - Math.min(r, g, b) <= 3) continue
      if (ERROR_TOKENS.has(prop) && (Object.values(ERROR_RED) as string[]).includes(m[1]!.toLowerCase().slice(0, 6))) continue
      if (rule.selector === ':root' && HUES[prop]?.includes(val)) continue
      offenders.push(`${rule.selector} { ${prop}: ${val} }`)
    }
    expect(offenders).toEqual([]); expect([DARK.get('--x-danger'), LIGHT.get('--x-danger')]).toEqual([`#${ERROR_RED.dark}`, `#${ERROR_RED.light}`])
  })
  it('keeps the error red low in saturation', () => {
    for (const hex of Object.values(ERROR_RED)) {
      const [r, g, b] = rgb(hex).map(c => c / 255) as [number, number, number], max = Math.max(r, g, b), min = Math.min(r, g, b)
      expect((max - min) / (1 - Math.abs(max + min - 1)), hex).toBeLessThanOrEqual(0.6)
    }
  })
  it('never introduces hue through colour functions or named colours', () => {
    expect(SOURCE).not.toMatch(/\b(?:rgba?|hsla?|hwb|lab|lch|oklab|oklch)\(/i)
    for (const rule of RULES) for (const [prop, val] of decls(rule.body)) expect(val, `${rule.selector} ${prop}`).not.toMatch(/\b(?:red|green|blue|yellow|orange|purple|violet|pink|cyan|magenta|teal|navy|gold)\b/i)
  })
  for (const [name, scheme] of [['dark', DARK], ['light', LIGHT]] as const) {
    it(`gives every ${name} text token at least 4.5:1 on the screen, card, chip and selected surfaces`, () => {
      for (const text of TEXT_TOKENS) for (const surface of SURFACE_TOKENS) expect(contrast(opaque(scheme, text), opaque(scheme, surface)), `${name} ${text} on ${surface}`).toBeGreaterThanOrEqual(4.5)
    })
    it(`keeps ${name} filled controls legible`, () => {
      expect(contrast(opaque(scheme, '--x-on-accent'), opaque(scheme, '--x-accent'))).toBeGreaterThanOrEqual(4.5)
      expect(contrast(opaque(scheme, '--x-on-danger'), opaque(scheme, '--x-danger'))).toBeGreaterThanOrEqual(4.5)
      expect(contrast(opaque(scheme, '--x-on-go'), opaque(scheme, '--x-go'))).toBeGreaterThanOrEqual(4.5)
    })
  }
})

describe('Shading iOS correctness', () => {
  it('sizes the app with dynamic viewport units, never 100vh', () => {
    expect(SOURCE).not.toMatch(/(?<![\w-])\d+(?:\.\d+)?vh\b/); expect(ruleDecls('.app').get('min-height')).toBe('100dvh')
  })
  it('keeps every input, select and textarea at 16px or more so iOS does not zoom on focus', () => {
    const sized = RULES.filter(r => /\b(?:input|textarea|select)\b/.test(r.selector)).flatMap(r => {
      const found: { selector: string; px: number }[] = []
      for (const [p, v] of decls(r.body)) {
        if (p === 'font-size') found.push({ selector: r.selector, px: Number.parseFloat(v) })
        if (p === 'font') { const m = /(\d+(?:\.\d+)?)px/.exec(v); if (m) found.push({ selector: r.selector, px: Number.parseFloat(m[1]!) }) }
      }
      return found
    })
    expect(sized.some(e => /\binput\b/.test(e.selector))).toBe(true); expect(sized.some(e => /\btextarea\b/.test(e.selector))).toBe(true)
    for (const e of sized) expect(e.px, e.selector).toBeGreaterThanOrEqual(16)
  })
  it('pads the header, tab bar and sheets with the safe-area insets', () => {
    expect(ruleDecls('.app').get('--bar-safe')).toBe('var(--safe-top)')
    for (const sel of ['.page-head', '.bar']) expect(RULES.some(r => r.selector === sel && r.media === undefined && r.body.includes('padding: var(--bar-safe)')), sel).toBe(true)
    for (const sel of ['.banner', '.tabs', '.sheet', '.voice-screen']) expect(RULES.find(r => r.selector === sel && r.media === undefined)?.body ?? '', sel).toMatch(/--safe-(?:top|bottom)|env\(safe-area-inset/)
    expect(DARK.get('--safe-top')).toContain('env(safe-area-inset-top'); expect(DARK.get('--safe-bottom')).toContain('env(safe-area-inset-bottom')
  })
  it('lifts a sheet opened from a header above the bottom dock, so its buttons can be tapped', () => {
    const z = (sel: string): number => Number(ruleDecls(sel).get('z-index'))
    expect(z('.page-head:has(.sheet-layer), .bar:has(.sheet-layer)')).toBeGreaterThan(z('.app-sidebar'))
  })
  it('turns off the tap flash and text inflation, and stops scroll chaining in sheets', () => {
    const html = ruleDecls('html'), sheet = ruleDecls('.sheet')
    expect([html.get('-webkit-tap-highlight-color'), html.get('-webkit-text-size-adjust'), html.get('overscroll-behavior')]).toEqual(['transparent', '100%', 'none'])
    expect([sheet.get('overflow-y'), sheet.get('overscroll-behavior'), ruleDecls('.composer').get('position')]).toEqual(['auto', 'contain', 'sticky'])
  })
  it('uses the system UI stack for text and a monospace stack for code', () => {
    expect(DARK.get('--sans')).toBe("-apple-system, BlinkMacSystemFont, 'SF Pro Text', Inter, system-ui, sans-serif")
    expect(DARK.get('--mono')).toBe("ui-monospace, 'SF Mono', Menlo, monospace")
  })
  it('pulses the 2x2 status dot lights in sequence instead of rotating the grid', () => {
    expect(ruleDecls('.xerxes-dot-grid.xerxes-mark-spin').get('animation')).toBe('none')
    expect(ruleDecls('.xerxes-dot-grid.xerxes-mark-spin > .xerxes-dot-grid__dot').get('animation')).toContain('xerxes-dot-pulse')
  })
})

describe('Shading class coverage', () => {
  const UNSTYLED = new Set(['talk', 'block-md'])
  const DYNAMIC = ['banner-busy', 'banner-problem', 'card-attention', 'toast', 'question-title', 'is-on', 'is-off', 'is-bad', 'is-error', 'is-active', 'is-recording', 'is-muted', 'is-done', 'chip-bad', 'chip-anomaly', 'sheet-tall', 'sheet-fullscreen', 'tool-working', 'tool-error', 'md-box', 'md-code', 'md-table']
  const sources = (dir: string): string[] => readdirSync(dir, { withFileTypes: true }).flatMap(e => {
    const p = join(dir, e.name); if (e.isDirectory()) return e.name === '__tests__' ? [] : sources(p); return e.name.endsWith('.tsx') ? [readFileSync(p, 'utf8')] : []
  })
  it('styles every class name the components use', () => {
    const used = new Set(DYNAMIC)
    for (const t of sources(MOBILE)) for (const m of t.matchAll(/className="([^"]+)"/g)) for (const n of m[1]!.split(/\s+/)) if (n) used.add(n)
    expect([...used].filter(n => !UNSTYLED.has(n) && !new RegExp(`\\.${n}(?![\\w-])`).test(SOURCE))).toEqual([])
  })
})
