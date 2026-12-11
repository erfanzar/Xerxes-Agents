// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { APPEARANCE_KEY, loadAppearance } from '../src/desktop/renderer/appearance.js'
import { chooseStyle } from '../src/desktop/renderer/appearanceSync.js'
import { applyBackdrop, contrast, parseHex } from '../src/desktop/renderer/backdrop.js'
import { PALETTES } from '../src/desktop/renderer/palettes.js'

const NEO = new URL('../src/desktop/renderer/neo.css', import.meta.url)

/** Top-level selectors of a stylesheet (comments stripped, @media bodies included). */
function selectorsOf(css: string): string[] {
  const clean = css.replace(/\/\*[\s\S]*?\*\//g, '')
  const out: string[] = []
  for (const match of clean.matchAll(/([^{}]+)\{/g)) {
    const head = match[1]!.trim()
    if (!head || head.startsWith('@') || /^(\d+%|from|to)(\s*,\s*(\d+%|from|to))*$/.test(head)) continue
    out.push(...head.split(/,(?![^()]*\))/).map(part => part.trim()).filter(Boolean))
  }
  return out
}

function block(css: string, selector: string): Record<string, string> {
  const start = css.indexOf(`${selector}{`)
  if (start < 0) throw new Error(`missing block ${selector}`)
  const body = css.slice(start + selector.length + 1, css.indexOf('}', start))
  const tokens: Record<string, string> = {}
  for (const declaration of body.replace(/\/\*[\s\S]*?\*\//g, '').split(';')) {
    const [name, ...value] = declaration.split(':')
    if (name?.trim().startsWith('--')) tokens[name.trim()] = value.join(':').trim()
  }
  return tokens
}

test('every Neo rule is scoped to data-style="neo", so Vibes is untouched', async () => {
  const css = await Bun.file(NEO).text()
  const selectors = selectorsOf(css)
  expect(selectors.length).toBeGreaterThan(40)
  for (const selector of selectors) {
    expect(selector).toStartWith(":root[data-style='neo']")
    expect(selector).toContain(':not(#neo)')
  }
  // Keyframes are global names; Neo's never replace a Classic one.
  for (const match of css.matchAll(/@keyframes\s+([\w-]+)/g)) expect(match[1]).toStartWith('neo-')
})

test('Neo in VS Code uses the desktop composer: an unframed toolbar and one shared side inset', async () => {
  const css = await Bun.file(NEO).text()
  const prefix = ":root[data-style='neo'][data-host='vscode']:not(#neo) .atelier.xv "
  const rule = (selector: string) => {
    const start = css.indexOf(`${prefix}${selector}{`)
    if (start < 0) throw new Error(`missing VS Code Neo rule for ${selector}`)
    return css.slice(start, css.indexOf('}', start))
  }
  expect(rule('.composer__toolbar')).toContain('border:0')
  expect(rule('.composer__toolbar')).toContain('background:transparent')
  expect(rule('.stream')).toContain('padding-left:20px')
  expect(rule('.composer-wrap')).toContain('20px')
  expect(css).toContain(".composer-task-summary__label{white-space:nowrap}")
})

test('"Show full goal" is a plain text link, never the browser\'s default grey button', async () => {
  const css = await Bun.file(new URL('../src/desktop/renderer/atelier.css', import.meta.url)).text()
  expect(css).toContain('.atelier .goal-expand{appearance:none;background:transparent;border:0;')
})

test('Neo loads last, in the app, the build and the layout preview', async () => {
  const [html, build, preview] = await Promise.all([
    Bun.file(new URL('../src/desktop/renderer/index.html', import.meta.url)).text(),
    Bun.file(new URL('../scripts/buildDesktop.ts', import.meta.url)).text(),
    Bun.file(new URL('../scripts/previewDesktop.ts', import.meta.url)).text(),
  ])
  const sheets = [...html.matchAll(/href="\.\/([\w.-]+\.css)"/g)].map(match => match[1])
  expect(sheets.at(-1)).toBe('neo.css')
  expect(build).toContain("'neo.css'")
  expect(preview).toContain("'neo.css'")
})

test('Neo text clears WCAG AA on every surface, in dark and light', async () => {
  const css = await Bun.file(NEO).text()
  for (const selector of [":root[data-style='neo']:not(#neo)", ":root[data-style='neo'][data-theme='light']:not(#neo)"]) {
    const tokens = block(css, selector)
    const rgb = (name: string) => {
      const value = parseHex(tokens[name]!)
      if (!value) throw new Error(`${selector} ${name} is not a solid hex: ${tokens[name]}`)
      return value
    }
    for (const surface of ['--x-screen', '--x-card', '--x-chrome', '--x-selected', '--x-popover']) {
      for (const text of ['--x-title', '--x-prose', '--x-secondary', '--x-meta', '--x-numeric', '--x-accent', '--x-done', '--x-failed', '--x-needs']) {
        const ratio = contrast(rgb(text), rgb(surface))
        if (ratio < 4.5) throw new Error(`${selector}: ${text} on ${surface} is ${ratio.toFixed(2)}:1`)
      }
    }
    expect(contrast(rgb('--x-on-accent'), rgb('--x-accent'))).toBeGreaterThanOrEqual(4.5)
  }
})

function fakeRoot() {
  const attributes = new Map<string, string>()
  const styles = new Map<string, string>()
  return {
    attributes, styles,
    getAttribute: (k: string) => attributes.get(k) ?? null,
    hasAttribute: (k: string) => attributes.has(k),
    setAttribute: (k: string, v: string) => { attributes.set(k, v) },
    removeAttribute: (k: string) => { attributes.delete(k) },
    style: { setProperty: (k: string, v: string) => { styles.set(k, v) }, removeProperty: (k: string) => { styles.delete(k) } },
  }
}

/** A minimal page: storage, window.matchMedia and a document the background layers can touch. */
function withPage<T>(run: (root: ReturnType<typeof fakeRoot>, store: Map<string, string>) => T): T {
  const store = new Map<string, string>()
  const root = fakeRoot()
  const saved = { localStorage: globalThis.localStorage, window: (globalThis as { window?: unknown }).window, document: (globalThis as { document?: unknown }).document, raf: globalThis.requestAnimationFrame, Image: (globalThis as { Image?: unknown }).Image }
globalThis.localStorage = { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => { store.set(k, v) }, removeItem: (k: string) => { store.delete(k) } } as unknown as Storage
  Object.assign(globalThis, {
    window: { matchMedia: () => ({ matches: false }) },
    document: { documentElement: root },
    requestAnimationFrame: () => 0,
    // Classic's image path measures the picture; nothing loads here.
    Image: class { onload: (() => void) | null = null; src = '' },
  })
  try { return run(root, store) } finally {
    globalThis.localStorage = saved.localStorage
    Object.assign(globalThis, { window: saved.window, document: saved.document, requestAnimationFrame: saved.raf, Image: saved.Image })
  }
}

/** Inline tokens that would show a picture, glass or blur. Neo must never paint any of them. */
const PICTURE_TOKENS = ['--x-backdrop-image', '--x-backdrop-gradient', '--x-backdrop-paint', '--glass-blur', '--x-chat-blur', '--x-chat-r', '--x-panel-r', '--glass-edge']

test('Neo and Vibes both show a chosen background, and None keeps their own solid surfaces', () => {
  withPage((root, store) => {
    const image = { kind: 'image', src: 'backgrounds/background-1.jpg', from: '#0b1f4d', to: '#3b1a5a', accent: '#ff8800', chat: 20, panels: 10, blur: 90 }
    store.set('xerxes.desktop.backdrop.v1', JSON.stringify(image))
    store.set(APPEARANCE_KEY, JSON.stringify({ theme: 'system', font: '13' }))
    const page = root as unknown as HTMLElement

    applyBackdrop(image as never, page, undefined)
    expect(root.attributes.get('data-backdrop')).toBe('image')

    chooseStyle('neo', page)
    expect(loadAppearance()).toEqual({ theme: 'system', font: '13', style: 'neo' })
    expect(root.attributes.get('data-style')).toBe('neo')
    // Neo shows the picture: the attribute every background rule keys off, and its layers.
    expect(root.attributes.get('data-backdrop')).toBe('image')
    expect(root.styles.get('--x-backdrop-image')).toContain('background-1.jpg')

    chooseStyle('vibes', page)
    expect(root.attributes.get('data-style')).toBe('vibes')
    expect(root.attributes.get('data-backdrop')).toBe('image')
    // Switching style never changes the stored background.
    expect(JSON.parse(store.get('xerxes.desktop.backdrop.v1')!)).toEqual(image)

    // None, the default, paints nothing: the style's own solid surfaces.
    applyBackdrop({ kind: 'none' }, page, undefined)
    expect(root.attributes.has('data-backdrop')).toBe(false)
    for (const name of PICTURE_TOKENS) expect(root.styles.has(name)).toBe(false)
  })
})

test('a colour theme applies in Neo, with or without a background', () => {
  withPage((root, store) => {
    const page = root as unknown as HTMLElement
    const catppuccin = PALETTES.find(p => p.name === 'catppuccin')!
    store.set('xerxes.desktop.palette.v1', 'catppuccin')
    root.setAttribute('data-style', 'neo')
    root.setAttribute('data-user-theme', 'dark')

    applyBackdrop({ kind: 'none' }, page, catppuccin)
    expect(root.attributes.get('data-palette')).toBe('catppuccin')
    expect(root.styles.get('--x-accent')).toBe('dark' in catppuccin ? catppuccin.dark.primary : '')

    applyBackdrop({ kind: 'gradient', from: '#0b1f4d', to: '#3b1a5a', angle: 135 }, page, catppuccin)
    expect(root.attributes.get('data-backdrop')).toBe('gradient')
    expect(root.styles.get('--x-accent')).toBe('dark' in catppuccin ? catppuccin.dark.primary : '')
  })
})

test('the stored theme applies by default, and an explicit no-palette keeps the built-in colours', () => {
  withPage(root => {
    const page = root as unknown as HTMLElement
    root.setAttribute('data-user-theme', 'dark')
    // Nothing stored: the default theme is the pure-black Xerxes palette.
    applyBackdrop({ kind: 'none' }, page)
    expect(root.attributes.get('data-palette')).toBe('xerxes')
    expect(root.styles.get('--x-screen')).toBe('#000000')
    // VS Code's follow-the-editor choice and Obsidian pass no palette on purpose:
    // that must not fall back to the stored default.
    applyBackdrop({ kind: 'none' }, page, undefined)
    expect(root.attributes.has('data-palette')).toBe(false)
    expect(root.styles.has('--x-screen')).toBe(false)
    expect(root.styles.has('--x-accent')).toBe(false)
  })
})

test('Neo still follows the Theme setting for light and dark', () => {
  withPage(root => {
    const page = root as unknown as HTMLElement
    root.setAttribute('data-style', 'neo')
    root.setAttribute('data-user-theme', 'light')
    applyBackdrop({ kind: 'none' }, page, undefined)
    expect(root.attributes.get('data-theme')).toBe('light')
    root.setAttribute('data-user-theme', 'dark')
    applyBackdrop({ kind: 'none' }, page, undefined)
    expect(root.attributes.get('data-theme')).toBe('dark')
  })
})

test('the Neo prompt bar keeps the shared layout: no card frame or fill around input and controls', async () => {
  const css = (await Bun.file(NEO).text()).replace(/\/\*[\s\S]*?\*\//g, '')
  // The old card drew one ::after frame over input + toolbar and filled the toolbar, which boxed
  // the controls inside the prompt once Neo moved onto the Vibes layout.
  expect(css).not.toContain('.composer-wrap:not(.agent-dock)::after')
  expect(css).not.toMatch(/\.composer-wrap:not\(\.agent-dock\)[^{]*\.composer__toolbar[^{]*\{[^}]*background/)
  expect(css).not.toContain('--neo-edge')
  // Neo keeps its prompt glyph.
  expect(css).toContain("content:'❯'")
})

test('a pasted image shares the user bubble right edge in Vibes and Neo', async () => {
  const css = await Bun.file(new URL('../src/desktop/renderer/vibes.css', import.meta.url)).text()
  const shared = ":root:is([data-style='vibes'],[data-style='neo']):not(#vibes) .atelier .msg-turn--user>.msg__images"
  // The link is capped at the thumbnail width; a percentage cap on the img alone let it grow to 600px.
  expect(css).toContain(`${shared} a{flex:0 1 auto;min-width:0;max-width:320px}`)
  expect(css).toContain(`${shared} img{max-width:100%;max-height:240px;margin-left:auto}`)
})
