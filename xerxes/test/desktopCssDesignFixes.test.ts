// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

import { DEFAULT_FONT_SIZE } from '../src/desktop/renderer/appearance.js'
import { PALETTES } from '../src/desktop/renderer/palettes.js'

const rendererDir = join(import.meta.dir, '../src/desktop/renderer')
const readCss = (name: string): string => readFileSync(join(rendererDir, name), 'utf8')

const appCss = readCss('app.css')
const atelierCss = readCss('atelier.css')
const layoutCss = readCss('layout.css')
const vibesCss = readCss('vibes.css')
const neoCss = readCss('neo.css')

function relativeLuminance(hex: string): number {
  const clean = hex.replace('#', '')
  const r = Number.parseInt(clean.slice(0, 2), 16) / 255
  const g = Number.parseInt(clean.slice(2, 4), 16) / 255
  const b = Number.parseInt(clean.slice(4, 6), 16) / 255
  const toLinear = (c: number) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4)
  return 0.2126 * toLinear(r) + 0.7152 * toLinear(g) + 0.0722 * toLinear(b)
}

function contrastRatio(fgHex: string, bgHex: string): number {
  const l1 = relativeLuminance(fgHex)
  const l2 = relativeLuminance(bgHex)
  const lighter = Math.max(l1, l2)
  const darker = Math.min(l1, l2)
  return (lighter + 0.05) / (darker + 0.05)
}

function parseBlockTokens(css: string, header: string): Record<string, string> {
  const start = css.indexOf(header)
  expect(start).toBeGreaterThan(-1)
  const open = css.indexOf('{', start)
  const close = css.indexOf('}', open)
  const body = css.slice(open + 1, close)
  const tokens: Record<string, string> = {}
  for (const m of body.matchAll(/(--[a-z0-9-]+)\s*:\s*([^;]+);?/gi)) {
    tokens[m[1]!] = m[2]!.trim()
  }
  return tokens
}

describe('Desktop CSS & design system fixes', () => {
  test('macOS traffic-light clearance works in focus mode and scales with --ui-zoom', () => {
    // Stray space between .atelier and .atelier--focus is fixed and uses zoom-aware 84px clearance.
    expect(vibesCss).toContain(
      ".atelier.atelier--focus:not(.app--no-traffic-lights) .chat__head.t3-topbar{padding-left:calc(84px / var(--ui-zoom, 1))}",
    )
    expect(vibesCss).not.toContain('.atelier .atelier--focus')
    // Sidebar header uses zoom-aware 84px clearance instead of hardcoded 74px.
    expect(vibesCss).toContain('.atelier .t3-side__head{')
    expect(vibesCss).toContain('padding:0 10px 0 calc(84px / var(--ui-zoom, 1))')
    expect(vibesCss).not.toContain('padding:0 10px 0 74px')
  })

  test('Vibes & Neo pane backgrounds yield to [data-backdrop] and inset corner notches are neutralized', () => {
    for (const selector of [
      ":root[data-style='vibes']:not([data-backdrop]):not([data-host='vscode']):not(#vibes) body{background:var(--x-backdrop)}",
      ":root:is([data-style='vibes'],[data-style='neo']):not([data-backdrop]):not([data-host='vscode']):not(#vibes) .atelier :is(.side,.top){background:var(--x-chrome)}",
      ":root:is([data-style='vibes'],[data-style='neo']):not([data-backdrop]):not([data-host='vscode']):not(#vibes) .atelier :is(.app__body,.chat){background:var(--x-screen)}",
      ":root:is([data-style='vibes'],[data-style='neo']):not([data-backdrop]):not([data-host='vscode']):not(#vibes) .atelier .chat__head.t3-topbar{background:var(--x-screen)}",
      ":root:is([data-style='vibes'],[data-style='neo']):not([data-backdrop]):not([data-host='vscode']):not(#vibes) .atelier .desktop-rail{background:var(--x-screen)}",
      ":root:is([data-style='vibes'],[data-style='neo']):not([data-backdrop]):not([data-host='vscode']):not(#vibes) .atelier .app__body>.desktop-rail:not(.t3-surface-launcher)>header{background:var(--x-screen)}",
      ":root:is([data-style='vibes'],[data-style='neo']):not([data-backdrop]):not([data-host='vscode']):not(#vibes) .atelier :is(.scm__side,.scm__diff,.file-browser,.file-browser__preview,.term){background:var(--x-screen)}",
    ]) {
      expect(vibesCss).toContain(selector)
    }

    for (const selector of [
      ":root[data-style='neo']:not([data-backdrop]):not([data-host='vscode']):not(#neo) .atelier .side{background:var(--x-chrome)}",
      ":root[data-style='neo']:not([data-backdrop]):not([data-host='vscode']):not(#neo) .atelier .top{background:var(--x-chrome)}",
      ":root[data-style='neo']:not([data-backdrop]):not([data-host='vscode']):not(#neo) .atelier .app__body,",
      ":root[data-style='neo']:not([data-backdrop]):not([data-host='vscode']):not(#neo) .atelier .chat{background:var(--x-screen)}",
      ":root[data-style='neo']:not([data-backdrop]):not([data-host='vscode']):not(#neo) .atelier .desktop-rail{background:var(--x-chrome)}",
    ]) {
      expect(neoCss).toContain(selector)
    }

    // Retired 12px corner-notch ::after renders nothing while preserving contract hook.
    expect(atelierCss).toContain(
      ":root[data-backdrop='transparent'][data-layout='claude'] .atelier .desktop-rail::after{content:none;border:solid var(--x-screen);border-width:0}",
    )
    expect(atelierCss).not.toContain('border-width:0 12px 12px 12px')
    // Backdrop diff pre yields cleanly.
    expect(vibesCss).toContain(
      ":root:is([data-style='vibes'],[data-style='neo'])[data-backdrop]:not(#vibes) .atelier .scm__diff>pre.change-review__source{--diff-bg:transparent;background:transparent}",
    )
  })

  test('checked .vq__radio works in both Vibes & Neo and uses var(--x-on-accent) for contrast', () => {
    expect(vibesCss).toContain(
      ":root:is([data-style='vibes'],[data-style='neo']):not(#vibes) .atelier :is(.vq__opt,.vq__other-toggle)[aria-checked='true']>.vq__radio{border:0;background:radial-gradient(circle,var(--x-on-accent) 0 3.5px,var(--x-accent) 4px)}",
    )
    expect(vibesCss).not.toContain('radial-gradient(circle,#ffffff')
    expect(neoCss).toContain(
      ":root[data-style='neo']:not(#neo) .atelier :is(.vq__opt,.vq__other-toggle)[aria-checked='true']>.vq__radio{border:0;background:var(--x-on-accent);box-shadow:inset 0 0 0 4px var(--x-accent)}",
    )
  })

  test('VS Code cascade protection gates desktop surfaces, composer card, and modal sizing', () => {
    expect(vibesCss).toContain(":root[data-style='vibes']:not([data-host='vscode']):not(#vibes){")
    expect(vibesCss).toContain(":root[data-style='vibes'][data-theme='light']:not([data-host='vscode']):not(#vibes){")
    expect(vibesCss).toContain(
      ":root[data-style='vibes']:not([data-host='vscode']):not(#vibes) .atelier .composer-wrap:not(.agent-dock) .composer__input{",
    )
    expect(vibesCss).toContain(
      ":root:is([data-style='vibes'],[data-style='neo']):not([data-host='vscode']):not(#vibes) .atelier .backdrop>.modal:has(>.modal__side){",
    )
    expect(layoutCss).toContain(":root:not([data-host='vscode']):not(#layout){--x-popover:var(--x-dialog)}")
    expect(layoutCss).toContain(
      ":root:not([data-host='vscode']):not(#layout) .atelier .composer-wrap{display:grid;grid-template-columns:minmax(0,1fr) auto;",
    )
    expect(layoutCss).toContain(
      ":root:not([data-host='vscode']):not(#layout) .atelier .modal:has(>.modal__side){width:min(980px,calc(100vw - 48px));",
    )
  })

  test('right-rail tabs expand labels for active/item/wide/compact tabs and place close inline', () => {
    expect(vibesCss).toContain(
      ".desktop-rail:is([data-fit='wide'],[data-fit='compact'])>header .desktop-rail__tab>button.desktop-rail__tabmain>span,",
    )
    expect(vibesCss).toContain(
      ".desktop-rail>header .desktop-rail__tab:is([data-selected],[data-item-tab],[data-has-label])>button.desktop-rail__tabmain>span{position:static;width:auto;height:auto;max-width:140px;",
    )
    expect(vibesCss).toContain(
      '.desktop-rail__tab>button.desktop-rail__tabclose{position:static;display:inline-grid;',
    )
    expect(vibesCss).not.toContain('top:-4px;right:-4px')
  })

  test('SwarmBoard & SideQuestion stay pinned flex at all viewport sizes without media gate', () => {
    expect(atelierCss).not.toContain('@media (min-width:960px) and (min-height:640px)')
    expect(atelierCss).not.toContain('@media(min-width:960px) and (min-height:640px)')
    expect(atelierCss).toContain('.atelier .desktop-rail>.studio-sheet-content:has(>.swarm-board),')
    expect(atelierCss).toContain(
      '.atelier .desktop-rail>.studio-sheet-content:has(>.side-question){display:flex;flex-direction:column;overflow:hidden}',
    )
  })

  test('two-column Settings modal sizing is scoped to .modal:has(>.modal__side) so single-column dialogs stay compact', () => {
    expect(vibesCss).not.toContain(':not(.modal--single)')
    expect(layoutCss).not.toContain(':not(.modal--single)')
    expect(vibesCss).toContain('.atelier .backdrop>.modal:has(>.modal__side){width:min(1022px,')
    expect(vibesCss).toContain(
      '.atelier .backdrop>.modal:not(:has(>.modal__side)){width:min(580px,calc(100vw - 48px));height:auto;max-height:calc(100dvh - 64px);',
    )
    expect(layoutCss).toContain(
      '.atelier .modal:not(:has(>.modal__side)){width:min(580px,calc(100vw - 48px));height:auto;max-height:calc(100dvh - 64px);',
    )
  })

  test('alien Material-3 Google Gemini ws-gemini overrides are completely removed from atelier.css', () => {
    for (const forbidden of ['--g-bg', '--g-primary', '#131314', '#a8c7fa', '#ws-gemini', '.ws-gemini']) {
      expect(atelierCss).not.toContain(forbidden)
    }
    expect(atelierCss).toContain('.workspace-sheet.studio-sheet{')
    expect(atelierCss).toContain('.workspace-panel .ws-card{')
  })

  test('dead animations, specificity, launcher header, flush rails, orb jump, SCM compact & perf regressions are fixed', () => {
    // 1. studio-spin replaces dead `animation: spin`.
    expect(atelierCss).toContain('.swarm-ov-spin>svg{animation:studio-spin 1.1s linear infinite}')
    expect(atelierCss).not.toMatch(/animation:\s*spin\b/)

    // 2. .artdoc* double-ID specificity in vibes.css & Neo square corners double-ID override.
    expect(vibesCss).toContain(":not(#vibes):not(#artdoc-vibes) .atelier .rsec--detail .artdoc__title{")
    expect(neoCss).toContain(":root[data-style='neo']:not(#neo):not(#neo-corners) .atelier :is(")

    // 3. .t3-surface-launcher excluded from 52px bordered rail header.
    expect(vibesCss).toContain('.app__body>.desktop-rail:not(.t3-surface-launcher)>header{')

    // 4. No rounded 10px corner wedges on .file-browser__document in flush Vibes/Neo rails.
    expect(atelierCss).toContain(
      ":root[data-layout='claude']:not([data-style='vibes']):not([data-style='neo']) .atelier .file-browser__document{border-radius:var(--r-md);overflow:hidden}",
    )
    expect(vibesCss).toContain('.desktop-rail :is(.file-browser__document,.file-preview){border-radius:0}')

    // 5. .railstatus__orb hidden consistently across all tones (no horizontal layout jump).
    expect(layoutCss).toContain(
      ':root:not(#layout):not(#tool-ux) .atelier .railstatus .railstatus__orb,:root:not(#layout):not(#tool-ux) .atelier .railstatus[data-tone=\'working\'] .railstatus__orb{display:none}',
    )

    // 6. Bound the file column and switch to a single pane inside a narrow rail.
    expect(layoutCss).toContain('grid-template-columns:var(--scm-list-width) 1px minmax(0,1fr)')
    expect(layoutCss).toContain('@container scm-layout (max-width:640px){')
    expect(layoutCss).toContain('.scm.scm--reading>.panel-divider,')
    expect(layoutCss).toContain('.scm.scm--reading>.scm__side{display:none}')
    expect(layoutCss).toContain('.scm__commit textarea{min-height:56px;height:auto;')
    expect(layoutCss).toContain('[data-wrap=true] .diff-code{white-space:pre-wrap;overflow-wrap:anywhere}')

    // 7. Zero live backdrop-filter on opaque composer & ThreadDetailsCard, and zero feTurbulence grain.
    expect(vibesCss).not.toContain('--t3-grain')
    expect(vibesCss).not.toContain('feTurbulence')
    for (const m of vibesCss.matchAll(/\.t3-details-card\{([^}]*)\}/g)) {
      expect(m[1]).not.toContain('backdrop-filter')
    }
    const composerBgRule = vibesCss.match(
      /:root\[data-style='vibes'\]:not\(\[data-host='vscode'\]\):not\(#vibes\) \.atelier \.composer-wrap:not\(\.agent-dock\) :is\(\.composer__images,\.composer__input,\.composer__toolbar\)\{([^}]*)\}/,
    )?.[1]
    expect(composerBgRule).toBeDefined()
    expect(composerBgRule).not.toContain('backdrop-filter')
  })

  test('z-index scale keeps Settings modal above findbar & decision-dock and separates toasts', () => {
    const zVal = (name: string): number => {
      const m = appCss.match(new RegExp(`${name}:\\s*(\\d+)`))
      expect(m).not.toBeNull()
      return Number(m![1])
    }
    expect(zVal('--z-dialog')).toBeGreaterThan(zVal('--z-picker'))
    expect(zVal('--z-picker')).toBeGreaterThan(zVal('--z-menu'))
    expect(zVal('--z-menu')).toBeGreaterThan(zVal('--z-modal'))
    expect(zVal('--z-modal')).toBeGreaterThan(zVal('--z-find'))
    expect(zVal('--z-find')).toBeGreaterThan(zVal('--z-dock'))
    expect(zVal('--z-dock')).toBeGreaterThan(zVal('--z-scrim'))
    expect(zVal('--z-scrim')).toBeGreaterThan(zVal('--z-sheet'))
    expect(zVal('--z-sheet')).toBeGreaterThan(zVal('--z-toast'))

    // .artifact-toast sits top-right (separate from bottom-right .notice-stack & composer).
    expect(layoutCss).toContain('.artifact-toast{position:fixed;top:60px;right:20px;bottom:auto;z-index:var(--z-toast,90);')
    expect(atelierCss).toContain('.atelier .notice-stack{position:fixed;z-index:var(--z-toast,90);right:16px;bottom:16px;')
  })

  test('palettes.ts and vibes.css tokens meet WCAG AA (>= 4.5:1) contrast and surface separation', () => {
    for (const p of PALETTES) {
      const variants = 'only' in p ? ([['only', p.only]] as const) : ([['light', p.light], ['dark', p.dark]] as const)
      for (const [mode, s] of variants) {
        expect(contrastRatio(s.foreground, s.background), `${p.name}.${mode} fg/bg`).toBeGreaterThanOrEqual(4.5)
        expect(contrastRatio(s.foreground, s.card), `${p.name}.${mode} fg/card`).toBeGreaterThanOrEqual(4.5)
        expect(contrastRatio(s.mutedForeground, s.background), `${p.name}.${mode} muted/bg`).toBeGreaterThanOrEqual(4.5)
        expect(contrastRatio(s.mutedForeground, s.card), `${p.name}.${mode} muted/card`).toBeGreaterThanOrEqual(4.5)
      }
    }

    const everforest = PALETTES.find((p) => p.name === 'everforest')!
    expect('light' in everforest && 'dark' in everforest).toBe(true)
    if ('light' in everforest) {
      expect(everforest.light.border).not.toBe(everforest.light.background)
      expect(everforest.light.card).not.toBe(everforest.light.background)
      expect(everforest.dark.border).not.toBe(everforest.dark.background)
      expect(everforest.dark.card).not.toBe(everforest.dark.background)
    }

    const catppuccin = PALETTES.find((p) => p.name === 'catppuccin')!
    expect('light' in catppuccin && 'dark' in catppuccin).toBe(true)
    if ('light' in catppuccin) {
      expect(catppuccin.light.mutedForeground).not.toBe(catppuccin.light.foreground)
      expect(catppuccin.dark.mutedForeground).not.toBe(catppuccin.dark.foreground)
    }

    const solarized = PALETTES.find((p) => p.name === 'solarized')!
    expect('dark' in solarized).toBe(true)
    if ('dark' in solarized) {
      expect(solarized.dark.card).not.toBe(solarized.dark.background)
    }

    const vibesDark = parseBlockTokens(vibesCss, ":root[data-style='vibes']:not([data-host='vscode']):not(#vibes)")
    for (const bg of [vibesDark['--x-screen']!, vibesDark['--x-card']!, vibesDark['--x-selected']!, vibesDark['--x-user-bubble']!]) {
      expect(contrastRatio(vibesDark['--x-meta']!, bg)).toBeGreaterThanOrEqual(4.5)
      expect(contrastRatio(vibesDark['--x-caption']!, bg)).toBeGreaterThanOrEqual(4.5)
      expect(contrastRatio(vibesDark['--x-numeric']!, bg)).toBeGreaterThanOrEqual(4.5)
      expect(contrastRatio(vibesDark['--x-secondary']!, bg)).toBeGreaterThanOrEqual(4.5)
    }

    const vibesLight = parseBlockTokens(
      vibesCss,
      ":root[data-style='vibes'][data-theme='light']:not([data-host='vscode']):not(#vibes)",
    )
    expect(contrastRatio(vibesLight['--x-meta']!, vibesLight['--x-screen']!)).toBeGreaterThanOrEqual(4.5)
    expect(contrastRatio(vibesLight['--x-meta']!, vibesLight['--x-chip']!)).toBeGreaterThanOrEqual(4.5)
    expect(contrastRatio(vibesLight['--x-needs']!, vibesLight['--x-needs-bg']!)).toBeGreaterThanOrEqual(4.5)
  })

  test('data-font (--ui-small / --ui-font / --ui-large) scaling and peer CSS hooks are wired', () => {
    expect(vibesCss).toContain('.t3-thread__title{font:400 var(--ui-large)/1.3 var(--sans)')
    expect(vibesCss).toContain('.t3-breadcrumb__project{')
    expect(vibesCss).toContain('font:400 var(--ui-large)/1 var(--sans)')
    expect(vibesCss).toContain('.menu .menu__item{min-height:30px;padding:0 10px;font:400 var(--ui-large)/1.2 var(--sans)}')
    expect(layoutCss).toContain('.modal__main :is(.modal__title,.hubphone>h3){font:600 calc(var(--ui-large) + 2px)/1.3 var(--sans)')

    // Peer contracts (#23, #24, #29)
    expect(appCss).toContain('.md ol { margin: 0 0 6px; padding-left: 22px; list-style: decimal; }')
    expect(appCss).toContain('.md ol > li::before { content: none; }')
    expect(atelierCss).toContain('.picker-layer>:is(.t3-scope-pop,.t3-add-pop,.t3-snooze-menu){pointer-events:auto;z-index:1}')
    expect(atelierCss).toContain('.atelier .learned-group__confirm{')
    expect(atelierCss).toContain('.atelier .learning-outcome{')
    expect(vibesCss).toContain('.t3-mpop__row.is-focused{background:var(--mac-control);color:var(--x-title)}')
    expect(vibesCss).toContain('.t3-breadcrumb__actions{width:24px;height:24px;min-width:24px}')
    expect(vibesCss).toContain('.vq__other-toggle{')
  })

  test('sidebar hides permanent scrollbar track while preserving the 4-dot resize grip', () => {
    expect(vibesCss).toContain('.t3-side__list{display:flex;flex-direction:column;gap:8px;padding:4px 8px 6px;min-height:0;flex:1 1 auto;overflow-y:auto;scrollbar-width:none}')
    expect(vibesCss).toContain('.t3-side__list::-webkit-scrollbar{display:none}')
    expect(vibesCss).toContain('repeating-linear-gradient(to bottom,var(--x-meta) 0 2px,transparent 2px 5px)')
    expect(vibesCss).toContain(':is(.stream,.modal__side,.desktop-rail .studio-sheet-content)::-webkit-scrollbar-thumb{background-color:transparent}')
  })

  test('the working composer keeps a neutral highlight even when the palette has tinted titles', () => {
    expect(vibesCss).toContain('.composer-wrap:not(.agent-dock):has(>.composer-status)::after{opacity:1;background:var(--x-aurora) 0 0 / 200% 100%')
    const cycle = /--x-aurora:repeating-linear-gradient\(90deg,([^;]+) 50%\);/.exec(vibesCss)?.[1]
    const stops = cycle?.split(',').map(stop => stop.trim()) ?? []
    expect(stops.length).toBeGreaterThan(2)
    expect(stops[0]).toBe(stops.at(-1))
    for (const palette of PALETTES) {
      const variants = 'only' in palette ? [palette.only] : [palette.light, palette.dark]
      for (const { foreground } of variants) {
        const opacities = stops.map(stop => {
          const color = Bun.color(stop.replace('var(--x-title)', foreground), '{rgba}')
          if (!color) throw new Error(`Invalid composer gradient stop in ${palette.name}: ${stop}`)
          expect(color.r, palette.name).toBe(color.g)
          expect(color.g, palette.name).toBe(color.b)
          return color.a
        })
        expect(new Set(opacities).size).toBeGreaterThan(1)
      }
    }
  })

  test('desktop typography, palette-owned links, flat inline surfaces, and direct workspace headers stay enforced', () => {
    // Default chrome starts at 13px (M) with at most 2 font families (no 3rd Didot serif).
    expect(Number(DEFAULT_FONT_SIZE)).toBeGreaterThanOrEqual(13)
    // Four whole-pixel roles: meta 12, interface 13, emphasis 14, conversation prose 15.
    expect(appCss).toContain(':root{--ui-font:13px;--ui-small:12px;--ui-large:14px;--ui-prose:15px}')
    // The motion layer: spring easings exist, entrances run once on mount, and every
    // looping animation is paused while the window is hidden, unfocused or occluded.
    expect(vibesCss).toContain('--m-soft:linear(')
    expect(vibesCss).toContain('@starting-style{opacity:0;translate:0 12px}')
    expect(vibesCss).toContain(":root:is([data-perf-paused='true'],[data-window-unfocused],[data-occluded]):not(#vibes):not(#motion) .atelier :is(.composer-wrap,.vq__ring,.sess__dot)::after")
    for (const loop of ['x-aurora', 'x-ping', 'x-stop-ring', 'x-shine']) {
      expect(vibesCss).toContain(`@keyframes ${loop}`)
    }
    expect(vibesCss).not.toMatch(/transition:\s*all\b/)
    // No half-pixel steps between the roles: they read as noise, not hierarchy.
    for (const sheet of [appCss, readCss('layout.css'), readCss('vibes.css'), readCss('atelier.css'), readCss('neo.css')]) {
      expect(sheet).not.toMatch(/calc\(var\(--ui-(?:small|font|large)\) [+-] \d*\.5px\)/)
    }
    expect(atelierCss).not.toContain('Didot')

    // Zero marketing hero banner on Specialists and zero decorative eyebrow kickers.
    expect(atelierCss).not.toContain('.agents-hero__eyebrow')
    expect(atelierCss).toContain('.workspace-heading{')
    expect(vibesCss).not.toContain('.t3-file-badge--')

    // Markdown links inherit active palette tokens rather than hardcoded cobalt hexes.
    expect(vibesCss).toContain(".atelier .md :is(a,a.md__link){color:var(--x-accent-text,var(--x-accent));")
    expect(vibesCss).not.toContain('.atelier .md :is(a,a.md__link){color:#60a5fa')

    // Resting page-level destructive buttons stay neutral outline; confirmation dialogs own crimson fill.
    expect(vibesCss).toContain(".atelier .btn--danger{background:transparent;color:var(--x-secondary);border-color:var(--x-hairline)}")
    expect(vibesCss).toContain(".atelier .action-dialog .btn--danger{background:var(--x-stop-bg);color:var(--x-stop-fg);border-color:transparent}")

    // Inline surfaces drop heavy shadows and calibrate interactive transitions onto --ease-out.
    expect(vibesCss).toContain('--ease-out:cubic-bezier(0.22,1,0.36,1)')
    expect(vibesCss).toContain(".atelier .vq__card{border-radius:var(--r-lg);box-shadow:none}")
    expect(vibesCss).toContain(".atelier .welcome__logo{width:40px;height:40px;border-radius:var(--r-md);object-fit:cover;box-shadow:none;")
  })

  test('SupervisorControls, Safety fieldset, Superagent panels, Setup, Shortcuts, ImportChat, FindBar, and AppBanner follow Paseo design grammar across surfaces', async () => {
    const vscodeCss = await Bun.file(new URL('../src/vscode/ui/vscode.css', import.meta.url)).text()
    const mobileCss = await Bun.file(new URL('../src/mobile/mobile.css', import.meta.url)).text()

    // SupervisorControls tabs keep flexible height and left alignment instead of 32px Settings .mtab clipping.
    expect(vibesCss).toContain('.modal.xcontrols .modal__side .mtab.xcontrols__tab{display:flex;flex-direction:column;align-items:flex-start;justify-content:center;gap:3px;width:100%;height:auto;min-height:48px;')
    expect(vibesCss).toContain('.modal.xcontrols>.modal__main:not(:has(>.settings-topbar)){padding:24px 32px 40px}')

    // Supervisor rows use their own selectors, separate from XChoice dropdown rows.
    expect(vibesCss).toContain('.atelier .super-page .super-options{')
    expect(vibesCss).toContain('.atelier .super-page .super-open{')
    expect(vibesCss).not.toContain('.atelier .xlist__row{display:flex;align-items:flex-start;')

    // Supervisor Inbox badge uses semantic contrast tokens (legible in both light & dark modes).
    expect(vibesCss).toContain('.atelier .supervisor__badge{display:inline-flex;align-items:center;justify-content:center;min-width:18px;height:18px;padding:0 5px;border-radius:999px;border:1px solid var(--x-needs-border);background:var(--x-needs-bg);color:var(--x-needs-text);')

    // Superagent Safety Owner controls replace raw browser-default <fieldset> chrome in Desktop, VS Code, and Mobile.
    expect(vibesCss).toContain('.atelier .superagent-controls fieldset{margin:0;padding:16px 18px;border:1px solid var(--x-hairline);border-radius:var(--r-md,12px);background:var(--x-card);')
    expect(vibesCss).toContain('.atelier .superagent-controls fieldset>legend{float:left;width:100%;')
    expect(vscodeCss).toContain('.atelier.xv .superagent-controls fieldset{padding:12px 14px}')
    expect(mobileCss).toContain('.superagent-controls fieldset {')
    expect(mobileCss).toContain('.superagent-controls fieldset > legend {')

    // Text-input containers (FindBar, ImportChat search, SideQuestion composer) never draw loud blue focus rings.
    expect(vibesCss).toContain('.atelier .findbar:focus-within{border-color:var(--x-separator);')
    expect(vibesCss).toContain('.atelier .import-chat-modal__search:focus-within{border-color:var(--x-separator);box-shadow:none;')
    expect(vibesCss).toContain('.atelier .side-question__composer-box:focus-within{border-color:var(--x-separator);box-shadow:none}')

    // Update banner docks below the 46px workspace header instead of obscuring the breadcrumb bar.
    expect(vibesCss).toContain('.atelier .appbanner{top:52px;')

    // Setup and Shortcuts modals share Paseo card framing and quiet typography.
    expect(vibesCss).toContain('.atelier .setup-steps{margin:0 0 18px;border:1px solid var(--x-hairline);border-radius:var(--r-md);background:var(--x-card);overflow:hidden}')
    expect(vibesCss).toContain('.atelier .shortcuts__head{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;margin-bottom:14px}')
  })

  test('scroll edges, approval grouping, output previews and keyboard focus marks stay wired', () => {
    // The thread list fades at whichever edge still has rows, from its own scroll position.
    expect(vibesCss).toContain("@property --x-fade-t{syntax:'<length>';inherits:false;initial-value:0px}")
    expect(vibesCss).toContain('@keyframes x-scroll-fade{')
    expect(vibesCss).toContain('animation:x-scroll-fade linear both;animation-timeline:scroll(self);')
    // Deny sits alone on the left; the two ways to allow are grouped on the right.
    expect(vibesCss).toContain('& .vq--approval .vq__actions>.vq__skip:first-child{margin-right:auto}')
    // A capped output preview fades out instead of slicing its last line.
    expect(vibesCss).toContain('&:not([data-full]):has(>.output-viewer__more) .output-viewer__text{mask-image:linear-gradient(#000 calc(100% - 36px),transparent)')
    // The transcript keeps a keyboard focus mark, and selected-row meta text keeps AA contrast in light.
    expect(vibesCss).toContain('.atelier .stream:focus-visible{box-shadow:inset 0 0 0 1px')
    expect(vibesCss).toContain(':is(.sess__age,.t3-thread__age,.t3-thread__branch){color:var(--x-secondary)}')
    // Neo prompt glyph tracks the input size so the two share a baseline.
    expect(neoCss).toContain("content:'❯';font:700 calc(var(--ui-font) + 4px)/1.45 var(--mono)")
  })

  test('the Xerxes theme lights the top of the Home screen, and only the Home screen', () => {
    const scope = ":root[data-style='vibes'][data-palette='xerxes']:not([data-backdrop]):not([data-host='vscode']):not(#vibes):not(#motion) .atelier"
    // The light is painted once on the window body while Home is showing, and the chrome is
    // transparent over it, so it runs from the window edge down through the title bar and sidebar top.
    expect(vibesCss).toContain(`${scope} .app__body:has(.chat__body--home){\n  background:linear-gradient(90deg,transparent 18%,rgb(107 147 245 / 42%) 58%,transparent 96%) top/100% 1px no-repeat,radial-gradient(`)
    expect(vibesCss).toContain('  & :is(.side,.chat),&>.desktop-rail,&>.desktop-rail:not(.t3-surface-launcher)>header{background:transparent}')
    // A conversation stays flat: nothing lights or clears the chrome outside the Home scope.
    expect(vibesCss).not.toContain(`${scope}{\n  & .app__body{background:`)
    expect(vibesCss).not.toContain('& :is(.side,.chat){background:transparent}')
    // Only the 52px header strip animates, and it stops when the window is not in use.
    expect(vibesCss).toContain('@keyframes x-edge-drift{from{background-position:0% 0}to{background-position:100% 0}}')
    expect(vibesCss.split('x-edge-drift 26s').length).toBe(2)
    expect(vibesCss).toContain(":root[data-style='vibes'][data-palette='xerxes']:is([data-perf-paused='true'],[data-window-unfocused],[data-occluded]):not([data-backdrop]):not([data-host='vscode']):not(#vibes):not(#motion) .atelier .app__body:has(.chat__body--home) .chat__head{animation-play-state:paused}")
    // Settings is a solid sheet: its lit top bar keeps a solid base because content scrolls under it.
    expect(vibesCss).toMatch(/& \.settings-topbar\{background:linear-gradient\([^}]+,var\(--x-screen\)\}/)
  })
})

test('Settings keeps readable Xerxes hints and a single gap before the first group', () => {
  expect(vibesCss).toMatch(/\[data-palette='xerxes'\][^{]*:not\(\[data-host='vscode'\]\)[^{]*\.atelier\{\s*& :is\(\.modal\[data-active-tab\],\.rsec__search\) :is\(input,textarea\)::placeholder\{color:var\(--x-secondary\);opacity:1\}/)
  expect(vibesCss).toContain('.modal[data-active-tab] .seg button.is-on{color:var(--x-accent-text);background:var(--x-accent-soft)}')
  expect(vibesCss).toContain('.settings-page-body>.modal__sub+*')
  expect(vibesCss).toContain('.settings-page-body>.modal__sub+.field>label:first-child{margin-top:0}')
  expect(vibesCss).toContain('.terminal-row__meta{font-variant-numeric:tabular-nums;overflow-wrap:anywhere}')
  expect(vibesCss).toMatch(/@container terminal [^}]*\.terminal-row__head\{flex-wrap:wrap;[^@]*\.terminal-row__actions\{flex:1 1 100%/)
})

test('compact panels let names wrap and keep keyboard actions visible', () => {
  expect(vibesCss).toContain('.rsec__row--artifact>.rsec__open){height:auto;min-height:32px')
  expect(vibesCss).toMatch(/\.rsec__row \.rsec__name\{[^}]*-webkit-line-clamp:2;white-space:normal;[^}]*overflow-wrap:anywhere/)
  expect(vibesCss).toContain('.rsec__row:focus-within .rsec__pin{opacity:1}')
  expect(vibesCss).toContain('.rsec__kind-pill:is([data-kind=\'html\'],[data-kind=\'code\']){color:var(--x-secondary)')
  expect(vibesCss).toContain('.swarm-board:not([data-split]) .swarm-tabs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))')
  expect(vibesCss).toContain('.scm-file__open{flex-direction:column;align-items:stretch;gap:2px}')
  expect(vibesCss).toContain('.scm-file__open,.seg button):focus-visible{outline:2px solid var(--x-focus);outline-offset:-2px}')
  expect(readCss('GitPanel.tsx')).toContain('aria-description={file.path}')
  expect(readCss('GitPanel.tsx')).toContain("aria-current={isSelected ? 'true' : undefined}")
})

test('compact metadata remains readable when the title needs its own line', () => {
  expect(vibesCss).toContain(".terminal-row:has([aria-expanded='true']) .terminal-row__command{white-space:pre-wrap;overflow-wrap:anywhere}")
  expect(vibesCss).toContain('.scm-file__dir{flex:none;max-width:100%;line-height:1.3}')
  expect(vibesCss).toMatch(/@container artifact \(max-width:330px\)[^@]*\.rsec__row--artifact \.rsec__name\{flex:1 0 calc\(100% - 28px\)\}/)
  expect(vibesCss).toContain('.swarm-channel__name{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}')
  expect(vibesCss).toContain('.swarm-board button.swarm-channel.is-archived{opacity:1}')
})

test('card focus remains separate from the checked border and conditional controls retain keyboard navigation', () => {
  expect(vibesCss).toContain('.palette-grid .palette-card:focus-visible{outline:2px solid var(--x-focus);outline-offset:2px}')
  expect(readCss('Overlays.tsx')).toContain('variant="segments" label="Blur" ariaLabelledBy="backdrop-system-blur"')
  const panels = readCss('RailSections.tsx')
  expect(panels).toContain('input.current?.focus()')
  expect(panels).toContain('agentKindLabel(row.agentDetails).toLowerCase().includes(query)')
  expect(panels).toContain('(!hideFinished || query) && finished.map(line)')
  expect(panels).toMatch(/setLoaded\(false\); setReload\(value => value \+ 1\).*?>Retry/)
  expect(readCss('TerminalsPanel.tsx')).toContain('setOpen(false); inspectButton.current?.focus()')
  expect(readCss('SideQuestionActivity.tsx')).toMatch(/const paused = usePerfPaused\(\)[\s\S]*?if \(paused\) return[\s\S]*?clearInterval\(timer\)/)
})
