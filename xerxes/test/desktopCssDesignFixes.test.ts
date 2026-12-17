// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

import { DEFAULT_FONT_SIZE } from '../src/desktop/renderer/appearance.js'
import { PALETTES } from '../src/desktop/renderer/palettes.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const rendererDir = join(import.meta.dir, '../src/desktop/renderer')
const readCss = (name: string): string => readFileSync(join(rendererDir, name), 'utf8')
const expectNone = (css: string, needles: readonly string[]): void => { for (const n of needles) expect(css).not.toContain(n) }
const [appCss, atelierCss, layoutCss, vibesCss, neoCss] = ['app.css', 'atelier.css', 'layout.css', 'vibes.css', 'neo.css'].map(readCss) as [string, string, string, string, string]

const relLum = (hex: string): number => {
  const c = hex.replace('#', ''), lin = (i: number) => { const v = Number.parseInt(c.slice(i, i + 2), 16) / 255; return v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4 }
  return 0.2126 * lin(0) + 0.7152 * lin(2) + 0.0722 * lin(4)
}
const contrastRatio = (fg: string, bg: string): number => { const l1 = relLum(fg), l2 = relLum(bg); return (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05) }

function parseBlockTokens(css: string, header: string): Record<string, string> {
  const start = css.indexOf(header)
  expect(start).toBeGreaterThan(-1)
  const open = css.indexOf('{', start), close = css.indexOf('}', open)
  const tokens: Record<string, string> = {}
  for (const m of css.slice(open + 1, close).matchAll(/(--[a-z0-9-]+)\s*:\s*([^;]+);?/gi)) tokens[m[1]!] = m[2]!.trim()
  return tokens
}

describe('Desktop CSS & design system fixes', () => {
  test('inline and floating branch pickers reset only row and close button borders outside forced colors', () => {
    expect(atelierCss).toMatch(/@media \(forced-colors:none\)\{\s*& \.scm-branches li>button,& \.scm-branches__head>\.scm-tool\{border:0\}/)
    expect(atelierCss).toContain('.scm-branches :is(input,button):focus-visible{outline:2px solid var(--x-accent)')
  })

  test('macOS traffic-light clearance works in focus mode and scales with --ui-zoom', () => {
    expectMarkupContainsAll(vibesCss, ['.atelier.atelier--focus:not(.app--no-traffic-lights) .chat__head.t3-topbar{padding-left:calc(84px / var(--ui-zoom, 1))}', '.atelier .t3-side__head{', 'padding:0 10px 0 calc(84px / var(--ui-zoom, 1))'])
    expectNone(vibesCss, ['.atelier .atelier--focus', 'padding:0 10px 0 74px'])
  })

  test('Vibes & Neo pane backgrounds yield to [data-backdrop] and inset corner notches are neutralized', () => {
    expectMarkupContainsAll(vibesCss, [
      ":root[data-style='vibes']:not([data-backdrop]):not([data-host='vscode']):not(#vibes) body{background:var(--x-backdrop)}",
      ":root:is([data-style='vibes'],[data-style='neo']):not([data-backdrop]):not([data-host='vscode']):not(#vibes) .atelier :is(.side,.top){background:var(--x-chrome)}",
      ":root:is([data-style='vibes'],[data-style='neo']):not([data-backdrop]):not([data-host='vscode']):not(#vibes) .atelier :is(.app__body,.chat){background:var(--x-screen)}",
      ":root:is([data-style='vibes'],[data-style='neo']):not([data-backdrop]):not([data-host='vscode']):not(#vibes) .atelier .chat__head.t3-topbar{background:var(--x-screen)}",
      ":root:is([data-style='vibes'],[data-style='neo']):not([data-backdrop]):not([data-host='vscode']):not(#vibes) .atelier .desktop-rail{background:var(--x-screen)}",
      ":root:is([data-style='vibes'],[data-style='neo']):not([data-backdrop]):not([data-host='vscode']):not(#vibes) .atelier .app__body>.desktop-rail:not(.t3-surface-launcher)>header{background:var(--x-screen)}",
      ":root:is([data-style='vibes'],[data-style='neo']):not([data-backdrop]):not([data-host='vscode']):not(#vibes) .atelier :is(.scm__side,.scm__diff,.file-browser,.file-browser__preview,.term){background:var(--x-screen)}",
      ":root:is([data-style='vibes'],[data-style='neo'])[data-backdrop]:not(#vibes) .atelier .scm__diff>pre.change-review__source{--diff-bg:transparent;background:transparent}",
    ])
    expectMarkupContainsAll(neoCss, [
      ":root[data-style='neo']:not([data-backdrop]):not([data-host='vscode']):not(#neo) .atelier .side{background:var(--x-chrome)}",
      ":root[data-style='neo']:not([data-backdrop]):not([data-host='vscode']):not(#neo) .atelier .top{background:var(--x-chrome)}",
      ":root[data-style='neo']:not([data-backdrop]):not([data-host='vscode']):not(#neo) .atelier .app__body,",
      ":root[data-style='neo']:not([data-backdrop]):not([data-host='vscode']):not(#neo) .atelier .chat{background:var(--x-screen)}",
      ":root[data-style='neo']:not([data-backdrop]):not([data-host='vscode']):not(#neo) .atelier .desktop-rail{background:var(--x-chrome)}",
    ])
    expect(atelierCss).toContain(":root[data-backdrop='transparent'][data-layout='claude'] .atelier .desktop-rail::after{content:none;border:solid var(--x-screen);border-width:0}")
    expect(atelierCss).not.toContain('border-width:0 12px 12px 12px')
  })

  test('checked .vq__radio works in both Vibes & Neo and uses var(--x-on-accent) for contrast', () => {
    expect(vibesCss).toContain(":root:is([data-style='vibes'],[data-style='neo']):not(#vibes) .atelier :is(.vq__opt,.vq__other-toggle)[aria-checked='true']>.vq__radio{border:0;background:radial-gradient(circle,var(--x-on-accent) 0 3.5px,var(--x-accent) 4px)}")
    expect(vibesCss).not.toContain('radial-gradient(circle,#ffffff')
    expect(neoCss).toContain(":root[data-style='neo']:not(#neo) .atelier :is(.vq__opt,.vq__other-toggle)[aria-checked='true']>.vq__radio{border:0;background:var(--x-on-accent);box-shadow:inset 0 0 0 4px var(--x-accent)}")
  })

  test('VS Code cascade protection gates desktop surfaces, composer card, and modal sizing', () => {
    expectMarkupContainsAll(vibesCss, [
      ":root[data-style='vibes']:not([data-host='vscode']):not(#vibes){",
      ":root[data-style='vibes'][data-theme='light']:not([data-host='vscode']):not(#vibes){",
      ":root[data-style='vibes']:not([data-host='vscode']):not(#vibes) .atelier .composer-wrap:not(.agent-dock) .composer__input{",
      ":root:is([data-style='vibes'],[data-style='neo']):not([data-host='vscode']):not(#vibes) .atelier .backdrop>.modal:has(>.modal__side){",
    ])
    expectMarkupContainsAll(layoutCss, [
      ":root:not([data-host='vscode']):not(#layout){--x-popover:var(--x-dialog)}",
      ":root:not([data-host='vscode']):not(#layout) .atelier .composer-wrap{display:grid;grid-template-columns:minmax(0,1fr) auto;",
      ":root:not([data-host='vscode']):not(#layout) .atelier .modal:has(>.modal__side){width:min(980px,calc(100vw - 48px));",
    ])
  })

  test('right-rail tabs expand labels for active/item/wide/compact tabs and place close inline', () => {
    expectMarkupContainsAll(vibesCss, [
      ".desktop-rail:is([data-fit='wide'],[data-fit='compact'])>header .desktop-rail__tab>button.desktop-rail__tabmain>span,",
      ".desktop-rail>header .desktop-rail__tab:is([data-selected],[data-item-tab],[data-has-label])>button.desktop-rail__tabmain>span{position:static;width:auto;height:auto;max-width:140px;",
      '.desktop-rail__tab>button.desktop-rail__tabclose{position:static;display:inline-grid;',
    ])
    expect(vibesCss).not.toContain('top:-4px;right:-4px')
  })

  test('SwarmBoard & SideQuestion stay pinned flex at all viewport sizes without media gate', () => {
    expectNone(atelierCss, ['@media (min-width:960px) and (min-height:640px)', '@media(min-width:960px) and (min-height:640px)'])
    expectMarkupContainsAll(atelierCss, ['.atelier .desktop-rail>.studio-sheet-content:has(>.swarm-board),', '.atelier .desktop-rail>.studio-sheet-content:has(>.side-question){display:flex;flex-direction:column;overflow:hidden}'])
  })

  test('two-column Settings modal sizing is scoped to .modal:has(>.modal__side) so single-column dialogs stay compact', () => {
    expect(vibesCss).not.toContain(':not(.modal--single)')
    expect(layoutCss).not.toContain(':not(.modal--single)')
    expectMarkupContainsAll(vibesCss, ['.atelier .backdrop>.modal:has(>.modal__side){width:min(1022px,', '.atelier .backdrop>.modal:not(:has(>.modal__side)){width:min(580px,calc(100vw - 48px));height:auto;max-height:calc(100dvh - 64px);'])
    expect(layoutCss).toContain('.atelier .modal:not(:has(>.modal__side)){width:min(580px,calc(100vw - 48px));height:auto;max-height:calc(100dvh - 64px);')
  })

  test('alien Material-3 Google Gemini ws-gemini overrides are completely removed from atelier.css', () => {
    expectNone(atelierCss, ['--g-bg', '--g-primary', '#131314', '#a8c7fa', '#ws-gemini', '.ws-gemini'])
    expectMarkupContainsAll(atelierCss, ['.workspace-sheet.studio-sheet{', '.workspace-panel .ws-card{'])
  })

  test('dead animations, specificity, launcher header, flush rails, orb jump, SCM compact & perf regressions are fixed', () => {
    expectMarkupContainsAll(atelierCss, ['.swarm-ov-spin>svg{animation:studio-spin 1.1s linear infinite}', ":root[data-layout='claude']:not([data-style='vibes']):not([data-style='neo']) .atelier .file-browser__document{border-radius:var(--r-md);overflow:hidden}"])
    expect(atelierCss).not.toMatch(/animation:\s*spin\b/)
    expect(neoCss).toContain(":root[data-style='neo']:not(#neo):not(#neo-corners) .atelier :is(")
    expectMarkupContainsAll(vibesCss, [':not(#vibes):not(#artdoc-vibes) .atelier .rsec--detail .artdoc__title{', '.app__body>.desktop-rail:not(.t3-surface-launcher)>header{', '.desktop-rail :is(.file-browser__document,.file-preview){border-radius:0}'])
    expectMarkupContainsAll(layoutCss, [
      ":root:not(#layout):not(#tool-ux) .atelier .railstatus .railstatus__orb,:root:not(#layout):not(#tool-ux) .atelier .railstatus[data-tone='working'] .railstatus__orb{display:none}",
      'grid-template-columns:var(--scm-list-width) 1px minmax(0,1fr)', '@container scm-layout (max-width:640px){',
      '.scm.scm--reading>.panel-divider,', '.scm.scm--reading>.scm__side{display:none}', '.scm__commit textarea{min-height:56px;height:auto;',
      '[data-wrap=true] .diff-code{white-space:pre-wrap;overflow-wrap:anywhere}',
    ])
    expectNone(vibesCss, ['--t3-grain', 'feTurbulence'])
    for (const m of vibesCss.matchAll(/\.t3-details-card\{([^}]*)\}/g)) expect(m[1]).not.toContain('backdrop-filter')
    const composerBgRule = vibesCss.match(/:root\[data-style='vibes'\]:not\(\[data-host='vscode'\]\):not\(#vibes\) \.atelier \.composer-wrap:not\(\.agent-dock\) :is\(\.composer__images,\.composer__input,\.composer__toolbar\)\{([^}]*)\}/)?.[1]
    expect(composerBgRule).toBeDefined()
    expect(composerBgRule).not.toContain('backdrop-filter')
  })

  test('z-index scale keeps Settings modal above the findbar and separates toasts', () => {
    const zVal = (name: string): number => { const m = appCss.match(new RegExp(`${name}:\\s*(\\d+)`)); expect(m).not.toBeNull(); return Number(m![1]) }
    const order = ['--z-dialog', '--z-picker', '--z-menu', '--z-modal', '--z-find', '--z-dock', '--z-scrim', '--z-sheet', '--z-toast'].map(zVal)
    for (let i = 0; i < order.length - 1; i += 1) expect(order[i]!).toBeGreaterThan(order[i + 1]!)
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
    const everforest = PALETTES.find(p => p.name === 'everforest')!
    expect('light' in everforest && 'dark' in everforest).toBe(true)
    if ('light' in everforest) {
      expect(everforest.light.border).not.toBe(everforest.light.background)
      expect(everforest.light.card).not.toBe(everforest.light.background)
      expect(everforest.dark.border).not.toBe(everforest.dark.background)
      expect(everforest.dark.card).not.toBe(everforest.dark.background)
    }
    const catppuccin = PALETTES.find(p => p.name === 'catppuccin')!
    expect('light' in catppuccin && 'dark' in catppuccin).toBe(true)
    if ('light' in catppuccin) {
      expect(catppuccin.light.mutedForeground).not.toBe(catppuccin.light.foreground)
      expect(catppuccin.dark.mutedForeground).not.toBe(catppuccin.dark.foreground)
    }
    const solarized = PALETTES.find(p => p.name === 'solarized')!
    expect('dark' in solarized).toBe(true)
    if ('dark' in solarized) expect(solarized.dark.card).not.toBe(solarized.dark.background)

    const vibesDark = parseBlockTokens(vibesCss, ":root[data-style='vibes']:not([data-host='vscode']):not(#vibes)")
    for (const bg of [vibesDark['--x-screen']!, vibesDark['--x-card']!, vibesDark['--x-selected']!, vibesDark['--x-user-bubble']!]) {
      for (const fg of ['--x-meta', '--x-caption', '--x-numeric', '--x-secondary']) expect(contrastRatio(vibesDark[fg]!, bg)).toBeGreaterThanOrEqual(4.5)
    }
    const vibesLight = parseBlockTokens(vibesCss, ":root[data-style='vibes'][data-theme='light']:not([data-host='vscode']):not(#vibes)")
    expect(contrastRatio(vibesLight['--x-meta']!, vibesLight['--x-screen']!)).toBeGreaterThanOrEqual(4.5)
    expect(contrastRatio(vibesLight['--x-meta']!, vibesLight['--x-chip']!)).toBeGreaterThanOrEqual(4.5)
    expect(contrastRatio(vibesLight['--x-needs']!, vibesLight['--x-needs-bg']!)).toBeGreaterThanOrEqual(4.5)
  })

  test('data-font (--ui-small / --ui-font / --ui-large) scaling and peer CSS hooks are wired', () => {
    expectMarkupContainsAll(vibesCss, ['.t3-thread__title{font:400 var(--ui-large)/1.3 var(--sans)', '.t3-breadcrumb__project{', 'font:400 var(--ui-large)/1 var(--sans)', '.menu .menu__item{min-height:30px;padding:0 10px;font:400 var(--ui-large)/1.2 var(--sans)}', '.t3-mpop__row.is-focused{background:var(--mac-control);color:var(--x-title)}', '.t3-breadcrumb__actions{width:24px;height:24px;min-width:24px}', '.vq__other-toggle{'])
    expect(layoutCss).toContain('.modal__main :is(.modal__title,.hubphone>h3){font:600 calc(var(--ui-large) + 2px)/1.3 var(--sans)')
    expectMarkupContainsAll(appCss, ['.md ol { margin: 0 0 6px; padding-left: 22px; list-style: decimal; }', '.md ol > li::before { content: none; }'])
    expectMarkupContainsAll(atelierCss, ['.picker-layer>:is(.t3-scope-pop,.t3-add-pop,.t3-snooze-menu){pointer-events:auto;z-index:1}', '.atelier .learned-group__confirm{', '.atelier .learning-outcome{'])
  })

  test('sidebar hides permanent scrollbar track while preserving the 4-dot resize grip', () => {
    expectMarkupContainsAll(vibesCss, ['.t3-side__list{display:flex;flex-direction:column;gap:8px;padding:4px 8px 6px;min-height:0;flex:1 1 auto;overflow-y:auto;scrollbar-width:none}', '.t3-side__list::-webkit-scrollbar{display:none}', 'repeating-linear-gradient(to bottom,var(--x-meta) 0 2px,transparent 2px 5px)', ':is(.stream,.modal__side,.desktop-rail .studio-sheet-content)::-webkit-scrollbar-thumb{background-color:transparent}'])
  })

  test('busy or focused composers never acquire the waiting effect', () => {
    expect(appCss).not.toContain('.decision-dock')
    expect(vibesCss).toContain('.vq__opts[data-compact]{display:flex;flex-flow:row wrap;')
    // The moving monochrome ring is back only on the XERXES dock while it works (owner request); ordinary chat stays calm.
    expect([...vibesCss.matchAll(/([^{}]*)\{[^{}]*animation:x-aurora/g)].map(m => m[1]!.trim()))
      .toEqual(['& .composer-wrap.supervisor__dock[data-working]:not(:has(>.voice-edge))::after'])
    expect(vibesCss).not.toContain(':has(>.composer-status)::after')
    expect(vibesCss).toContain('.composer-wrap:not(.agent-dock):focus-within::after{opacity:.7}')
    expectMarkupContainsAll(appCss, ['.decision-edge{position:absolute;', '.decision-edge>canvas{display:block;', 'pointer-events:none'])
  })

  test('desktop typography, palette-owned links, flat inline surfaces, and direct workspace headers stay enforced', () => {
    expect(Number(DEFAULT_FONT_SIZE)).toBeGreaterThanOrEqual(13)
    expect(appCss).toContain(':root{--ui-font:13px;--ui-small:12px;--ui-large:14px;--ui-prose:15px}')
    expectMarkupContainsAll(vibesCss, ['--m-soft:linear(', '@starting-style{opacity:0;translate:0 12px}', ":root:is([data-perf-paused='true'],[data-window-unfocused],[data-occluded]):not(#vibes):not(#motion) .atelier :is(.composer-wrap,.sess__dot)::after", '@keyframes x-ping', '@keyframes x-stop-ring', '@keyframes x-shine', '.atelier .md :is(a,a.md__link){color:var(--x-accent-text,var(--x-accent));', '.atelier .btn--danger{background:transparent;color:var(--x-secondary);border-color:var(--x-hairline)}', '.atelier .action-dialog .btn--danger{background:var(--x-stop-bg);color:var(--x-stop-fg);border-color:transparent}', '--ease-out:cubic-bezier(0.22,1,0.36,1)', '.atelier .vq__card{border-radius:var(--r-lg);box-shadow:none}', '.atelier .welcome__logo{width:40px;height:40px;border-radius:var(--r-md);object-fit:cover;box-shadow:none;'])
    expect(vibesCss).not.toMatch(/transition:\s*all\b/)
    expectNone(vibesCss, ['.t3-file-badge--', '.atelier .md :is(a,a.md__link){color:#60a5fa'])
    for (const sheet of [appCss, layoutCss, vibesCss, atelierCss, neoCss]) expect(sheet).not.toMatch(/calc\(var\(--ui-(?:small|font|large)\) [+-] \d*\.5px\)/)
    expectNone(atelierCss, ['Didot', '.agents-hero__eyebrow'])
    expect(atelierCss).toContain('.workspace-heading{')
  })

  test('SupervisorControls, Safety fieldset, Superagent panels, Setup, Shortcuts, ImportChat, FindBar, and AppBanner follow Paseo design grammar across surfaces', async () => {
    const vscodeCss = await Bun.file(new URL('../src/vscode/ui/vscode.css', import.meta.url)).text()
    const mobileCss = await Bun.file(new URL('../src/mobile/mobile.css', import.meta.url)).text()
    expectMarkupContainsAll(vibesCss, [
      '.modal.xcontrols .modal__side .mtab.xcontrols__tab{display:flex;flex-direction:column;align-items:flex-start;justify-content:center;gap:3px;width:100%;height:auto;min-height:48px;',
      '.modal.xcontrols>.modal__main:not(:has(>.settings-topbar)){padding:24px 32px 40px}',
      '.atelier .super-page .super-options{', '.atelier .super-page .super-open{',
      '.atelier .supervisor__badge{display:inline-flex;align-items:center;justify-content:center;min-width:18px;height:18px;padding:0 5px;border-radius:999px;border:1px solid var(--x-needs-border);background:var(--x-needs-bg);color:var(--x-needs-text);',
      '.atelier .superagent-controls fieldset{margin:0;padding:16px 18px;border:1px solid var(--x-hairline);border-radius:var(--r-md,12px);background:var(--x-card);',
      '.atelier .superagent-controls fieldset>legend{float:left;width:100%;',
      '.atelier .findbar:focus-within{border-color:var(--x-separator);', '.atelier .import-chat-modal__search:focus-within{border-color:var(--x-separator);box-shadow:none;',
      '.atelier .side-question__composer-box:focus-within{border-color:var(--x-separator);box-shadow:none}', '.atelier .appbanner{top:52px;',
      '.atelier .setup-steps{margin:0 0 18px;border:1px solid var(--x-hairline);border-radius:var(--r-md);background:var(--x-card);overflow:hidden}',
      '.atelier .shortcuts__head{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;margin-bottom:14px}',
    ])
    expect(vibesCss).not.toContain('.atelier .xlist__row{display:flex;align-items:flex-start;')
    expect(vscodeCss).toContain('.atelier.xv .superagent-controls fieldset{padding:12px 14px}')
    expectMarkupContainsAll(mobileCss, ['.superagent-controls fieldset {', '.superagent-controls fieldset > legend {'])
  })

  test('scroll edges, approval grouping, output previews and keyboard focus marks stay wired', () => {
    expectMarkupContainsAll(vibesCss, [
      "@property --x-fade-t{syntax:'<length>';inherits:false;initial-value:0px}", '@keyframes x-scroll-fade{',
      'animation:x-scroll-fade linear both;animation-timeline:scroll(self);', '& .vq--approval .vq__actions>.vq__skip:first-child{margin-right:auto}',
      '&:not([data-full]):has(>.output-viewer__more) .output-viewer__text{mask-image:linear-gradient(#000 calc(100% - 36px),transparent)',
      '.atelier .stream:focus-visible{box-shadow:inset 0 0 0 1px', ':is(.sess__age,.t3-thread__age,.t3-thread__branch){color:var(--x-secondary)}',
    ])
    expect(neoCss).toContain("content:'❯';font:700 var(--ui-prose)/1.45 var(--mono)")
  })

  test('the Xerxes theme lights the top of the Home screen, and only the Home screen', () => {
    const scope = ":root[data-style='vibes'][data-palette='xerxes']:not([data-backdrop]):not([data-host='vscode']):not(#vibes):not(#motion) .atelier"
    expectMarkupContainsAll(vibesCss, [
      `${scope} .app__body:has(.chat__body--home){\n  background:linear-gradient(90deg,transparent 18%,rgb(107 147 245 / 42%) 58%,transparent 96%) top/100% 1px no-repeat,radial-gradient(`,
      '  & :is(.side,.chat),&>.desktop-rail,&>.desktop-rail:not(.t3-surface-launcher)>header{background:transparent}',
      '@keyframes x-edge-drift{from{background-position:0% 0}to{background-position:100% 0}}',
      ":root[data-style='vibes'][data-palette='xerxes']:is([data-perf-paused='true'],[data-window-unfocused],[data-occluded]):not([data-backdrop]):not([data-host='vscode']):not(#vibes):not(#motion) .atelier .app__body:has(.chat__body--home) .chat__head{animation-play-state:paused}",
    ])
    expectNone(vibesCss, [`${scope}{\n  & .app__body{background:`, '& :is(.side,.chat){background:transparent}'])
    expect(vibesCss.split('x-edge-drift 26s').length).toBe(2)
    expect(vibesCss).toMatch(/& \.settings-topbar\{background:linear-gradient\([^}]+,var\(--x-screen\)\}/)
  })
})

test('Settings keeps readable Xerxes hints and a single gap before the first group', () => {
  expect(vibesCss).toMatch(/\[data-palette='xerxes'\][^{]*:not\(\[data-host='vscode'\]\)[^{]*\.atelier\{\s*& :is\(\.modal\[data-active-tab\],\.rsec__search\) :is\(input,textarea\)::placeholder\{color:var\(--x-secondary\);opacity:1\}/)
  expectMarkupContainsAll(vibesCss, ['.modal[data-active-tab] .seg button.is-on{color:var(--x-accent-text);background:var(--x-accent-soft)}', '.settings-page-body>.modal__sub+*', '.settings-page-body>.modal__sub+.field>label:first-child{margin-top:0}', '.terminal-row__meta{font-variant-numeric:tabular-nums;overflow-wrap:anywhere}'])
  expect(vibesCss).toMatch(/@container terminal [^}]*\.terminal-row__head\{flex-wrap:wrap;[^@]*\.terminal-row__actions\{flex:1 1 100%/)
})

test('desktop MCP pair fields opt out of Settings field spacing so Remove aligns with the inputs', () => {
  expect(atelierCss).toContain(":root:not([data-host='vscode']) .atelier .mcp-pair>.field{margin-bottom:0}")
})

test('compact panels let names wrap and keep keyboard actions visible', () => {
  expectMarkupContainsAll(vibesCss, ['.rsec__row--artifact>.rsec__open){height:auto;min-height:32px', '.rsec__row:focus-within .rsec__pin{opacity:1}', ".rsec__kind-pill:is([data-kind='html'],[data-kind='code']){color:var(--x-secondary)", '.swarm-board:not([data-split]) .swarm-tabs{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))', '.scm-file__open{flex-direction:column;align-items:stretch;gap:2px}', '.scm-file__open,.seg button):focus-visible{outline:2px solid var(--x-focus);outline-offset:-2px}'])
  expect(vibesCss).toMatch(/\.rsec__row \.rsec__name\{[^}]*-webkit-line-clamp:2;white-space:normal;[^}]*overflow-wrap:anywhere/)
  expectMarkupContainsAll(readCss('GitPanel.tsx'), ['aria-description={file.path}', "aria-current={isSelected ? 'true' : undefined}"])
})

test('compact metadata remains readable when the title needs its own line', () => {
  expectMarkupContainsAll(vibesCss, [".terminal-row:has([aria-expanded='true']) .terminal-row__command{white-space:pre-wrap;overflow-wrap:anywhere}", '.scm-file__dir{flex:none;max-width:100%;line-height:1.3}', '.swarm-channel__name{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}', '.swarm-board button.swarm-channel.is-archived{opacity:1}'])
  expect(vibesCss).toMatch(/@container artifact \(max-width:330px\)[^@]*\.rsec__row--artifact \.rsec__name\{flex:1 0 calc\(100% - 28px\)\}/)
})

test('card focus remains separate from the checked border and conditional controls retain keyboard navigation', () => {
  expect(vibesCss).toContain('.palette-grid .palette-card:focus-visible{outline:2px solid var(--x-focus);outline-offset:2px}')
  expect(readCss('Overlays.tsx')).toContain('variant="segments" label="Blur" ariaLabelledBy="backdrop-system-blur"')
  const panels = readCss('RailSections.tsx')
  expectMarkupContainsAll(panels, ['input.current?.focus()', 'agentKindLabel(row.agentDetails).toLowerCase().includes(query)', '(!hideFinished || query) && finished.map(line)'])
  expect(panels).toMatch(/setLoaded\(false\); setReload\(value => value \+ 1\).*?>Retry/)
  expect(readCss('TerminalsPanel.tsx')).toContain('setOpen(false); inspectButton.current?.focus()')
  expect(readCss('SideQuestionActivity.tsx')).toMatch(/const paused = usePerfPaused\(\)[\s\S]*?if \(paused\) return[\s\S]*?clearInterval\(timer\)/)
})
