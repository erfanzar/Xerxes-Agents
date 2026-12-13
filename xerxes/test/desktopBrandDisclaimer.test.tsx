// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { RuntimeBrandIcon } from '../src/desktop/renderer/BrandMark.js'
import { SettingsModal, THIRD_PARTY_TRADEMARK_NOTICE, matchingSettingsTabs } from '../src/desktop/renderer/Overlays.js'
import { AgentBrandGlyph } from '../src/desktop/renderer/XerxesSprites.js'
import { DESKTOP_VERSION } from '../src/desktop/renderer/buildInfo.js'
import { store } from '../src/desktop/renderer/store.js'

const REPO_ROOT = resolve(import.meta.dir, '../..')

describe('Brand glyph rendering and trademark non-affiliation notice (V5)', () => {
  test('Antigravity runtime glyph renders the vector SVG cleanly through AgentBrandGlyph and RuntimeBrandIcon', () => {
    const glyph = renderToStaticMarkup(createElement(AgentBrandGlyph, { provider: 'antigravity', size: 16 }))
    const icon = renderToStaticMarkup(createElement(RuntimeBrandIcon, { provider: 'antigravity', size: 16 }))
    for (const html of [glyph, icon]) {
      for (const s of ['<svg', 'viewBox="-0.5 0.8 25 24.2"', 'data-brand-provider="antigravity"', 'aria-label="Antigravity"', 'M21.751 22.607', 'agy-clip-', '<radialGradient', 'rgb(49, 134, 255)', 'rgb(0, 185, 92)', 'rgb(251, 188, 4)', 'rgb(252, 65, 61)']) expect(html).toContain(s)
      expect(html.match(/#[0-9a-fA-F]{6}\b/g) ?? []).toEqual([])
    }
  })

  test('README includes a third-party trademark and non-affiliation notice covering Google, Anthropic, OpenAI, and xAI', () => {
    const readme = readFileSync(resolve(REPO_ROOT, 'README.md'), 'utf8')
    for (const s of ['## Trademark & Non-Affiliation Notice', 'independent, unofficial open-source project', 'Google (Google Antigravity, Gemini)', 'Anthropic (Claude, Claude Code)', 'OpenAI (Codex)', 'xAI (Grok)', 'property of their respective owners']) expect(readme).toContain(s)
  })

  test('Desktop and VS Code Settings render About version and third-party trademark disclaimer', () => {
    const holder = globalThis as { document?: unknown }, prior = holder.document
    try {
      holder.document = undefined
      const desktopHtml = renderToStaticMarkup(createElement(SettingsModal, { snap: { ...store.getSnapshot(), settingsOpen: true, settingsTab: 'general' } }))
      for (const s of ['>About</h3>', `Version ${DESKTOP_VERSION}`, 'Apache License 2.0', 'Third-party trademarks', THIRD_PARTY_TRADEMARK_NOTICE]) expect(desktopHtml).toContain(s)
      expect(matchingSettingsTabs('trademark').map(t => t.id)).toEqual(['general'])
      expect(matchingSettingsTabs('about').map(t => t.id)).toEqual(['general'])
      holder.document = { documentElement: { dataset: { host: 'vscode' } } }
      const vscodeHtml = renderToStaticMarkup(createElement(SettingsModal, { snap: { ...store.getSnapshot(), settingsOpen: true } }))
      for (const s of ['id="vscode-about-heading"', 'Third-party trademarks', THIRD_PARTY_TRADEMARK_NOTICE]) expect(vscodeHtml).toContain(s)
    } finally { holder.document = prior }
  })
})
