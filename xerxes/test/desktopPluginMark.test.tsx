// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { MCP_CONNECTORS } from '../src/client/mcpConnectorCatalog.js'
import { PluginMark } from '../src/desktop/renderer/PluginMark.js'

function render(id: string, name = id, kind?: 'connector' | 'skill' | 'plugin', size?: number) {
  return renderToStaticMarkup(createElement(PluginMark, {
    id, name, ...(kind === undefined ? {} : { kind }), ...(size === undefined ? {} : { size }),
  }))
}

test('provider marks are distinct decorative local vectors, including separate Google services', () => {
  const ids = ['linear', 'notion', 'github', 'google', 'gmail', 'calendar', 'google-docs', 'figma', 'slack',
    'canva', 'atlassian', 'supabase', 'vercel', 'stripe', 'cloudflare', 'sentry', 'neon', 'context7',
    'deepwiki', 'microsoft-learn', 'google-drive', 'dropbox', 'discord', 'asana', 'jira']
  const marks = ids.map(id => render(id))
  for (const mark of marks) {
    expect(mark).toContain('aria-hidden="true"')
    expect(mark).toContain('width="28" height="28"')
    expect(mark).toMatch(/<(path|circle|rect) /)
    expect(mark).not.toMatch(/<text|<image|<script|<foreignObject|href=|url\(/i)
  }
  expect(new Set(marks).size).toBe(ids.length)
})

test('every catalog connector has its own logo, drawn only in colours the stylesheet defines', async () => {
  const css = await Bun.file(new URL('../src/desktop/renderer/layout.css', import.meta.url)).text()
  const marks = MCP_CONNECTORS.map(c => render(c.id, c.name))
  for (const [i, mark] of marks.entries()) {
    expect(mark, `${MCP_CONNECTORS[i]!.name} still shows a letter`).not.toContain('<text')
    expect(mark).not.toMatch(/<image|href=|url\(|NaN|undefined/)
    for (const [, name] of mark.matchAll(/var\((--(?!x-)[\w-]+)/g)) expect(css).toContain(`${name}:`)
  }
  expect(new Set(marks).size).toBe(marks.length)
})

test('service IDs take precedence over names and aliases handle punctuation', () => {
  expect(render('gmail', 'Google')).toBe(render('google-mail'))
  expect(render('google_calendar')).toBe(render('calendar'))
  expect(render('custom', 'GitHub')).toBe(render('github'))
  expect(render('custom', 'Microsoft Learn')).toBe(render('microsoft-learn'))
})

test('skill and local plugin artwork is themed, resizable and independent of provider identity', () => {
  const skill = render('linear', 'Linear', 'skill', 36)
  const plugin = render('linear', 'Linear', 'plugin', 36)
  expect(skill).toContain('width="36" height="36"')
  expect(plugin).toContain('width="36" height="36"')
  expect(new Set([skill, plugin, render('linear', 'Linear', 'connector', 36)]).size).toBe(3)
  for (const mark of [skill, plugin]) expect(mark).toContain('var(--x-')
})

test('unknown services have safe, deterministic monograms even with reserved keys or markup', () => {
  const mark = render('constructor', '   Aurora')
  expect(mark).toContain('>A</text>')
  expect(mark).toBe(render('constructor', '   Aurora'))
  expect(render('__proto__', '<script>alert(1)</script>')).not.toMatch(/<script|alert\(/)
  expect(render('', '')).toContain('<svg')
})
