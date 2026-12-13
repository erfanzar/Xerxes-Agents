// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { Sidebar, VibesSideNav } from '../src/desktop/renderer/App.js'
import { Store } from '../src/desktop/renderer/store.js'

const holder = globalThis as { document?: unknown }, original = holder.document
afterEach(() => { holder.document = original })
const stamp = (style: string | null) => { holder.document = { documentElement: { dataset: {}, getAttribute: (n: string) => n === 'data-style' ? style : null } } }

test('Vibes sidebar shows Claude Code rows (XERXES lives in the XERXES | Code switch, not a row), and the other Xerxes destinations under More', () => {
  const html = renderToStaticMarkup(createElement(VibesSideNav, { snap: new Store().getSnapshot(), page: null, filter: '', setFilter: () => {}, defaultMoreOpen: true }))
  const rows = html.slice(0, html.indexOf('role="menu"')), menu = html.slice(html.indexOf('role="menu"'))
  expect(rows).not.toContain('<span>XERXES</span>')
  const order = ['New', 'Search', 'Artifacts', 'Customize', 'More'].map(l => rows.indexOf(`<span>${l}</span>`))
  expect(order.every(at => at >= 0)).toBe(true); expect([...order].sort((a, b) => a - b)).toEqual(order)
  for (const label of ['Tasks', 'Agents', 'Scheduled jobs', 'Filter tasks…']) expect(menu).toContain(`<span>${label}</span>`)
  expect(menu).not.toContain('<span>XERXES</span>')
})

test('Vibes and Neo share the T3 Code Sidebar V2; only an unstyled page (VS Code high contrast) keeps the classic rows', () => {
  const snap = new Store().getSnapshot()
  for (const style of ['vibes', 'neo']) {
    stamp(style)
    const t3 = renderToStaticMarkup(createElement(Sidebar, { snap, page: null }))
    for (const s of ['data-app-sidebar="true"', 't3-side__toolbar', 'vibes-foot__settings', 't3-wordmark']) expect(t3).toContain(s)
    expect(t3).not.toContain('sidebar-wordmark')
  }
  stamp(null)
  const classic = renderToStaticMarkup(createElement(Sidebar, { snap, page: null }))
  for (const gone of ['t3-side__toolbar', 'vibes-foot']) expect(classic).not.toContain(gone)
  for (const s of ['sidebar-wordmark', 'Skills &amp; tools', 'Scheduled jobs', 'Search message history', '<span>Settings</span>']) expect(classic).toContain(s)
})
