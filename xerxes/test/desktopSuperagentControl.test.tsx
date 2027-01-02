// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { SuperagentControlPanel } from '../src/client/SuperagentControlPanel.js'
import { initialHubState } from '../src/client/hubStore.js'
import { createSuperagentControlClient } from '../src/client/superagentControl.js'
import { SupervisorView } from '../src/desktop/renderer/SupervisorPage.js'

const raw = { control: { revision: 1, paused: false, killed: false, limits: { actions: 0 } }, usage: { actions: 0, wakes: 1, modelCalls: 2, tokens: null, usd: null } }
const mkClient = (request: (method: string) => Promise<unknown> = async () => raw) => createSuperagentControlClient({ allowed: () => true, request })

test('desktop Safety is an owner-only entry point wired to the shared control client', () => {
  const client = mkClient(), init = initialHubState()
  const render = (canEdit: boolean, withClient = true, chooserOpen = true) => renderToStaticMarkup(createElement(SupervisorView, {
    state: { ...init, autopilot: { ...init.autopilot, canEdit } }, ...(withClient ? { controlClient: client } : {}), hubLabel: 'local', now: 0,
    onSend: async () => true, onRespond() {}, onReopen() {}, onOpenSettings() {}, chooserOpen, onChooserChange() {}, onChooserShown() {}, onOptions() {}, onSaveModel: async () => true,
  }))
  const safetyButtons = (html: string) => Array.from(html.matchAll(/<button\b([^>]*)>([\s\S]*?)<\/button>/g))
    .filter(([, , body]) => body!.replace(/<[^>]*>/g, '').trim().startsWith('Safety'))
  expect(safetyButtons(render(true))).toHaveLength(1)
  expect(safetyButtons(render(true, true, false))).toHaveLength(0)
  expect(render(true, true, false)).toMatch(/aria-haspopup="dialog"[^>]*title="Model, safety and connection"/)
  expect(safetyButtons(render(false))).toHaveLength(0)
  expect(safetyButtons(render(true, false))).toHaveLength(0)
})

test('owner controls show explicit unknown usage, zero caps and human-only mutation buttons', async () => {
  const client = mkClient(); await client.load()
  const html = renderToStaticMarkup(createElement(SuperagentControlPanel, { client, online: true }))
  for (const s of ['Pause', 'Kill', 'Daily budgets', 'Unknown', 'Daily actions limit', 'value="0"']) expect(html).toContain(s)
  expect(html).not.toContain('Confirm kill')
})

test('Pause and Resume remain separate targets when admission state changes', async () => {
  for (const paused of [false, true]) {
    const client = mkClient(async () => ({ ...raw, control: { ...raw.control, paused } })); await client.load()
    const html = renderToStaticMarkup(createElement(SuperagentControlPanel, { client, online: true }))
    const pause = html.match(/<button[^>]*>Pause<\/button>/)?.[0], resume = html.match(/<button[^>]*>Resume new work<\/button>/)?.[0]
    expect(pause).toBeDefined(); expect(resume).toBeDefined()
    expect(pause?.includes('disabled')).toBe(paused); expect(resume?.includes('disabled')).toBe(!paused)
  }
})

test('when only one part of Xerxes is paused, the panel says so and keeps both buttons usable', async () => {
  for (const [paused, text] of [[true, 'can still start work'], [false, 'on the Hub are paused']] as const) {
    const client = mkClient(async () => ({ ...raw, control: { ...raw.control, paused }, partial: true })); await client.load()
    const html = renderToStaticMarkup(createElement(SuperagentControlPanel, { client, online: true }))
    expect(html).toContain('Partly paused'); expect(html).toContain(text)
    for (const label of ['Pause', 'Resume new work']) expect(html.match(new RegExp(`<button[^>]*>${label}</button>`))?.[0]).not.toContain('disabled')
  }
})

test('offline owner controls disable changes and do not mutate while rendering', async () => {
  let writes = 0
  const client = mkClient(async m => { if (m.endsWith('.set')) writes++; return raw }); await client.load()
  expect(renderToStaticMarkup(createElement(SuperagentControlPanel, { client, online: false }))).toContain('disabled=""')
  expect(writes).toBe(0)
})
