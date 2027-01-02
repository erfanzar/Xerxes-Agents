// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, it } from 'vitest'

import { createSuperagentControlClient } from '../../client/superagentControl.js'
import { LimitSheet, SafetyPanel, limitText, withLimit } from '../components/Safety.js'
import { liveState } from './helpers.js'
import { plainHtml as plain, render, renderEl } from './renderHelpers.js'

const SAFETY = '>Safety and daily limits</span>'
const RAW = { control: { revision: 1, paused: false, killed: false, limits: { actions: 0, wakes: 5 } }, usage: { actions: 0, wakes: 1, modelCalls: 2, tokens: null, usd: 0.5 } }
const panel = async (control: Partial<typeof RAW.control> = {}, online = true): Promise<string> => {
  const client = createSuperagentControlClient({ allowed: () => true, request: async () => ({ ...RAW, control: { ...RAW.control, ...control } }) })
  await client.load()
  return plain(renderEl(<SafetyPanel client={client} online={online} />))
}

it('the phone offers Safety only to the Hub owner', () => {
  const initial = liveState()
  const guest = { ...initial, autopilot: { ...initial.autopilot, canEdit: false }, watch: { ...initial.watch, canEdit: false } }
  expect(render({ ...initial, autopilot: { ...initial.autopilot, canEdit: true } }, '/you')).toContain(SAFETY)
  expect(render(guest, '/you')).not.toContain(SAFETY)
  expect(render(guest, '/safety')).toContain('Only the Hub owner can change these.')
})
it('emergency Safety stays available when the supervisor thread is unavailable', () => {
  const initial = liveState()
  expect(render({ ...initial, autopilot: { ...initial.autopilot, canEdit: true }, supervisor: { ...initial.supervisor, phase: 'error' as const, error: 'thread unavailable' } }, '/you')).toContain(SAFETY)
})
it('the phone copy never claims Xerxes decides human permissions', () => {
  const html = render(liveState(), '/autopilot')
  expect(html).toContain('Permission requests. Only people decide them'); expect(html).not.toContain('decides permission requests')
})
it('names the state and offers the one action that applies, with nothing red at rest', async () => {
  const running = await panel()
  for (const s of ['Xerxes is running', '>Pause<', 'Stop all Xerxes work']) expect(running).toContain(s)
  for (const s of ['>Resume<', 'btn-danger', 'Kill', 'dmission']) expect(running).not.toContain(s)
  const paused = await panel({ paused: true }); expect(paused).toContain('Xerxes is paused'); expect(paused).toContain('>Resume<'); expect(paused).not.toContain('>Pause<')
  const stopped = await panel({ killed: true }); expect(stopped).toContain('Xerxes is stopped'); expect(stopped).toContain('>Resume<'); expect(stopped).not.toContain('Stop all Xerxes work')
})
it('says when only one part of Xerxes is paused, and offers both ways out', async () => {
  for (const [paused, text] of [[true, 'can still start work'], [false, 'on the Hub are paused']] as const) {
    const client = createSuperagentControlClient({ allowed: () => true, request: async () => ({ ...RAW, control: { ...RAW.control, paused }, partial: true }) })
    await client.load()
    const html = plain(renderEl(<SafetyPanel client={client} online />))
    for (const s of ['Xerxes is partly paused', text, '>Pause both<', '>Resume both<']) expect(html).toContain(s)
  }
})
it('disables every change while offline', async () => {
  const html = await panel({}, false)
  expect(html).toContain('Reconnect to change these.'); expect(html).not.toMatch(/<button(?![^>]*disabled)/)
})
it('tells zero, no limit and unknown use apart', () => {
  const data = { usage: RAW.usage, limits: RAW.control.limits }
  expect((['actions', 'wakes', 'modelCalls', 'tokens', 'usd'] as const).map(m => limitText(m, data)))
    .toEqual(['0 used today, blocked', '1 used today, limit 5', '2 used today, no limit', 'Use today unknown, no limit', '$0.50 used today, no limit'])
})
it('changes one limit, keeps the others, and refuses a bad value', () => {
  expect(withLimit({ actions: 0, wakes: 5 }, 'wakes', '9')).toEqual({ actions: 0, wakes: 9 })
  expect(withLimit({ actions: 0, wakes: 5 }, 'wakes', ' ')).toEqual({ actions: 0 })
  for (const bad of ['-1', '1.5', 'x']) expect(() => withLimit({}, 'actions', bad)).toThrow()
  expect(withLimit({}, 'usd', '1.5')).toEqual({ usd: 1.5 })
  const html = renderEl(<LimitSheet metric="usd" data={{ revision: 1, paused: false, killed: false, limits: { usd: 2 }, usage: RAW.usage }} busy={false} onSave={() => undefined} onClose={() => undefined} />)
  expect(html).toContain('value="2"'); expect(html).toContain('the last call can go over it'); expect(html).toContain('refuses work when it does not know the price')
})
