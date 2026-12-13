// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, it } from 'vitest'

import { settle } from './fakes.js'
import { createLiveMobileHarness } from './support/mobileHarness.js'

it('loads owner authority and controls even when opening the conversational thread fails', async () => {
  const reply = { control: { revision: 1, paused: false, killed: false, limits: {} }, usage: { actions: 0, wakes: 0, modelCalls: 0, tokens: null, usd: null } }
  const h = await createLiveMobileHarness(hub => {
    hub.handlers.set('supervisor.thread.open', () => ({ __error: { code: 'unavailable', message: 'thread unavailable' } }))
    hub.handlers.set('supervisor.autopilot.get', () => ({ can_edit: true, workspaces: [] }))
    hub.handlers.set('supervisor.watch.list', () => ({ can_edit: true, watches: [] }))
    hub.handlers.set('supervisor.control.get', () => reply)
    hub.handlers.set('supervisor.control.set', () => ({ ...reply, control: { ...reply.control, revision: 2, paused: true } }))
  }, { start: true })
  try {
    await h.controller.supervisorOpen(); await settle()
    expect([h.store.getSnapshot().supervisor.phase, h.store.getSnapshot().autopilot.canEdit]).toEqual(['error', true])
    await h.controller.superagentControl.load()
    expect(await h.controller.superagentControl.save({ paused: true })).toBe(true)
    expect(h.hub.all('supervisor.control.set')[0]?.params).toEqual({ revision: 1, paused: true })
    h.controller.dispose(); await h.controller.superagentControl.load(); expect(h.hub.all('supervisor.control.get')).toHaveLength(1)
  } finally { h.controller.dispose() }
})
