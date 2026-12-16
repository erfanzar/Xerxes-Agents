// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { SLICE_COMPOSER } from '../src/desktop/renderer/store.js'
import { defaultDesktopResponder, startDesktopStore } from './support/desktopHarness.js'

test('terminal compaction event releases the composer during the same active turn', async () => {
  const { bridge, store, dispose } = await startDesktopStore()
  try {
    bridge.push('turn_begin', { text: 'Original task' })
    bridge.push('status_update', { kind: 'compressing', text: 'Compacting…' })
    // Ordinary per-step telemetry does not establish that compaction ended.
    bridge.push('status_update', { context_tokens: 123 })
    expect(store.getSnapshot().compacting).toBe('Compacting…')
    bridge.push('status_update', { kind: 'compaction', text: 'Compaction ended.' })
    expect(store.getSnapshot().turnActive).toBe(true)
    expect(store.getSnapshot().compacting).toBeUndefined()
  } finally { dispose() }
})

test('turn boundaries release a compaction marker when the completion event was missed', async () => {
  const { bridge, store, dispose } = await startDesktopStore()
  try {
    bridge.push('status_update', { kind: 'compressing' })
    bridge.push('turn_begin', { text: 'Original task' }) // Turn start is turn_begin on the daemon wire.
    expect(store.getSnapshot().compacting).toBeUndefined()
    bridge.push('status_update', { kind: 'compressing' })
    bridge.push('turn_end', { stop_reason: 'cancelled' })
    expect(store.getSnapshot().compacting).toBeUndefined()
  } finally { dispose() }
})

test('composer subscribers see pending submission clear on a pre-start failure, and a delayed reply cannot re-lock a new turn', async () => {
  const { bridge, store, dispose } = await startDesktopStore()
  let resolve!: (reply: Record<string, unknown>) => void
  const rpc = new Promise<Record<string, unknown>>(r => { resolve = r })
  bridge.respondWith(method => method === 'turn.submit' ? rpc : defaultDesktopResponder(method))
  const observed: Array<boolean | undefined> = []
  const unsub = store.subscribeSlice(s => s.submissionPending, () => observed.push(store.getSnapshot().submissionPending), SLICE_COMPOSER)
  try {
    const first = store.submit('Preparing')
    expect(observed).toEqual([true])
    bridge.push('notification', { level: 'error', message: 'Turn preparation failed' })
    expect(store.getSnapshot().submissionPending).toBe(false)
    expect(observed).toEqual([true, false])
    const second = store.submit('Next turn')
    bridge.push('turn_begin', { text: 'Next turn' })
    expect(observed).toEqual([true, false, true, false])
    resolve({ ok: true })
    await Promise.all([first, second])
    expect(store.getSnapshot().submissionPending).toBe(false)
  } finally { resolve({ ok: true }); unsub(); dispose() }
})

test('Steer now waits for compaction, then cancels once and preserves queued follow-up attachments', async () => {
  const { bridge, store, dispose } = await startDesktopStore()
  const image = { id: 'fixture', mediaType: 'image/png', data: 'iVBORw0KGgo=', name: 'fixture.png' }
  let releaseCancel!: (reply: Record<string, unknown>) => void
  const cancel = new Promise<Record<string, unknown>>(r => { releaseCancel = r })
  bridge.respondWith((method, params) => {
    if (method === 'turn.cancel') return cancel
    if (method === 'turn.submit') bridge.push('turn_begin', { text: params.text })
    if (method === 'turn.steer') return { ok: true, disposition: 'queued_steer' }
    return defaultDesktopResponder(method)
  })
  const turnCalls = () => bridge.calls.filter(call => call.method.startsWith('turn.'))
  try {
    bridge.push('turn_begin', { text: 'Original task' })
    expect(await store.submit('Keep queued', undefined, [image])).toBe(true)
    expect(store.getSnapshot().queue.map(item => item.text)).toEqual(['Keep queued'])
    bridge.push('status_update', { kind: 'compressing' })
    expect(await store.steerNow('Interrupt with this', [image])).toBe(false)
    expect(turnCalls().map(call => call.method)).toEqual(['turn.steer'])
    bridge.push('status_update', { kind: 'compaction' })
    const handoff = store.steerNow('Interrupt with this', [image])
    expect(store.getSnapshot().steeringPending).toBe(true)
    expect(await store.steerNow('Do not interrupt twice')).toBe(false)
    bridge.push('turn_end', { stop_reason: 'cancelled' })
    releaseCancel({ ok: true })
    expect(await handoff).toBe(true)
    expect(store.getSnapshot().steeringPending).toBe(false)
    expect(turnCalls()).toMatchObject([
      { method: 'turn.steer', params: { content: 'Keep queued', images: [{ media_type: image.mediaType, data: image.data }] } },
      { method: 'turn.cancel', params: { drop_pending_steers: true } },
      { method: 'turn.submit', params: { text: 'Interrupt with this', images: [{ media_type: image.mediaType, data: image.data }] } },
      { method: 'turn.steer', params: { content: 'Keep queued', images: [{ media_type: image.mediaType, data: image.data }] } },
    ])
    expect(store.getSnapshot().queue.map(item => item.text)).toEqual(['Keep queued'])
  } finally { releaseCancel({ ok: true }); dispose() }
})
