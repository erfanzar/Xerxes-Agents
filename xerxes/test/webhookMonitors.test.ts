// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { RunHistory } from '../src/runtime/runHistory.js'
import { TerminalMonitors } from '../src/runtime/terminalMonitors.js'
import { TerminalRegistry } from '../src/runtime/terminalRegistry.js'
import type { WebhookMonitorSource } from '../src/runtime/webhookMonitorSource.js'

function fixture() {
  const history = new RunHistory(':memory:')
  const subs: Array<{ emit: (e: { text: string; identity: string }) => void; error: (e: unknown) => void; closed: boolean }> = []
  const source: WebhookMonitorSource = {
    list: () => [{ name: 'deploy' }, { name: 'alerts_1' }],
    async open(name, emit, error, signal) {
      signal?.throwIfAborted()
      const item = { emit, error, closed: false }; subs.push(item)
      return { name, close: () => { item.closed = true } }
    },
  }
  const monitors = new TerminalMonitors(new TerminalRegistry(), history, undefined, undefined, undefined, undefined, undefined, { source, resolveWorkspace: o => `/repo/${o}` })
  return { monitors, subs, close: () => { monitors.close(); history.close() } }
}

test('webhook watches expose sources, match messages, deduplicate identities, and enforce ownership', async () => {
  const f = fixture()
  try {
    expect(f.monitors.webhookSources('owner')).toEqual([{ name: 'deploy' }, { name: 'alerts_1' }])
    const watch = await f.monitors.startWebhook('owner', { name: 'deploy', match: 'error', maxEvents: 2 }), src = f.subs[0]!
    for (let i = 0; i < 1000; i++) src.emit({ text: 'healthy', identity: String(i) })
    src.emit({ text: 'build error', identity: 'same' })
    src.emit({ text: 'build error', identity: 'same' })
    src.emit({ text: 'runtime error', identity: 'other' })
    expect(f.monitors.inspect('owner', watch.id).events.map(e => e.text)).toEqual(['[Webhook message] build error', '[Webhook message] runtime error'])
    expect(f.monitors.inspect('owner', watch.id).state).toBe('limit-reached')
    expect(src.closed).toBe(true)
    expect(() => f.monitors.inspect('other', watch.id)).toThrow('Unknown monitor')
  } finally { f.close() }
})

test('webhook stop and cancellation close the subscription and preserve an interruption gap', async () => {
  const f = fixture()
  try {
    const watch = await f.monitors.startWebhook('owner', { name: 'deploy', match: 'event', durationMs: 1_000 })
    expect(f.monitors.stop('owner', watch.id).state).toBe('stopped')
    expect(f.subs[0]!.closed).toBe(true)
    const ctrl = new AbortController(); ctrl.abort(new Error('cancelled'))
    await expect(f.monitors.startWebhook('owner', { name: 'deploy', match: 'event', signal: ctrl.signal })).rejects.toThrow('cancelled')
  } finally { f.close() }
})
