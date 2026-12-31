// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { FactoryQueue } from '../src/daemon/factoryQueue.js'

test('workspace queue is FIFO, cancelable, independent of other workspaces and supports a lower limit', async () => {
  const q = new FactoryQueue(), live = new AbortController(), cancelled = new AbortController()
  const events: number[] = []
  const first = await q.acquire('repo', 2, live.signal), second = await q.acquire('repo', 2, live.signal)
  const waiting = q.acquire('repo', 2, cancelled.signal)
  const next = q.acquire('repo', 1, live.signal).then(release => { events.push(1); return release })
  const last = q.acquire('repo', 1, live.signal).then(release => { events.push(2); return release })
  const other = await q.acquire('other', 1, live.signal)
  cancelled.abort(new Error('cancelled')); await expect(waiting).rejects.toThrow('cancelled')
  first(); first(); other(); await Promise.resolve(); expect(events).toEqual([])
  second(); const release = await next; expect(events).toEqual([1]); release(); (await last)()
  expect(events).toEqual([1, 2])
  await expect(q.acquire('repo', 1, cancelled.signal)).rejects.toThrow('cancelled')
})
