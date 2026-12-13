// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { testRender } from '@opentui/react/test-utils'
import { act, createElement } from 'react'
import { describe, expect, it } from 'vitest'
import { queuedMessage } from '../domain/queuedMessage.js'
import { useQueue } from '../hooks/useQueue.js'

type QueueApi = ReturnType<typeof useQueue>
async function withQueue(fn: (q: () => QueueApi, run: (op: (api: QueueApi) => void) => Promise<void>) => Promise<void>) {
  let queue: QueueApi | undefined
  const Probe = () => { queue = useQueue(); return null }
  const setup = await testRender(createElement(Probe), { height: 6, width: 40 })
  try {
    await setup.flush()
    if (!queue) throw new Error('queue hook did not mount')
    await fn(() => queue!, async op => { act(() => op(queue!)); await setup.flush() })
  } finally { act(() => setup.renderer.destroy()) }
}

describe('live-session composer queues', () => {
  it('keeps image ownership through queue editing and switching sessions', () => withQueue(async (q, run) => {
    const images = [{ data: 'aA==', mediaType: 'image/png', name: 'shot.png', path: '/tmp/shot.png', size: 1 }]
    await run(api => { api.activateSessionQueue('a'); api.enqueue('see') })
    q().queueRef.current[0]!.images = images
    await run(api => { api.replaceQ(0, 'inspect this'); api.activateSessionQueue('b') })
    expect(q().queueRef.current).toEqual([])
    await run(api => api.activateSessionQueue('a'))
    expect(q().queuedDisplay).toEqual(['inspect this · 1 image(s)'])
    let dequeued: ReturnType<QueueApi['dequeue']>
    await run(api => { dequeued = api.dequeue() })
    expect(dequeued).toMatchObject({ submitText: 'inspect this', images })
  }))
  it('keeps queued follow-ups with their owning session and restores them on return', () => withQueue(async (q, run) => {
    await run(api => { api.enqueue('startup follow-up'); api.activateSessionQueue('session-a'); api.enqueue('only for A') })
    expect(q().queuedDisplay).toEqual(['startup follow-up', 'only for A'])
    await run(api => api.activateSessionQueue('session-b'))
    expect(q().queuedDisplay).toEqual([])
    await run(api => { api.enqueue('only for B'); api.activateSessionQueue('session-a') })
    expect(q().queuedDisplay).toEqual(['startup follow-up', 'only for A'])
    await run(api => api.activateSessionQueue('session-b'))
    expect(q().queuedDisplay).toEqual(['only for B'])
  }))
  it('moves a prompt typed during a session switch into the session being opened', () => withQueue(async (q, run) => {
    await run(api => { api.activateSessionQueue('old'); api.enqueue('follow-up for old'); api.holdForSwitch(queuedMessage('typed while switching')); api.activateSessionQueue('new') })
    expect(q().queuedDisplay).toEqual(['typed while switching'])
    await run(api => api.activateSessionQueue('old'))
    expect(q().queuedDisplay).toEqual(['follow-up for old'])
  }))
  it('keeps a prompt held by a failed switch with the session the user stayed in', () => withQueue(async (q, run) => {
    await run(api => { api.activateSessionQueue('old'); api.holdForSwitch(queuedMessage('typed while a failed switch ran')); api.releaseSwitchHold(); api.activateSessionQueue('later') })
    expect(q().queuedDisplay).toEqual([])
    await run(api => api.activateSessionQueue('old'))
    expect(q().queuedDisplay).toEqual(['typed while a failed switch ran'])
  }))
})
