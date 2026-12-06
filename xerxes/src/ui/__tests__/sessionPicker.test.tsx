// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */

import { testRender } from '@opentui/react/test-utils'
import { act } from 'react'
import { describe, expect, it, vi } from 'vitest'

import { GatewayProvider } from '../app/gatewayContext.js'
import type { GatewayServices } from '../app/interfaces.js'
import type { GatewayClient } from '../gatewayClient.js'
import type { SessionActiveListResponse, SessionListResponse, SessionPeekResponse } from '../gatewayTypes.js'
import { SessionPicker, sessionRowAccent } from '../opentui/sessionPicker.js'
import { DEFAULT_THEME } from '../theme.js'

const active: SessionActiveListResponse = {
  sessions: [
    {
      current: true,
      id: 'live-main',
      message_count: 4,
      model: 'provider/main-model',
      status: 'working',
      title: 'Current implementation'
    },
    {
      activity: 'waiting for your answer',
      id: 'needs-input',
      message_count: 2,
      model: 'provider/main-model',
      status: 'waiting',
      title: 'Choose release target'
    }
  ]
}

const saved: SessionListResponse = {
  sessions: [
    {
      id: 'saved-main',
      kind: 'main',
      last_message_at: Date.now() / 1000 - 120,
      message_count: 12,
      preview: 'first authored prompt must not become a title',
      started_at: Date.now() / 1000 - 86_400,
      title: 'Authentication audit'
    },
    {
      agent_id: 'researcher',
      id: 'child-agent',
      kind: 'subagent',
      message_count: 7,
      parent_session_id: 'saved-main',
      preview: 'Policy review',
      started_at: Date.now() / 1000 - 60,
      status: 'completed',
      subagent_id: 'subagent-policy',
      title: 'Policy review'
    }
  ]
}

const peek: SessionPeekResponse = {
  inflight: { assistant: 'Still checking the final file', streaming: true, user: 'Review the patch' },
  messages: [
    { role: 'user', text: 'Review the patch' },
    { role: 'assistant', text: 'I found one issue.' }
  ],
  session_id: 'live-main',
  status: 'working'
}

const deferred = <T,>() => {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise
    reject = rejectPromise
  })

  return { promise, reject, resolve }
}

const picker = async ({
  activeResponse = active,
  currentSessionId = 'live-main',
  height = 20,
  peekRequest,
  peekResponse = peek,
  savedResponse = saved,
  width = 110
}: {
  activeResponse?: SessionActiveListResponse
  currentSessionId?: string
  height?: number
  peekRequest?: (sessionId: string) => Promise<SessionPeekResponse>
  peekResponse?: SessionPeekResponse
  savedResponse?: SessionListResponse
  width?: number
} = {}) => {
  const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === 'session.active_list') return activeResponse
    if (method === 'session.list' && params?.kind === 'main') return savedResponse
    if (method === 'session.peek') {
      const sessionId = String(params?.session_id ?? '')

      return peekRequest ? peekRequest(sessionId) : { ...peekResponse, session_id: sessionId }
    }
    if (method === 'prompt.background') return { task_id: 'bg-new-task' }
    if (method === 'prompt.submit') return { ok: true }
    if (method === 'session.steer') return { ok: true, status: 'queued' }
    throw new Error(`unexpected request: ${method}`)
  })
  const actions = {
    activateLiveSession: vi.fn(),
    resumeById: vi.fn()
  }
  const onCancel = vi.fn()
  const services = {
    gw: { request } as unknown as GatewayClient,
    rpc: vi.fn()
  } as unknown as GatewayServices
  const setup = await testRender(
    <GatewayProvider value={services}>
      <SessionPicker actions={actions} currentSessionId={currentSessionId} onCancel={onCancel} t={DEFAULT_THEME} />
    </GatewayProvider>,
    { height, width }
  )

  await act(async () => {
    await Bun.sleep(0)
  })
  await setup.flush()

  return { actions, request, setup, onCancel }
}

describe('OpenTUI Conversations drawer', () => {
  it('renders a borderless inline Conversations drawer with tabs, search, [CURRENT], columns, pagination, and Keyboard footer', async () => {
    const { request, setup } = await picker({ height: 24, width: 120 })

    try {
      const frame = setup.captureCharFrame()

      expect(frame).toContain('All   Active   Saved')
      expect(frame).toContain('(tab to cycle)')
      expect(frame).toContain('Conversations')
      expect(frame).toContain('Type to search conversations...')
      expect(frame).toContain('[CURRENT] Current implementation')
      expect(frame).toContain('Choose release target')
      expect(frame).toContain('Authentication audit')
      expect(frame).not.toContain('Policy review')
      expect(frame).toContain('12 msgs')
      expect(frame).toContain('[1-3 of 3 items]')
      expect(frame).toContain('Keyboard:')
      expect(frame).toContain('↑/↓ Navigate')
      expect(frame).toContain('←/→ Page')
      expect(frame).toContain('enter Select')
      expect(frame).not.toContain('╭')
      expect(frame).not.toContain('╰')
      expect(frame).not.toContain('· idle')
      expect(request).toHaveBeenCalledWith('session.list', { kind: 'main', limit: 0 })
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('cycles All, Active, and Saved tabs with Tab', async () => {
    const { setup } = await picker()

    try {
      expect(setup.captureCharFrame()).toContain('[1-3 of 3 items]')

      act(() => setup.mockInput.pressTab())
      await setup.flush()
      const activeFrame = setup.captureCharFrame()
      expect(activeFrame).toContain('Current implementation')
      expect(activeFrame).toContain('Choose release target')
      expect(activeFrame).not.toContain('Authentication audit')
      expect(activeFrame).toContain('[1-2 of 2 items]')

      act(() => setup.mockInput.pressTab())
      await setup.flush()
      const savedFrame = setup.captureCharFrame()
      expect(savedFrame).toContain('Authentication audit')
      expect(savedFrame).not.toContain('Current implementation')
      expect(savedFrame).toContain('[1-1 of 1 item]')
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('filters conversations live with plain text and title:<query>, and Esc clears search before closing', async () => {
    const { onCancel, setup } = await picker()

    try {
      await act(async () => setup.mockInput.typeText('title:auth'))
      await setup.flush()
      const filtered = setup.captureCharFrame()
      expect(filtered).toContain('Search: title:auth')
      expect(filtered).toContain('Authentication audit')
      expect(filtered).not.toContain('Choose release target')
      expect(filtered).toContain('[1-1 of 1 item]')

      act(() => setup.mockInput.pressEscape())
      await act(async () => Bun.sleep(55))
      await setup.flush()
      expect(onCancel).not.toHaveBeenCalled()
      expect(setup.captureCharFrame()).toContain('[1-3 of 3 items]')
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('pages through many conversations with Left/Right and keeps the active conversation selected', async () => {
    const sessions = Array.from({ length: 40 }, (_, i) => ({
      id: `task-${i}`,
      message_count: i + 1,
      status: 'working' as const,
      title: `Task number ${i}`
    }))
    const { setup, actions } = await picker({ activeResponse: { sessions }, currentSessionId: 'task-20', height: 22 })

    try {
      expect(setup.captureCharFrame()).toContain('[CURRENT] Task number 20')
      expect(setup.captureCharFrame()).toContain('of 41 items]')

      act(() => setup.mockInput.pressArrow('left'))
      await setup.flush()
      expect(setup.captureCharFrame()).not.toContain('[CURRENT] Task number 20')

      act(() => setup.mockInput.pressArrow('right'))
      await setup.flush()
      expect(setup.captureCharFrame()).toContain('[CURRENT] Task number 20')

      act(() => setup.mockInput.pressEnter())
      expect(actions.activateLiveSession).toHaveBeenCalledWith('task-20')
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('retains the live list when only that poll fails', async () => {
    const { setup, request } = await picker({ height: 24 })
    try {
      request.mockRejectedValueOnce(new Error('temporarily offline'))
      await act(async () => {
        await Bun.sleep(1550)
      })
      await setup.flush()
      const frame = setup.captureCharFrame()
      expect(frame).toContain('list may be stale')
      expect(frame).toContain('Choose release target')
      expect(frame).toContain('Authentication audit')
      expect(frame).not.toContain('No conversations yet')
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('attaches the highlighted live chat with Enter without cancelling it', async () => {
    const { actions, setup } = await picker()

    try {
      act(() => setup.mockInput.pressEnter())
      await setup.flush()

      expect(actions.activateLiveSession).toHaveBeenCalledWith('live-main')
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('dispatches a new independent background chat via Ctrl+N', async () => {
    const { actions, request, setup } = await picker()

    try {
      act(() => setup.mockInput.pressKey('n', { ctrl: true }))
      await setup.flush()
      expect(setup.captureCharFrame()).toContain('Dispatch a new independent background chat')

      await act(async () => setup.mockInput.typeText('audit the parser'))
      act(() => setup.mockInput.pressEnter())
      await act(async () => Bun.sleep(0))
      await setup.flush()

      expect(request).toHaveBeenCalledWith('prompt.background', {
        session_id: 'live-main',
        text: 'audit the parser'
      })
      expect(actions.activateLiveSession).not.toHaveBeenCalled()
      expect(setup.captureCharFrame()).toContain('dispatched bg-new-ta…')
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('peeks inline without attaching and steers a working chat from the preview', async () => {
    const oneWorking: SessionActiveListResponse = { sessions: [active.sessions![0]!] }
    const { actions, request, setup } = await picker({ activeResponse: oneWorking })

    try {
      await act(async () => setup.mockInput.typeText(' '))
      await act(async () => Bun.sleep(0))
      await setup.flush()

      expect(request).toHaveBeenCalledWith('session.peek', { session_id: 'live-main' })
      expect(setup.captureCharFrame()).toContain('assistant: I found one issue.')
      expect(setup.captureCharFrame()).toContain('Still checking the final file')
      expect(actions.activateLiveSession).not.toHaveBeenCalled()

      await act(async () => setup.mockInput.typeText('also check cancellation'))
      act(() => setup.mockInput.pressEnter())
      await act(async () => Bun.sleep(0))

      expect(request).toHaveBeenCalledWith('session.steer', {
        session_id: 'live-main',
        text: 'also check cancellation'
      })
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('ignores a deferred peek after selection changes or the picker closes', async () => {
    const selectionPeek = deferred<SessionPeekResponse>()
    const selection = await picker({ peekRequest: () => selectionPeek.promise })

    try {
      await act(async () => selection.setup.mockInput.typeText(' '))
      await act(async () => selection.setup.mockInput.pressArrow('up'))
      await act(async () => {
        selectionPeek.resolve(peek)
        await Bun.sleep(0)
        await Bun.sleep(5)
      })
      await selection.setup.flush()

      expect(selection.setup.captureCharFrame()).not.toContain('I found one issue.')
    } finally {
      act(() => selection.setup.renderer.destroy())
    }

    const closePeek = deferred<SessionPeekResponse>()
    const closed = await picker({ peekRequest: () => closePeek.promise })

    try {
      await act(async () => closed.setup.mockInput.typeText(' '))
      await vi.waitFor(() => expect(closed.request).toHaveBeenCalledWith('session.peek', { session_id: 'live-main' }))
      await act(async () => closed.setup.mockInput.pressEscape())
      await vi.waitFor(() => expect(closed.onCancel).toHaveBeenCalledTimes(1))
      await act(async () => {
        closePeek.resolve(peek)
        await Bun.sleep(0)
        await Bun.sleep(5)
      })
      await closed.setup.flush()

      expect(closed.setup.captureCharFrame()).not.toContain('I found one issue.')
    } finally {
      act(() => closed.setup.renderer.destroy())
    }
  })

  it('only applies the latest deferred peek and retains one delayed across refresh', async () => {
    const first = deferred<SessionPeekResponse>()
    const second = deferred<SessionPeekResponse>()
    const requests = [first, second]
    const latest = await picker({ peekRequest: () => requests.shift()!.promise })

    try {
      await act(async () => latest.setup.mockInput.typeText(' '))
      await act(async () => latest.setup.mockInput.typeText(' '))
      await act(async () => {
        second.resolve({ ...peek, messages: [{ role: 'assistant', text: 'new preview' }] })
        await Bun.sleep(0)
      })
      await act(async () => {
        first.resolve({ ...peek, messages: [{ role: 'assistant', text: 'stale preview' }] })
        await Bun.sleep(0)
      })
      await latest.setup.flush()

      const frame = latest.setup.captureCharFrame()
      expect(frame).toContain('new preview')
      expect(frame).not.toContain('stale preview')
    } finally {
      act(() => latest.setup.renderer.destroy())
    }

    const delayed = deferred<SessionPeekResponse>()
    const refreshed = await picker({ peekRequest: () => delayed.promise })

    try {
      await act(async () => refreshed.setup.mockInput.typeText(' '))
      await act(async () => Bun.sleep(1_600))
      await act(async () => {
        delayed.resolve(peek)
        await Bun.sleep(0)
      })
      await refreshed.setup.flush()

      expect(refreshed.setup.captureCharFrame()).toContain('I found one issue.')
    } finally {
      act(() => refreshed.setup.renderer.destroy())
    }
  })

  it('invalidates a deferred peek when its selected session disappears on refresh', async () => {
    const delayed = deferred<SessionPeekResponse>()
    const changingActive: SessionActiveListResponse = {
      sessions: [{ ...active.sessions![0]! }]
    }
    const { setup } = await picker({
      activeResponse: changingActive,
      peekRequest: () => delayed.promise,
      savedResponse: { sessions: [] }
    })

    try {
      await act(async () => setup.mockInput.typeText(' '))
      changingActive.sessions = []
      await act(async () => Bun.sleep(1_600))
      await act(async () => {
        delayed.resolve(peek)
        await Bun.sleep(0)
      })
      await setup.flush()

      expect(setup.captureCharFrame()).not.toContain('I found one issue.')
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('replies to an idle chat from peek using a targeted prompt submission', async () => {
    const idle: SessionActiveListResponse = {
      sessions: [{ ...active.sessions![0]!, status: 'idle' }]
    }
    const { request, setup } = await picker({
      activeResponse: idle,
      peekResponse: { ...peek, inflight: null, status: 'idle' }
    })

    try {
      await act(async () => setup.mockInput.typeText(' '))
      await act(async () => Bun.sleep(0))
      await act(async () => setup.mockInput.typeText('continue'))
      act(() => setup.mockInput.pressEnter())
      await act(async () => Bun.sleep(0))

      expect(request).toHaveBeenCalledWith('prompt.submit', {
        session_id: 'live-main',
        text: 'continue'
      })
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('renders clean fallback titles for unnamed conversations without bare em-dash or dangling · idle', async () => {
    const { setup } = await picker({
      activeResponse: {
        sessions: [{ ...active.sessions![0]!, activity: undefined, status: 'idle', title: '' }]
      },
      savedResponse: {
        sessions: [{ ...saved.sessions![0]!, preview: 'secret saved first prompt', title: '' }]
      }
    })

    try {
      const frame = setup.captureCharFrame()
      expect(frame).toContain('[CURRENT] Current conversation')
      expect(frame).toContain('Conversation saved-main')
      expect(frame).not.toContain('—')
      expect(frame).not.toContain('· idle')
      expect(frame).not.toContain('secret saved first prompt')
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('excludes empty unstarted idle attached sessions while keeping active or populated [CURRENT] sessions', async () => {
    const { actions, setup } = await picker({
      activeResponse: {
        sessions: [
          {
            current: true,
            id: 'blank-startup',
            message_count: 0,
            model: 'claude-code/opus',
            status: 'idle',
            title: ''
          }
        ]
      },
      currentSessionId: 'blank-startup',
      savedResponse: {
        sessions: [
          {
            id: 'missing-web-search',
            kind: 'main',
            last_message_at: Date.now() / 1000 - 60,
            message_count: 14,
            preview: 'Check web search registration',
            started_at: Date.now() / 1000 - 3600,
            title: 'Missing Web Search Tool Registration'
          }
        ]
      }
    })

    try {
      const frame = setup.captureCharFrame()
      expect(frame).not.toContain('Current conversation')
      expect(frame).not.toContain('[CURRENT]')
      expect(frame).toContain('> Missing Web Search Tool Registration')
      expect(frame).toContain('[1-1 of 1 item]')

      act(() => setup.mockInput.pressEnter())
      expect(actions.resumeById).toHaveBeenCalledWith('missing-web-search')
    } finally {
      act(() => setup.renderer.destroy())
    }

    // Active/working or populated attached sessions still remain visible with [CURRENT].
    const populated = await picker({
      activeResponse: {
        sessions: [
          {
            current: true,
            id: 'working-now',
            message_count: 0,
            model: 'claude-code/opus',
            status: 'working',
            title: ''
          }
        ]
      },
      currentSessionId: 'working-now',
      savedResponse: { sessions: [] }
    })

    try {
      const frame = populated.setup.captureCharFrame()
      expect(frame).toContain('[CURRENT] Current conversation')
      expect(frame).toContain('[1-1 of 1 item]')
    } finally {
      act(() => populated.setup.renderer.destroy())
    }
  })

  it('stays usable in a narrow terminal without clipping Keyboard hints', async () => {
    const { setup } = await picker({ height: 10, width: 40 })

    try {
      const frame = setup.captureCharFrame()
      expect(frame).toContain('Conversations')
      expect(frame).toContain('Keyboard:')
      expect(frame).toContain('esc')
    } finally {
      act(() => setup.renderer.destroy())
    }
  })

  it('reserves the accent helper for needs-input rows only', () => {
    expect(sessionRowAccent('needs-input', DEFAULT_THEME)).toBe(DEFAULT_THEME.color.accent)
    expect(sessionRowAccent('working', DEFAULT_THEME)).toBeUndefined()
    expect(sessionRowAccent('review', DEFAULT_THEME)).toBeUndefined()
  })

  it('starts a fresh detached chat with n from peek mode', async () => {
    const oneWorking: SessionActiveListResponse = { sessions: [active.sessions![0]!] }
    const { request, setup } = await picker({ activeResponse: oneWorking })

    try {
      await act(async () => setup.mockInput.typeText(' '))
      await act(async () => Bun.sleep(0))
      await setup.flush()
      expect(setup.captureCharFrame()).toContain('I found one issue.')

      await act(async () => setup.mockInput.typeText('n'))
      await setup.flush()

      const frame = setup.captureCharFrame()
      expect(frame).not.toContain('I found one issue.')
      expect(frame).toContain('Dispatch a new independent background chat')

      await act(async () => setup.mockInput.typeText('fresh chat task'))
      act(() => setup.mockInput.pressEnter())
      await act(async () => Bun.sleep(0))

      expect(request).toHaveBeenCalledWith('prompt.background', {
        session_id: 'live-main',
        text: 'fresh chat task'
      })
      expect(request).not.toHaveBeenCalledWith('session.steer', expect.anything())
    } finally {
      act(() => setup.renderer.destroy())
    }
  })
})
