// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act } from 'react'
import { describe, expect, it, vi } from 'vitest'

import type { SessionActiveListResponse, SessionListResponse, SessionPeekResponse } from '../gatewayTypes.js'
import { SessionPicker, sessionRowAccent } from '../opentui/sessionPicker.js'
import { DEFAULT_THEME } from '../theme.js'
import {
  advanceTimers, expectFrame, makeDeferred, makeSessionActiveList, makeSessionPeek, makeSessionSavedList,
  pressEscape, pressKey, pressKeys, type RenderScreen, settle, typeText, withFakeTimers, withGateway,
} from './support/overlayRenderHarness.js'

const active = makeSessionActiveList()
const saved: SessionListResponse = {
  sessions: [
    { ...makeSessionSavedList().sessions![0]!, preview: 'first authored prompt must not become a title' },
    { agent_id: 'researcher', id: 'child-agent', kind: 'subagent', message_count: 7, parent_session_id: 'saved-main', preview: 'Policy review', started_at: Date.now() / 1000 - 60, status: 'completed', subagent_id: 'subagent-policy', title: 'Policy review' },
  ],
}
const peek = makeSessionPeek()

async function withPicker<T>(
  fn: (ctx: { actions: { activateLiveSession: ReturnType<typeof vi.fn>; resumeById: ReturnType<typeof vi.fn> }; onCancel: ReturnType<typeof vi.fn>; request: ReturnType<typeof vi.fn>; screen: RenderScreen }) => Promise<T>,
  opts: { activeResponse?: SessionActiveListResponse; currentSessionId?: string; height?: number; peekRequest?: (id: string) => Promise<SessionPeekResponse>; peekResponse?: SessionPeekResponse; savedResponse?: SessionListResponse; width?: number } = {},
): Promise<T> {
  const { activeResponse = active, currentSessionId = 'live-main', height = 20, peekRequest, peekResponse = peek, savedResponse = saved, width = 110 } = opts
  const request = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === 'session.active_list') return activeResponse
    if (method === 'session.list' && params?.kind === 'main') return savedResponse
    if (method === 'session.peek') { const id = String(params?.session_id ?? ''); return peekRequest ? peekRequest(id) : { ...peekResponse, session_id: id } }
    if (method === 'prompt.background') return { task_id: 'bg-new-task' }
    if (method === 'prompt.submit') return { ok: true }
    if (method === 'session.steer') return { ok: true, status: 'queued' }
    throw new Error(`unexpected request: ${method}`)
  })
  const actions = { activateLiveSession: vi.fn(), resumeById: vi.fn() }
  const onCancel = vi.fn()
  return withGateway(<SessionPicker actions={actions} currentSessionId={currentSessionId} onCancel={onCancel} t={DEFAULT_THEME} />, async ({ screen }) => {
    await settle(screen, 5)
    return fn({ actions, onCancel, request, screen })
  }, { height, request, width })
}

describe('OpenTUI Conversations drawer', () => {
  it('renders a borderless inline Conversations drawer with tabs, search, [CURRENT], columns, pagination, and Keyboard footer', () =>
    withPicker(async ({ request, screen }) => {
      expectFrame(screen, [
        'All   Active   Saved', '(tab to cycle)', 'Conversations', 'Type to search conversations...',
        '[CURRENT] Current implementation', 'Choose release target', 'Authentication audit', '12 msgs',
        '[1-3 of 3 items]', 'Keyboard:', '↑/↓ Navigate', '←/→ Page', 'enter Select',
      ], ['Policy review', '╭', '╰', '· idle'])
      expect(request).toHaveBeenCalledWith('session.list', { kind: 'main', limit: 0 })
    }, { height: 24, width: 120 }))

  it('cycles All, Active, and Saved tabs with Tab', () =>
    withPicker(async ({ screen }) => {
      expectFrame(screen, ['[1-3 of 3 items]'])
      await pressKey(screen, 'TAB')
      expectFrame(screen, ['Current implementation', 'Choose release target', '[1-2 of 2 items]'], ['Authentication audit'])
      await pressKey(screen, 'TAB')
      expectFrame(screen, ['Authentication audit', '[1-1 of 1 item]'], ['Current implementation'])
    }))

  it('filters conversations live with plain text and title:<query>, and Esc clears search before closing', () =>
    withPicker(async ({ onCancel, screen }) => {
      await typeText(screen, 'title:auth')
      expectFrame(screen, ['Search: title:auth', 'Authentication audit', '[1-1 of 1 item]'], ['Choose release target'])
      await pressEscape(screen)
      expect(onCancel).not.toHaveBeenCalled()
      expectFrame(screen, ['[1-3 of 3 items]'])
    }))

  it('pages through many conversations with Left/Right and keeps the active conversation selected', () => {
    const sessions = Array.from({ length: 40 }, (_, i) => ({ id: `task-${i}`, message_count: i + 1, status: 'working' as const, title: `Task number ${i}` }))
    return withPicker(async ({ actions, screen }) => {
      expectFrame(screen, ['[CURRENT] Task number 20', 'of 41 items]'])
      await pressKeys(screen, [{ arrow: 'left' }]); expectFrame(screen, [], ['[CURRENT] Task number 20'])
      await pressKeys(screen, [{ arrow: 'right' }]); expectFrame(screen, ['[CURRENT] Task number 20'])
      await pressKey(screen, 'RETURN'); expect(actions.activateLiveSession).toHaveBeenCalledWith('task-20')
    }, { activeResponse: { sessions }, currentSessionId: 'task-20', height: 22 })
  })

  it('retains the live list when only that poll fails', () =>
    withFakeTimers(() => withPicker(async ({ request, screen }) => {
      request.mockRejectedValueOnce(new Error('temporarily offline'))
      await advanceTimers(screen, 1_550)
      expectFrame(screen, ['list may be stale', 'Choose release target', 'Authentication audit'], ['No conversations yet'])
    }, { height: 24 })))

  it('attaches the highlighted live chat with Enter without cancelling it', () =>
    withPicker(async ({ actions, screen }) => {
      await pressKey(screen, 'RETURN')
      expect(actions.activateLiveSession).toHaveBeenCalledWith('live-main')
    }))

  it('dispatches a new independent background chat via Ctrl+N', () =>
    withPicker(async ({ actions, request, screen }) => {
      await pressKey(screen, 'n', { ctrl: true })
      expectFrame(screen, ['Dispatch a new independent background chat'])
      await pressKeys(screen, [{ type: 'audit the parser' }, 'RETURN']); await settle(screen, 5)
      expect(request).toHaveBeenCalledWith('prompt.background', { session_id: 'live-main', text: 'audit the parser' })
      expect(actions.activateLiveSession).not.toHaveBeenCalled()
      expectFrame(screen, ['dispatched bg-new-ta…'])
    }))

  it('peeks inline without attaching and steers a working chat from the preview', () =>
    withPicker(async ({ actions, request, screen }) => {
      await typeText(screen, ' '); await settle(screen, 4)
      expect(request).toHaveBeenCalledWith('session.peek', { session_id: 'live-main' })
      expectFrame(screen, ['assistant: I found one issue.', 'Still checking the final file'])
      expect(actions.activateLiveSession).not.toHaveBeenCalled()
      await pressKeys(screen, [{ type: 'also check cancellation' }, 'RETURN']); await settle(screen, 4)
      expect(request).toHaveBeenCalledWith('session.steer', { session_id: 'live-main', text: 'also check cancellation' })
    }, { activeResponse: { sessions: [active.sessions![0]!] } }))

  it('ignores a deferred peek after selection changes or the picker closes', async () => {
    const selectionPeek = makeDeferred<SessionPeekResponse>()
    await withPicker(async ({ screen }) => {
      await typeText(screen, ' '); await pressKeys(screen, [{ arrow: 'up' }])
      act(() => selectionPeek.resolve(peek)); await settle(screen, 5)
      expectFrame(screen, [], ['I found one issue.'])
    }, { peekRequest: () => selectionPeek.promise })

    const closePeek = makeDeferred<SessionPeekResponse>()
    await withPicker(async ({ onCancel, request, screen }) => {
      await typeText(screen, ' ')
      expect(request).toHaveBeenCalledWith('session.peek', { session_id: 'live-main' })
      await pressEscape(screen); expect(onCancel).toHaveBeenCalledTimes(1)
      act(() => closePeek.resolve(peek)); await settle(screen, 5)
      expectFrame(screen, [], ['I found one issue.'])
    }, { peekRequest: () => closePeek.promise })
  })

  it('only applies the latest deferred peek and retains one delayed across refresh', async () => {
    const [first, second] = [makeDeferred<SessionPeekResponse>(), makeDeferred<SessionPeekResponse>()]
    const requests = [first, second]
    await withPicker(async ({ screen }) => {
      await pressKeys(screen, [{ type: ' ' }, { type: ' ' }])
      act(() => second.resolve({ ...peek, messages: [{ role: 'assistant', text: 'new preview' }] })); await settle(screen, 4)
      act(() => first.resolve({ ...peek, messages: [{ role: 'assistant', text: 'stale preview' }] })); await settle(screen, 4)
      expectFrame(screen, ['new preview'], ['stale preview'])
    }, { peekRequest: () => requests.shift()!.promise })

    await withFakeTimers(async () => {
      const delayed = makeDeferred<SessionPeekResponse>()
      await withPicker(async ({ screen }) => {
        await typeText(screen, ' '); await advanceTimers(screen, 1_600)
        act(() => delayed.resolve(peek)); await settle(screen, 4)
        expectFrame(screen, ['I found one issue.'])
      }, { peekRequest: () => delayed.promise })
    })
  })

  it('invalidates a deferred peek when its selected session disappears on refresh', () =>
    withFakeTimers(async () => {
      const delayed = makeDeferred<SessionPeekResponse>()
      const changingActive: SessionActiveListResponse = { sessions: [{ ...active.sessions![0]! }] }
      await withPicker(async ({ screen }) => {
        await typeText(screen, ' '); changingActive.sessions = []
        await advanceTimers(screen, 1_600)
        act(() => delayed.resolve(peek)); await settle(screen, 4)
        expectFrame(screen, [], ['I found one issue.'])
      }, { activeResponse: changingActive, peekRequest: () => delayed.promise, savedResponse: { sessions: [] } })
    }))

  it('replies to an idle chat from peek using a targeted prompt submission', () =>
    withPicker(async ({ request, screen }) => {
      await typeText(screen, ' '); await settle(screen, 4)
      await pressKeys(screen, [{ type: 'continue' }, 'RETURN']); await settle(screen, 4)
      expect(request).toHaveBeenCalledWith('prompt.submit', { session_id: 'live-main', text: 'continue' })
    }, { activeResponse: { sessions: [{ ...active.sessions![0]!, status: 'idle' }] }, peekResponse: { ...peek, inflight: null, status: 'idle' } }))

  it('renders clean fallback titles for unnamed conversations without bare em-dash or dangling · idle', () => {
    const { activity: _omit, ...baseActive } = active.sessions![0]!
    return withPicker(async ({ screen }) => {
      expectFrame(screen, ['[CURRENT] Current conversation', 'Conversation saved-main'], ['—', '· idle', 'secret saved first prompt'])
    }, { activeResponse: { sessions: [{ ...baseActive, status: 'idle', title: '' }] }, savedResponse: { sessions: [{ ...saved.sessions![0]!, preview: 'secret saved first prompt', title: '' }] } })
  })

  it('excludes empty unstarted idle attached sessions while keeping active or populated [CURRENT] sessions', async () => {
    const now = Date.now() / 1000
    await withPicker(async ({ actions, screen }) => {
      expectFrame(screen, ['> Missing Web Search Tool Registration', '[1-1 of 1 item]'], ['Current conversation', '[CURRENT]'])
      await pressKey(screen, 'RETURN'); expect(actions.resumeById).toHaveBeenCalledWith('missing-web-search')
    }, {
      activeResponse: { sessions: [{ current: true, id: 'blank-startup', message_count: 0, model: 'claude-code/opus', status: 'idle', title: '' }] },
      currentSessionId: 'blank-startup',
      savedResponse: { sessions: [{ id: 'missing-web-search', kind: 'main', last_message_at: now - 60, message_count: 14, preview: 'Check web search registration', started_at: now - 3600, title: 'Missing Web Search Tool Registration' }] },
    })
    await withPicker(async ({ screen }) => {
      expectFrame(screen, ['[CURRENT] Current conversation', '[1-1 of 1 item]'])
    }, { activeResponse: { sessions: [{ current: true, id: 'working-now', message_count: 0, model: 'claude-code/opus', status: 'working', title: '' }] }, currentSessionId: 'working-now', savedResponse: { sessions: [] } })
  })

  it('stays usable in a narrow terminal without clipping Keyboard hints', () =>
    withPicker(async ({ screen }) => { expectFrame(screen, ['Conversations', 'Keyboard:', 'esc']) }, { height: 10, width: 40 }))

  it('reserves the accent helper for needs-input rows only', () => {
    expect(sessionRowAccent('needs-input', DEFAULT_THEME)).toBe(DEFAULT_THEME.color.accent)
    expect(sessionRowAccent('working', DEFAULT_THEME)).toBeUndefined()
    expect(sessionRowAccent('review', DEFAULT_THEME)).toBeUndefined()
  })

  it('starts a fresh detached chat with n from peek mode', () =>
    withPicker(async ({ request, screen }) => {
      await typeText(screen, ' '); await settle(screen, 4); expectFrame(screen, ['I found one issue.'])
      await typeText(screen, 'n'); expectFrame(screen, ['Dispatch a new independent background chat'], ['I found one issue.'])
      await pressKeys(screen, [{ type: 'fresh chat task' }, 'RETURN']); await settle(screen, 4)
      expect(request).toHaveBeenCalledWith('prompt.background', { session_id: 'live-main', text: 'fresh chat task' })
      expect(request).not.toHaveBeenCalledWith('session.steer', expect.anything())
    }, { activeResponse: { sessions: [active.sessions![0]!] } }))
})
