// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { act, useRef } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { createSlashHandler } from '../app/createSlashHandler.js'
import type { ComposerActions, ComposerRefs, ComposerState } from '../app/interfaces.js'
import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { ACP_SUBCOMMANDS } from '../app/slash/commands/acp.js'
import { findSlashCommand } from '../app/slash/registry.js'
import { turnController } from '../app/turnController.js'
import { getTurnState } from '../app/turnStore.js'
import { getUiState, patchUiState, resetUiState } from '../app/uiStore.js'
import { useSubmission } from '../app/useSubmission.js'
import type { QueuedMessage } from '../domain/queuedMessage.js'
import { adaptDaemonEvent, sessionInfoFromInit } from '../gatewayAdapter.js'
import { GatewayClient } from '../gatewayClient.js'
import type { GatewayEvent } from '../gatewayTypes.js'
import { completionRequestForInput, tuiSlashCompletions } from '../hooks/useCompletion.js'
import { PromptZone } from '../opentui/appLayout.js'
import type { Msg } from '../types.js'
import { expectFrame, makeAcpFixtures, pressKey, renderWithGateway, settle, withScreen } from './support/overlayRenderHarness.js'

const { binding: makeAntigravityBinding, eventHandler: buildEventHandlerHarness } = makeAcpFixtures()
const fnProxy = (over: Record<string, unknown> = {}) => new Proxy(over, { get: (t, k) => (k in t ? t[k as string] : (t[k as string] = vi.fn())) })

async function mountSubmission(request: ReturnType<typeof vi.fn>) {
  const sys = vi.fn(), messages: Msg[] = [], queueRef = { current: [] as QueuedMessage[] }
  const composerActions = fnProxy({
    enqueue: vi.fn((submitText: string, displayText?: string) => queueRef.current.push({ displayText: displayText ?? submitText, submissionId: `sub-${queueRef.current.length + 1}`, submitText })),
    openEditor: vi.fn(async () => {})
  }) as unknown as ComposerActions
  const composerState: ComposerState = { compIdx: 0, compReplace: 0, completions: [], historyIdx: null, input: '', inputBuf: [], pasteSnips: [], queueEditIdx: null, queuedDisplay: [] }
  let submission!: ReturnType<typeof useSubmission>
  function Harness() {
    const composerRefs: ComposerRefs = { historyDraftRef: useRef(''), historyRef: useRef<string[]>([]), queueEditRef: useRef<null | number>(null), queueRef, submitRef: useRef(() => {}) }
    submission = useSubmission({
      appendMessage: m => messages.push(m), composerActions, composerRefs, composerState,
      gw: { request } as unknown as GatewayClient, maybeGoodVibes: vi.fn(),
      removeMessage: m => { const i = messages.indexOf(m); if (i >= 0) messages.splice(i, 1) },
      setLastUserMsg: vi.fn(), slashRef: useRef(() => false), submitRef: useRef(() => {}), sys
    })
    return null
  }
  const rendered = await renderWithGateway(<Harness />, { height: 10, width: 40 })
  return { messages, rendered, submission, sys }
}

const makeSlashContext = (request: ReturnType<typeof vi.fn>) => {
  const sys: string[] = [], page: Array<{ text: string; title?: string }> = [], send: string[] = []
  const resetVisibleHistory = vi.fn(), setHistoryItems = vi.fn()
  return {
    context: {
      composer: fnProxy({ hasSelection: false, queueRef: { current: [] }, selection: fnProxy() }),
      gateway: { gw: { request }, rpc: request },
      local: fnProxy({ catalog: null, getHistoryItems: vi.fn(() => []), getLastUserMsg: vi.fn(() => '') }),
      session: fnProxy({ resetVisibleHistory }),
      slashFlightRef: { current: 0 },
      transcript: fnProxy({ page: (text: string, title?: string) => page.push({ text, ...(title ? { title } : {}) }), send: (text: string) => send.push(text), setHistoryItems, sys: (text: string) => sys.push(text), trimLastExchange: vi.fn((items: Msg[]) => items) }),
      voice: fnProxy()
    } as never,
    page, resetVisibleHistory, send, setHistoryItems, sys
  }
}

const feed = (handler: (ev: GatewayEvent) => void, kind: string, payload: Record<string, unknown>, extra?: Record<string, unknown>) => {
  for (const ev of adaptDaemonEvent(kind, payload)) handler({ ...ev, ...extra } as GatewayEvent)
}

afterEach(() => { turnController.fullReset(); resetOverlayState(); resetUiState(); vi.restoreAllMocks() })

describe('TUI !cmd shell follow-up guard on Antigravity ACP', () => {
  it('runs !cmd locally and displays output without submitting synthetic prompt.submit when Antigravity ACP is active', async () => {
    const request = vi.fn(async (m: string) => m === 'shell.exec' ? { code: 0, stdout: 'README.md\nsrc', stderr: '' } : { ok: true })
    patchUiState({ acpBinding: makeAntigravityBinding(), busy: false, sid: 'session-a' })
    const fixture = await mountSubmission(request)
    try {
      await act(async () => { fixture.submission.dispatchSubmission('!ls'); await Promise.resolve() })
      await settle(fixture.rendered.screen)
      expect(request).toHaveBeenCalledTimes(1)
      expect(request).toHaveBeenCalledWith('shell.exec', { command: 'ls' })
      expect(request).not.toHaveBeenCalledWith('prompt.submit', expect.anything())
      expect(fixture.messages).toContainEqual({ role: 'user', text: '!ls' })
      expect(fixture.sys).toHaveBeenCalledWith('README.md\nsrc')
      expect(getUiState()).toMatchObject({ busy: false, status: 'ready' })
    } finally { fixture.rendered.destroy() }
  })

  it('keeps existing !cmd follow-up behavior on native Xerxes sessions', async () => {
    const request = vi.fn(async (m: string) => m === 'shell.exec' ? { code: 0, stdout: 'README.md', stderr: '' } : { ok: true })
    patchUiState({ acpBinding: null, busy: false, sid: 'session-a' })
    const fixture = await mountSubmission(request)
    try {
      await act(async () => { fixture.submission.dispatchSubmission('!ls'); await Promise.resolve() })
      await settle(fixture.rendered.screen)
      expect(request).toHaveBeenCalledTimes(2)
      expect(request).toHaveBeenLastCalledWith('prompt.submit', expect.objectContaining({ session_id: 'session-a', text: expect.stringContaining('stdout:\nREADME.md') }))
      expect(getUiState().busy).toBe(true)
    } finally { fixture.rendered.destroy() }
  })
})

describe('TUI multi-question, multi_select, and URL elicitation clarify flow', () => {
  it('preserves all questions 1..N, multi_select, URL mode, and question_resolved in gatewayAdapter + event handler', () => {
    const { appended, handler } = buildEventHandlerHarness()
    feed(handler, 'question_request', {
      id: 'elicit-req-1', session_id: 'session-a',
      questions: [
        { id: 'env', question: 'Target environment?', options: ['staging', 'prod'], allow_free_form: false },
        { id: 'features', question: 'Enable modules', options: ['auth', 'metrics', 'tracing'], multi_select: true, allow_free_form: false }
      ]
    })
    expect(getOverlayState().clarify).toMatchObject({
      requestId: 'elicit-req-1:env', question: 'Target environment?',
      questions: [
        { id: 'env', question: 'Target environment?', choices: ['staging', 'prod'], allowFreeform: false },
        { id: 'features', question: 'Enable modules', choices: ['auth', 'metrics', 'tracing'], multiSelect: true, allowFreeform: false }
      ]
    })
    feed(handler, 'question_request', {
      id: 'url-req-1', session_id: 'session-a', mode: 'url', url: 'https://example.com/oauth/device?code=WXYZ',
      elicitation_id: 'elicit-42', message: 'Authorize your account in the browser',
      questions: [{ id: 'url_consent', question: 'Authorize your account in the browser', options: ['Open link & continue', 'Decline'], allow_free_form: false }]
    })
    expect(getOverlayState().clarify).toMatchObject({
      mode: 'url', url: 'https://example.com/oauth/device?code=WXYZ', elicitationId: 'elicit-42',
      message: 'Authorize your account in the browser', choices: ['Open link & continue', 'Decline'], allowFreeform: false
    })
    feed(handler, 'question_resolved', { id: 'url-req-1', elicitation_id: 'elicit-42', reason: 'complete' })
    expect(getOverlayState().clarify).toBeNull()
    expect(getUiState().status).toBe('running…')
    expect(appended).toContainEqual({ role: 'system', text: 'External elicitation completed.' })
  })

  it('steps through multi-question forms with multi_select toggles in PromptZone and submits { [q.id]: answer }', async () => {
    const answerClarify = vi.fn()
    act(() => patchOverlayState({
      clarify: {
        allowFreeform: false, choices: ['staging', 'prod'], question: 'Target environment?', questionId: 'env',
        questions: [
          { id: 'env', question: 'Target environment?', choices: ['staging', 'prod'], allowFreeform: false },
          { id: 'features', question: 'Select modules', choices: ['auth', 'metrics', 'tracing'], multiSelect: true, allowFreeform: false }
        ],
        requestId: 'elicit-req-1:env', source: 'agent'
      }
    }))
    await withScreen(<PromptZone actions={{ answerClarify } as never} />, async ({ screen }) => {
      expectFrame(screen, ['Question 1 of 2', 'Target environment?'], ['Other (type your answer)'])
      await pressKey(screen, '2')
      expect(answerClarify).not.toHaveBeenCalled()
      expectFrame(screen, ['Question 2 of 2', 'Select modules', '[ ] auth'])
      await pressKey(screen, '1')
      expectFrame(screen, ['[x] auth'])
      await pressKey(screen, '3')
      expectFrame(screen, ['[x] tracing'])
      await pressKey(screen, 'RETURN')
      expect(answerClarify).toHaveBeenCalledTimes(1)
      expect(answerClarify).toHaveBeenCalledWith({ env: 'prod', features: ['auth', 'tracing'] })
    }, { height: 24, width: 90 })
  })

  it('renders URL elicitation visibly with Accept/Continue vs Decline options in PromptZone', async () => {
    const answerClarify = vi.fn()
    act(() => patchOverlayState({
      clarify: {
        allowFreeform: false, choices: ['Open link & continue', 'Decline'], elicitationId: 'elicit-9',
        message: 'Complete OAuth device flow', mode: 'url', question: 'Complete OAuth device flow',
        questionId: 'url_consent', requestId: 'url-req-9:url_consent', source: 'agent',
        url: 'https://accounts.example.com/device?code=1234-ABCD'
      }
    }))
    await withScreen(<PromptZone actions={{ answerClarify } as never} />, async ({ screen }) => {
      expectFrame(screen, ['Complete OAuth device flow', 'URL: https://accounts.example.com/device?code=1234-ABCD', 'Open link & continue', 'Decline'], ['Other (type your answer)'])
      await pressKey(screen, '2')
      expect(answerClarify).toHaveBeenCalledWith('Decline')
    }, { height: 24, width: 96 })
  })

  it('sends multi-question answers map and multi_select string[] arrays via GatewayClient clarify.respond', async () => {
    const client = new GatewayClient({ projectDir: process.cwd(), sessionKey: 'tui:test' })
    const calls: Array<{ method: string; params: Record<string, unknown> }> = []
    ;(client as unknown as { rawRequest: (m: string, p?: Record<string, unknown>) => Promise<unknown> }).rawRequest = async (method, params = {}) => { calls.push({ method, params }); return { ok: true } }
    await client.request('clarify.respond', { request_id: 'elicit-req-1:env', answers: { env: 'prod', features: ['auth', 'tracing'] } })
    await client.request('clarify.respond', { request_id: 'single-multi:mods', answer: ['lint', 'test'] })
    expect(calls).toEqual([
      { method: 'question_response', params: { request_id: 'elicit-req-1', answers: { env: 'prod', features: ['auth', 'tracing'] } } },
      { method: 'question_response', params: { request_id: 'single-multi', answers: { mods: ['lint', 'test'] } } }
    ])
  })
})

describe('TUI ACP gateway client, events, tool updates, and granular approval overlay', () => {
  it('supports boolean configOptions, acpAuthenticate, acpSessions, acpFork, and exact option_id permission responses', async () => {
    const client = new GatewayClient({ projectDir: process.cwd(), sessionKey: 'tui:acp' })
    const calls: Array<{ method: string; params: Record<string, unknown> }> = []
    const internals = client as unknown as { rememberSessionKey: (id: string, key: string) => void; rawRequest: (m: string, p?: Record<string, unknown>) => Promise<Record<string, unknown>> }
    internals.rememberSessionKey('s1', 'daemon:s1')
    internals.rawRequest = async (method, params = {}) => {
      calls.push({ method, params })
      if (method === 'acp.set_config_option') return { ok: true, binding: makeAntigravityBinding() }
      if (method === 'acp.authenticate') return { ok: true, mode: 'terminal', command: 'agy', args: ['acp', '--login'], env: { AGY_AUTH: '1' }, label: 'Antigravity Login' }
      if (method === 'acp.sessions') return { ok: true, sessions: [{ session_id: 'ext-1', cwd: '/repo', title: 'Audit' }], next_cursor: 'cursor-2' }
      if (method === 'acp.fork') return { ok: true, binding: makeAntigravityBinding({ external_session_id: 'ext-fork-1' }) }
      return { ok: true }
    }
    expect((await client.acpSetConfigOption('auto_save', true)).ok).toBe(true)
    expect(calls[0]).toEqual({ method: 'acp.set_config_option', params: { session_key: 'tui:acp', config_id: 'auto_save', value: true, type: 'boolean' } })
    await client.acpSetConfigOption({ session_id: 's1', config_id: 'model', value: 'gemini-3-flash' })
    expect(calls[1]).toEqual({ method: 'acp.set_config_option', params: { session_id: 's1', session_key: 'daemon:s1', config_id: 'model', value: 'gemini-3-flash' } })
    expect(await client.acpAuthenticate('oauth-personal', 'antigravity')).toEqual({ ok: true, mode: 'terminal', command: 'agy', args: ['acp', '--login'], env: { AGY_AUTH: '1' }, label: 'Antigravity Login' })
    expect(calls[2]).toEqual({ method: 'acp.authenticate', params: { session_key: 'tui:acp', method_id: 'oauth-personal', agent_id: 'antigravity' } })
    expect(await client.acpSessions({ session_id: 's1', cwd: '/repo', cursor: 'cursor-1' })).toEqual({ ok: true, sessions: [{ session_id: 'ext-1', cwd: '/repo', title: 'Audit' }], next_cursor: 'cursor-2' })
    const forkRes = await client.acpFork({ session_id: 's1', cwd: '/repo' })
    expect(forkRes.ok).toBe(true)
    expect(forkRes.binding?.external_session_id).toBe('ext-fork-1')
    await client.respondToPermission('perm-77', 'allow_always', 'opt-allow-repo', 's1')
    expect(calls.at(-1)).toEqual({ method: 'permission_response', params: { request_id: 'perm-77', response: 'always', option_id: 'opt-allow-repo' } })
  })

  it('persists acp_status bindings in uiStore and applies live tool_update events to active running tools', () => {
    const { handler } = buildEventHandlerHarness()
    patchUiState({ sid: 'session-a' })
    const binding = makeAntigravityBinding()
    feed(handler, 'acp_status', { session_id: 'session-a', binding }, { session_id: 'session-a' })
    expect(getUiState().acpBinding).toEqual(binding)
    expect(getUiState().acpBinding?.capabilities?.session.fork).toBe(true)
    expect(getUiState().acpBinding?.config_options?.[0]?.current_value).toBe(true)
    feed(handler, 'acp_status', { session_id: 'session-other', binding: null }, { session_id: 'session-other' })
    expect(getUiState().acpBinding?.provider).toBe('antigravity')
    expect(sessionInfoFromInit({ model: 'fallback', acp_binding: binding }).acp_binding?.provider).toBe('antigravity')
    turnController.startMessage()
    feed(handler, 'tool_call', { id: 'tc-1', name: 'edit_file', arguments: '{}' })
    feed(handler, 'tool_update', {
      tool_call_id: 'tc-1', name: 'edit_file', title: 'Editing src/app.ts', status: 'in_progress',
      inputs: { path: 'src/app.ts' }, output: 'patching hunk 1',
      diff: { path: 'src/app.ts', old_text: 'const a = 1', new_text: 'const a = 2' },
      diffs: [{ path: 'src/app.ts', old_text: 'const a = 1', new_text: 'const a = 2' }, { path: 'src/util.ts', old_text: 'old', new_text: 'new' }],
      locations: [{ path: 'src/app.ts', line: 12 }]
    })
    const activeTool = getTurnState().tools.find(t => t.id === 'tc-1')
    expect(activeTool).toMatchObject({ id: 'tc-1', name: 'edit_file', title: 'Editing src/app.ts', context: 'Editing src/app.ts', status: 'in_progress', inputs: { path: 'src/app.ts' }, output: 'patching hunk 1', diff: { path: 'src/app.ts', old_text: 'const a = 1', new_text: 'const a = 2' }, locations: [{ path: 'src/app.ts', line: 12 }] })
    expect(activeTool?.diffs).toHaveLength(2)
    expect(getTurnState().toolRecords['tc-1']).toMatchObject({ name: 'edit_file', result: 'patching hunk 1' })
  })

  it('preserves approval_request options, diffs, and locations and dispatches exact option_id from PromptZone', async () => {
    const { handler } = buildEventHandlerHarness()
    feed(handler, 'approval_request', {
      id: 'perm-99', action: 'write_file', description: 'Edit two TypeScript files', cwd: '/repo', allow_permanent: true,
      diff: { path: 'src/a.ts', old_text: 'oldLine()', new_text: 'newLine()' },
      diffs: [{ path: 'src/a.ts', old_text: 'oldLine()', new_text: 'newLine()' }, { path: 'src/b.ts', old_text: 'foo', new_text: 'bar' }],
      locations: [{ path: 'src/a.ts', line: 42 }],
      options: [
        { option_id: 'opt-once', name: 'Allow once', kind: 'allow_once' },
        { option_id: 'opt-file', name: 'Allow for this file', kind: 'allow_always' },
        { option_id: 'opt-repo', name: 'Allow for this repo', kind: 'allow_always' },
        { option_id: 'opt-reject-always', name: 'Always reject', kind: 'reject_always' }
      ]
    })
    expect(getOverlayState().approval).toMatchObject({ requestId: 'perm-99', command: 'write_file', cwd: '/repo', locations: [{ path: 'src/a.ts', line: 42 }] })
    expect(getOverlayState().approval?.options).toHaveLength(4)
    expect(getOverlayState().approval?.diffs).toHaveLength(2)
    const answerApproval = vi.fn()
    await withScreen(<PromptZone actions={{ answerApproval } as never} />, async ({ screen }) => {
      expectFrame(screen, ['DIFF PREVIEW (2 files)', 'src/a.ts', '- oldLine()', '+ newLine()', '1. Allow once', '2. Allow for this file', '3. Allow for this repo', '4. Always reject'])
      await pressKey(screen, '3')
      expect(answerApproval).toHaveBeenLastCalledWith('always', 'opt-repo')
      await pressKey(screen, '4')
      expect(answerApproval).toHaveBeenLastCalledWith('deny', 'opt-reject-always')
    }, { height: 40, width: 96 })
  })
})

describe('TUI /acp slash command registration, completions, and help', () => {
  it('registers /acp in the slash registry and exposes all daemon subcommand completions', () => {
    const cmd = findSlashCommand('acp')
    expect(cmd).toBeDefined()
    expect(cmd?.group).toBe('config')
    expect(tuiSlashCompletions('/ac', null)).toContainEqual(expect.objectContaining({ display: 'acp', text: '/acp' }))
    expect(completionRequestForInput('/acp ')).toEqual({ method: 'complete.slash', params: { text: '/acp ' }, replaceFrom: 1 })
    const expectedSubcommands = ['status', 'list', 'use', 'connect', 'disconnect', 'model', 'mode', 'config', 'catalog', 'skills', 'capabilities', 'sessions', 'fork', 'auth']
    expect(ACP_SUBCOMMANDS.map(s => s.arg)).toEqual(expectedSubcommands)
    expect(tuiSlashCompletions('/acp ', null).map(i => i.text)).toEqual(expectedSubcommands.map(sub => `/acp ${sub}`))
    expect(tuiSlashCompletions('/acp m', null).map(i => i.text)).toEqual(['/acp model', '/acp mode'])
    patchUiState({ acpBinding: makeAntigravityBinding() })
    expect(tuiSlashCompletions('/acp model ', null).map(i => i.text)).toEqual(['/acp model gemini-3-pro', '/acp model gemini-3-flash'])
    expect(tuiSlashCompletions('/acp config ', null).map(i => i.text)).toEqual(['/acp config auto_save', '/acp config model'])
    expect(tuiSlashCompletions('/acp auth ', null).map(i => i.text)).toEqual(['/acp auth oauth-personal'])
  })

  it('routes /acp subcommands to native daemon slash without clearing transcript and lists /acp in /help', async () => {
    patchUiState({ sid: 'session-a' })
    const request = vi.fn(async () => ({ output: '' }))
    const { context, page, resetVisibleHistory, send, setHistoryItems } = makeSlashContext(request)
    const run = createSlashHandler(context)
    run('/acp')
    await Promise.resolve()
    expect(request).toHaveBeenCalledWith('slash.exec', { command: 'acp status', session_id: 'session-a' })
    run('/acp fork')
    await Promise.resolve()
    expect(request).toHaveBeenCalledWith('slash.exec', { command: 'acp fork', session_id: 'session-a' })
    run('/help')
    expect(page.some(e => e.text.includes('/acp ['))).toBe(true)
    expect(send).toEqual([])
    expect(resetVisibleHistory).not.toHaveBeenCalled()
    expect(setHistoryItems).not.toHaveBeenCalled()
  })
})
