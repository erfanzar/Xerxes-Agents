// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { afterEach, describe, expect, it, vi } from 'vitest'

import { createSlashHandler } from '../app/createSlashHandler.js'
import { getOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { resetSideQuestionStore } from '../app/sideQuestionStore.js'
import { patchUiState, resetUiState } from '../app/uiStore.js'
import type { SlashCatalog } from '../types.js'
import { flushMicrotasks, makeSlashFixture } from './support/opentuiHarness.js'

const flush = () => flushMicrotasks(2)

describe('createSlashHandler', () => {
  afterEach(() => {
    resetOverlayState()
    resetSideQuestionStore()
    resetUiState()
  })

  it.each([
    ['/xerxes', 'learning', false],
    ['/features', 'capabilities', true],
    ['/machine', 'machinePicker', true],
    ['/loop', 'loops', false],
    ['/usage', 'usage', false],
    ['/context', 'contextInspector', false],
    ['/config lsp', 'lspSettings', false],
    ['/config mcp', 'mcpSettings', false],
  ] as const)('opens overlay %s (%s) locally without sending a model turn or resetting chat', async (input, key, checkPage) => {
    patchUiState({ sid: 's1' })
    const request = vi.fn(async () => ({ output: 'error: Remote workspace switching is not implemented in the TUI.' }))
    const { context, page, send, sys } = makeSlashFixture(request)
    createSlashHandler(context)(input)
    await flush()
    expect(getOverlayState()[key]).toBe(true)
    if (input === '/loop') expect(getOverlayState().schedules).toBe(false)
    if (checkPage && input === '/features') expect(page).toEqual([])
    expect(request).not.toHaveBeenCalled()
    expect(send).toEqual([])
    expect(sys).toEqual([])
    expect(context.session.resetVisibleHistory).not.toHaveBeenCalled()
    expect(context.transcript.setHistoryItems).not.toHaveBeenCalled()
  })

  it.each(['/xerxes help', '/xerxes proposals', '/xerxes approve proposal-id Reviewed', '/xerxes improve --proposals proposals.json'])(
    'forwards %s without resetting or replacing the conversation',
    async input => {
      patchUiState({ sid: 's1' })
      const request = vi.fn().mockResolvedValue({})
      const { context, send } = makeSlashFixture(request)
      createSlashHandler(context)(input)
      await flush()
      expect(request).toHaveBeenCalledWith('slash.exec', { command: input.slice(1), session_id: 's1' })
      expect(send).toEqual([])
      expect(context.session.resetVisibleHistory).not.toHaveBeenCalled()
      expect(context.transcript.setHistoryItems).not.toHaveBeenCalled()
    },
  )

  it.each(['/custom-agents', '/agents edit'])('opens project specialist editing with %s without resetting chat', async input => {
    patchUiState({ sid: 's1' })
    const { context, send } = makeSlashFixture(vi.fn())
    createSlashHandler(context)(input)
    await flush()
    expect(getOverlayState().customAgentEditor).toBe(true)
    expect(send).toEqual([])
    expect(context.session.resetVisibleHistory).not.toHaveBeenCalled()
  })

  it('routes repository setup and existing workflow trust through the daemon without erasing history', async () => {
    patchUiState({ sid: 's1' })
    const request = vi.fn(async () => ({ ok: true, queued: true }))
    const { context, send } = makeSlashFixture(request)
    createSlashHandler(context)('/init focus on kernel tests'); await flush()
    expect(request).toHaveBeenCalledWith('slash.exec', { command: 'init focus on kernel tests', session_id: 's1' })
    createSlashHandler(context)('/skills trust repo-test'); await flush()
    expect(request).toHaveBeenCalledWith('slash.exec', { command: 'skills trust repo-test', session_id: 's1' })
    expect(send).toEqual([])
    expect(context.session.resetVisibleHistory).not.toHaveBeenCalled()
    expect(context.transcript.setHistoryItems).not.toHaveBeenCalled()
  })

  it.each([
    ['/goal unlimited', 'unlimited', 'Goal limits removed'],
    ['/goal milestone Verify recovery', 'milestone Verify recovery', 'Current milestone: Verify recovery'],
  ])('routes %s without replacing history or sending a model message', async (cmd, input, text) => {
    patchUiState({ sid: 's1' })
    const request = vi.fn(async () => ({ ok: true, text }))
    const { context, page, send } = makeSlashFixture(request)
    createSlashHandler(context)(cmd)
    await flush()
    expect(request).toHaveBeenCalledWith('session.goal', { input, session_id: 's1' })
    expect(page).toEqual([text])
    expect(send).toEqual([])
    expect(context.session.resetVisibleHistory).not.toHaveBeenCalled()
    expect(context.transcript.setHistoryItems).not.toHaveBeenCalled()
  })

  it('branches through the native command and loads the branch while preserving the source', async () => {
    const request = vi.fn(async () => ({ ok: true, session: { id: 'branch-id' } }))
    const { context } = makeSlashFixture(request)
    createSlashHandler(context)('/branch --through-turn 2 Review alternative')
    await flush()
    expect(request).toHaveBeenCalledWith('slash', { command: '/branch --through-turn 2 Review alternative' })
    expect(context.session.resumeById).toHaveBeenCalledWith('branch-id', { keepCurrent: true })
    expect(context.session.closeSession).not.toHaveBeenCalled()
  })

  it('leaves the current session alone when branching fails', async () => {
    const { context, sys } = makeSlashFixture(vi.fn(async () => ({ ok: false, error: 'turn is running' })))
    createSlashHandler(context)('/branch')
    await flushMicrotasks(4)
    expect(context.session.resumeById).not.toHaveBeenCalled()
    expect(context.session.closeSession).not.toHaveBeenCalled()
    expect(sys.join(' ')).toContain('turn is running')
  })

  it.each([
    ['/stop', 'stop'], ['/reload', 'reload'], ['/reload-mcp', 'reload-mcp'], ['/mcp status', 'mcp status'],
    ['/mcp reconnect fixture', 'mcp reconnect fixture'], ['/rollback list', 'snapshots'],
    [`/rollback apply target ${'a'.repeat(64)}`, `rollback apply target ${'a'.repeat(64)}`],
    ['/rollback diff snapshot-id', 'rollback diff snapshot-id'], ['/reload-skills', 'reload'],
    ['/skills', 'skills'], ['/skills list', 'skills'], ['/skills inspect review', 'skills inspect review'],
    ['/skills diagnostics', 'skills diagnostics'], ['/plugins', 'plugins'], ['/plugins inspect fixture', 'plugins inspect fixture'],
    ['/plugins install /tmp/module.ts', 'plugins install /tmp/module.ts'], ['/plugins enable fixture', 'plugins enable fixture'],
    ['/plugins disable fixture', 'plugins disable fixture'], ['/plugins reload fixture', 'plugins reload fixture'],
    ['/plugins uninstall fixture', 'plugins uninstall fixture'], ['/skills search review', 'skills search review'],
    ['/skills install /tmp/skill', 'skills install /tmp/skill'], ['/tools list', 'tools'], ['/image a native sunset', 'image a native sunset'],
  ])('routes %s through the native daemon slash handler', async (input, command) => {
    patchUiState({ sid: 's1' })
    const request = vi.fn().mockResolvedValue({})
    const { context, sys } = makeSlashFixture(request)
    createSlashHandler(context)(input)
    await flush()
    expect(request).toHaveBeenCalledWith('slash.exec', { command, session_id: 's1' })
    const methods = request.mock.calls.map(([method]) => method)
    for (const retired of ['process.stop', 'reload.env', 'reload.mcp', 'rollback.list', 'skills.reload', 'skills.manage', 'plugins.manage', 'tools.configure', 'voice.toggle']) {
      expect(methods).not.toContain(retired)
    }
    expect(sys).toEqual([])
  })

  it.each([
    ['/voice status', 'voice capture is not implemented in this native Bun TUI; recording shortcuts are disabled.'],
    ['/voice nonsense', 'usage: /voice [on|off|tts|status]'],
  ])('handles %s locally without forwarding to daemon', async (input, expected) => {
    patchUiState({ sid: 's1' })
    const request = vi.fn().mockResolvedValue({})
    const { context, send, sys } = makeSlashFixture(request)
    createSlashHandler(context)(input)
    await flush()
    expect(request).not.toHaveBeenCalled()
    expect(send).toEqual([])
    expect(sys).toEqual([expected])
  })

  it('routes every yolo toggle through the daemon instead of the retired config shim', async () => {
    patchUiState({ sid: 's1' })
    const request = vi.fn().mockResolvedValue({})
    const { context, sys } = makeSlashFixture(request)
    const handleSlash = createSlashHandler(context)
    handleSlash('/yolo'); await flush()
    handleSlash('/yolo'); await flush()
    expect(request.mock.calls).toEqual([
      ['slash.exec', { command: 'yolo', session_id: 's1' }],
      ['slash.exec', { command: 'yolo', session_id: 's1' }],
    ])
    expect(request).not.toHaveBeenCalledWith('config.set', expect.anything())
    expect(sys).toEqual([])
  })

  it('/background detaches the current chat and optionally dispatches an instruction through normal busy routing', () => {
    patchUiState({ sid: 's1' })
    const request = vi.fn()
    const fixture = makeSlashFixture(request)
    createSlashHandler(fixture.context)('/background keep working on the tests')
    expect(fixture.dispatch).toEqual(['keep working on the tests'])
    expect(getOverlayState().sessions).toBe(true)
    expect(request).not.toHaveBeenCalled()
  })

  it('opens the side question overlay on /btw instead of aliasing it to /background', async () => {
    patchUiState({ sid: 's1' })
    const request = vi.fn().mockResolvedValue({ answer: 'Nothing outside src/ui.', model: 'gpt-test', ok: true, question: 'what changed?', request_id: 'btw-1', session_id: 's1' })
    const fixture = makeSlashFixture(request)
    createSlashHandler(fixture.context)('/btw what changed?')
    await flush()
    expect(fixture.dispatch).toEqual([])
    expect(getOverlayState()).toMatchObject({ sessions: false, sideQuestion: true })
    expect(request).toHaveBeenCalledWith('session.side_question', { question: 'what changed?', request_id: expect.any(String), session_id: 's1' }, { reportError: false })
  })

  it.each(['/agents pause', '/agents resume', '/replay list', '/replay load /tmp/tree.json', '/tools disable shell'])(
    'does not call a retired RPC for unavailable native control %s',
    async input => {
      patchUiState({ sid: 's1' })
      const request = vi.fn().mockResolvedValue({})
      const { context, sys } = makeSlashFixture(request)
      createSlashHandler(context)(input)
      await flush()
      expect(request).not.toHaveBeenCalled()
      expect(sys).toHaveLength(1)
      expect(sys[0]).toMatch(/^unavailable in the native Bun daemon:/)
    },
  )

  it('keeps empty slash responses out of the transcript', async () => {
    patchUiState({ sid: 's1' })
    const request = vi.fn().mockResolvedValue({})
    const { context, page, sys } = makeSlashFixture(request)
    createSlashHandler(context)('/remote-command')
    await flush()
    expect(request).toHaveBeenCalledWith('slash.exec', { command: 'remote-command', session_id: 's1' })
    expect(sys).toEqual([]); expect(page).toEqual([])
  })

  it.each([
    { catalog: { canon: {}, categories: [{ name: 'project skills', pairs: [['/deepscan', 'deep scan']] }], pairs: [], skillCount: 1, sub: {} } satisfies SlashCatalog, input: '/deepscan audit auth' },
    { catalog: null, input: '/skill deepscan audit auth' },
  ])('renders a model-turning skill command as authored user input: $input', async ({ catalog, input }) => {
    patchUiState({ sid: 's1' })
    const request = vi.fn().mockResolvedValue({})
    const fixture = makeSlashFixture(request, catalog, [{ kind: 'intro', role: 'system', text: '' }, { kind: 'slash', role: 'system', text: input }])
    createSlashHandler(fixture.context)(input)
    await flush()
    expect(fixture.getHistoryItems()).toEqual([{ kind: 'intro', role: 'system', text: '' }, { role: 'user', text: input }])
    expect(request).toHaveBeenCalledWith('slash.exec', { command: input.slice(1), session_id: 's1' })
  })

  it('does not render legacy empty command-dispatch output as no output', async () => {
    patchUiState({ sid: 's1' })
    const request = vi.fn().mockRejectedValueOnce(new Error('missing method')).mockResolvedValueOnce({ output: '', type: 'exec' })
    const { context, sys } = makeSlashFixture(request)
    createSlashHandler(context)('/remote-command')
    await flush()
    expect(request).toHaveBeenLastCalledWith('command.dispatch', { arg: '', name: 'remote-command', session_id: 's1' })
    expect(sys).toEqual([])
  })

  it('renders modern slash output returned through the fallback path', async () => {
    patchUiState({ sid: 's1' })
    const request = vi.fn().mockRejectedValueOnce(new Error('missing method')).mockResolvedValueOnce({ output: 'done' })
    const { context, sys } = makeSlashFixture(request)
    createSlashHandler(context)('/remote-command')
    await flush()
    expect(sys).toEqual(['done'])
  })

  it('shows native Bun update status without exiting the TUI or invoking a retired wrapper code', async () => {
    patchUiState({ sid: 's1' })
    const request = vi.fn().mockResolvedValue({
      applied: false, command: 'bun run xerxes update', summary: 'current (HEAD abc123)',
      next_steps: ['bun run xerxes update --dry-run --spec file:./release-preview', 'bun run xerxes update --apply --spec file:./release-preview'],
    })
    const { context, dieWithCode, page, sys } = makeSlashFixture(request)
    createSlashHandler(context)('/update')
    await flush()
    expect(request).toHaveBeenCalledWith('runtime.update_status', {})
    expect(sys).toEqual(['checking Bun update status…'])
    expect(page).toEqual([[
      'Bun update status', 'current (HEAD abc123)', '', 'No update was run from the TUI.',
      'Status command: bun run xerxes update',
      'bun run xerxes update --dry-run --spec file:./release-preview',
      'bun run xerxes update --apply --spec file:./release-preview',
    ].join('\n')])
    expect(dieWithCode).not.toHaveBeenCalled()
  })

  it.each([
    ['/remove-memory', 'daemon.wipe_memory', 'Wipe ALL Xerxes memory?'],
    ['/remove-history', 'daemon.wipe_history', 'Wipe ALL chat history?'],
  ])('%s opens a danger confirm before calling %s', async (input, method, title) => {
    patchUiState({ sid: 's1' })
    const request = vi.fn().mockResolvedValue({ ok: true, removed: { bytes: 64, files: 2 } })
    const { context, sys } = makeSlashFixture(request)
    createSlashHandler(context)(input)
    await flush()
    const confirm = getOverlayState().confirm
    expect(confirm).toMatchObject({ danger: true, title, detail: expect.stringMatching(/cannot be undone/i) })
    expect(request).not.toHaveBeenCalled(); expect(sys).toEqual([])
    confirm?.onConfirm(); await flush()
    expect(request).toHaveBeenCalledWith(method, {})
    expect(sys).toEqual([`${method === 'daemon.wipe_memory' ? 'memory wiped' : 'history wiped'}: 2 file(s), 64 B removed`])
  })

  it('/remove-history without confirmation does not invoke the wipe RPC', async () => {
    patchUiState({ sid: 's1' })
    const request = vi.fn().mockResolvedValue({ ok: true, removed: { bytes: 0, files: 0 } })
    createSlashHandler(makeSlashFixture(request).context)('/remove-history')
    await flush()
    expect(request).not.toHaveBeenCalled()
  })

  it('surfaces a daemon-side refusal instead of a success message', async () => {
    patchUiState({ sid: 's1' })
    const request = vi.fn().mockResolvedValue({ error: 'a turn is mid-write', ok: false })
    const { context, sys } = makeSlashFixture(request)
    createSlashHandler(context)('/remove-history'); await flush()
    getOverlayState().confirm?.onConfirm(); await flush()
    expect(request).toHaveBeenCalledWith('daemon.wipe_history', {})
    expect(sys).toEqual(['could not history wiped: a turn is mid-write'])
  })
})
