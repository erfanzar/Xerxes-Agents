// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
// Whole-screen layout, assembled. Set XERXES_SCREEN_DUMP=1 to print frames.
import { describe, expect, it, vi } from 'vitest'

import type { AppLayoutProps } from '../app/interfaces.js'
import { resetOverlayState } from '../app/overlayStore.js'
import { $uiState, $uiTheme } from '../app/uiStore.js'
import { buildToolTrailLine } from '../lib/text.js'
import { intraLineWordRanges } from '../lib/wordDiff.js'
import { AgentPanel, AgentPanelOverlay } from '../opentui/agentPanel.js'
import { AppLayout } from '../opentui/appLayout.js'
import { DiffRow } from '../opentui/diffPanel.js'
import { ModelPicker } from '../opentui/modelPicker.js'
import { SessionListRow, SessionPicker } from '../opentui/sessionPicker.js'
import { TerminalPanelOverlay } from '../opentui/terminalPanel.js'
import { DEFAULT_THEME } from '../theme.js'
import {
  expectFrame, frameText, makeAgentPanelFixtures, makeLayoutFixtures, pressKey, settle, waitForFrame, withGateway, withScreen,
} from './support/overlayRenderHarness.js'

const DIFF_LINES = [
  { kind: 'file' as const, text: 'packages/runtime/scheduler.ts' },
  { kind: 'hunk' as const, text: '@@ -118,7 +118,9 @@ class Scheduler {' },
  { kind: 'context' as const, newLine: 118, oldLine: 118, text: '   private onWorkerExit(w: Worker, code: number) {' },
  { kind: 'del' as const, oldLine: 119, text: '-    if (code !== 0) this.requeue(w.task)' },
  { kind: 'add' as const, newLine: 119, text: '+    const lease = this.leases.release(w.id)' },
  { kind: 'add' as const, newLine: 120, text: '+    if (lease?.inFlight) this.requeue(lease.task, { reason: "worker-exit" })' },
  { kind: 'context' as const, newLine: 121, oldLine: 120, text: '     this.pool.drop(w.id)' },
  { kind: 'file' as const, text: 'packages/runtime/lease.ts' },
  { kind: 'hunk' as const, text: '@@ -12,3 +12,4 @@' },
  { kind: 'add' as const, newLine: 12, text: '+  inFlight = true' },
]

const { agent: baseAgent } = makeAgentPanelFixtures()
const agent = (over: Record<string, unknown> = {}) => ({
  ...baseAgent({ id: 'a1', goal: 'map the repo', status: 'running', notes: ['reading src/index.ts'], tools: [], toolCount: 1, inputTokens: 1200, outputTokens: 300 }),
  name: 'structure-analyzer', title: 'Structure Analyzer', startedAt: Date.now() - 8000, ...over,
}) as never

const savedRow = (title: string, msgs: number, ago: number) => ({
  group: 'saved', id: title, kind: 'saved', item: { id: title, title, message_count: msgs, last_message_at: Date.now() / 1000 - ago, started_at: 0 },
}) as never
const liveRow = (title: string, status: string, activity: string) => ({
  group: status === 'working' ? 'working' : 'review', id: title, kind: 'live',
  item: { id: title, title, status, activity, current: status === 'working', last_active: Date.now() / 1000 - 60, started_at: 0, model: 'k3-256k' },
}) as never
const dump = (label: string, frame: string) => { if (process.env.XERXES_SCREEN_DUMP) console.log(`\n── ${label} ──\n${frame}`) }
const seedUi = (over: Record<string, unknown>) => { resetOverlayState(); $uiTheme.set(DEFAULT_THEME); $uiState.set({ ...$uiState.get(), sessionTabs: [], ...over }) }

describe('assembled screens', () => {
  it('diff rows at 120 cols', () => {
    $uiTheme.set(DEFAULT_THEME)
    const ranges = intraLineWordRanges(DIFF_LINES)
    return withScreen(
      <box flexDirection="column" height="100%" width="100%">
        {DIFF_LINES.map((line, i) => { const words = ranges.get(i); return <DiffRow key={i} line={line} t={DEFAULT_THEME} {...(words ? { words } : {})} /> })}
      </box>,
      async ({ screen }) => { dump('diff rows', expectFrame(screen, ['@@ -118,7 +118,9 @@', '▾ packages/runtime/scheduler.ts'])) },
      { height: 14, width: 120 },
    )
  })

  it('model picker keeps every row inside the frame', () => {
    $uiTheme.set(DEFAULT_THEME)
    const providers = ['cc', 'codex', 'v5pk', 'Minimax', 'kimi-code', 'zai', 'opr', 'kir', 'Qwen-Plan']
    const request = vi.fn(async (method: string) =>
      method === 'model.options'
        ? { model: 'kimi-for-coding', providers: providers.map((slug, i) => ({ slug, name: slug, is_current: slug === 'kimi-code', provider_type: 'custom', auth_type: 'env', index: i })) }
        : { models: ['meta/muse-spark-1.2-contributor', 'deepseek/deepseek-v4-flash-vision-exp', 'stealth/ox-alpha', 'tencent/hy-mt2-1.8b', '~z-ai/glm-latest', 'tencent/hy-mt2-7b', 'z-ai/glm-5.3', 'deepseek/deepseek-v4-pro-0813', 'meta/llama-3.3-70b'], source: 'remote' })
    return withGateway(<ModelPicker onSelect={vi.fn()} sessionId="live" t={DEFAULT_THEME} />, async ({ screen }) => {
      const frame = await waitForFrame(screen, 'meta · 2')
      dump('model picker', frame)
      expectFrame(frame, ['Qwen-Plan', 'meta · 2'], ['╭', '╰', /· 1\b/])
      const captions = frame.split('\n').filter(line => /\b(meta|deepseek|tencent|z-ai) · \d/.test(line))
      expect(captions).toHaveLength(new Set(captions.map(l => l.trim())).size)
    }, { height: 40, request, width: 150 })
  })

  it('terminals at 150x40', () => {
    resetOverlayState(); $uiTheme.set(DEFAULT_THEME)
    const now = Date.now()
    const rpc = vi.fn(async (m: string) => m === 'terminal.list' ? { terminals: [
      { id: 't1', label: 'flake-hunter', command: 'bun test --filter runtime --repeat 50', cwd: '/repo', kind: 'background', running: true, exitCode: null, startedAt: now - 134_000, outputChars: 12_400, pid: 48377, canKill: true, canWrite: false, canInterrupt: true },
      { id: 't2', label: 'pdf-export', command: 'bun run build:pdf', cwd: '/repo', kind: 'background', running: false, exitCode: 137, startedAt: now - 900_000, endedAt: now - 480_000, outputChars: 900, pid: 41999, canKill: false, canWrite: false, canInterrupt: false },
      { id: 't3', label: 'you', command: 'zsh', cwd: '/etc', kind: 'pty', running: true, exitCode: null, startedAt: now - 13_260_000, outputChars: 40, pid: 39004, canKill: true, canWrite: true, canInterrupt: true },
      { id: 't4', label: 'session 4a91', command: 'bun test packages/runtime', cwd: '/repo', kind: 'background', running: false, exitCode: 0, startedAt: now - 20_000, endedAt: now - 9_800, outputChars: 300, pid: 41220, canKill: false, canWrite: false, canInterrupt: false },
    ] } : {})
    return withGateway(<TerminalPanelOverlay onClose={() => undefined} t={DEFAULT_THEME} />, async ({ screen }) => {
      await settle(screen, 6)
      dump('terminals', expectFrame(screen, ['RUNNING']))
    }, { height: 40, request: rpc, rpc, width: 150 })
  })

  it('session picker renders the borderless Conversations drawer with tabs and footer', () => {
    $uiTheme.set(DEFAULT_THEME)
    const now = Math.floor(Date.now() / 1000)
    const request = vi.fn(async (m: string) =>
      m === 'session.active_list'
        ? { sessions: [{ id: 'live-1', title: 'map this repo', status: 'working', activity: 'reading src/index.ts', current: true, last_active: now - 60, started_at: now - 600, model: 'anthropic/k3-256k' }] }
        : m === 'session.list'
          ? { sessions: Array.from({ length: 8 }, (_, i) => ({ id: `s${i}`, title: `Saved chat ${i}`, message_count: 4 + i, last_message_at: now - 3600 * (i + 1), started_at: 0 })) }
          : {})
    return withGateway(<SessionPicker actions={{ activateLiveSession: () => undefined, resumeById: () => undefined } as never} t={DEFAULT_THEME} />, async ({ screen }) => {
      await settle(screen, 6)
      const frame = expectFrame(screen, ['Conversations', 'Saved chat 0'], ['╭', '╰'])
      dump('agent view', frame)
      const lines = frame.split('\n')
      const footer = lines.findIndex(line => line.includes('Keyboard:'))
      expect(footer).toBeGreaterThan(0)
      expect(lines.map(l => l.trim().length > 0).lastIndexOf(true) - footer).toBeLessThanOrEqual(1)
    }, { height: 34, request, rpc: async () => null, width: 150 })
  })

  it('agent view rows at 150 cols', () => {
    $uiTheme.set(DEFAULT_THEME)
    const counts = { 'needs-input': 0, review: 0, saved: 3, working: 1 } as never
    const rows = [
      { row: liveRow('map this repo', 'working', 'reading src/index.ts'), first: true },
      { row: savedRow('Greeting and Introduction', 34, 240), first: true },
      { row: savedRow('DeepScan Project Analysis', 24, 21600), first: false },
      { row: savedRow('—', 286, 172800), first: false },
    ]
    return withScreen(
      <box flexDirection="column" height="100%" width="100%">
        {rows.map((r, i) => <SessionListRow counts={counts} firstInGroup={r.first} key={i} maxLabelWidth={140} row={r.row} selected={false} t={DEFAULT_THEME} />)}
      </box>,
      async ({ screen }) => { dump('agent view', expectFrame(screen, ['SAVED CHATS · 3', /Greeting and Introduction +34 msgs/], ['READY TO REVIEW · 3'])) },
      { height: 16, width: 150 },
    )
  })

  it('F6 overlay pairs the list with an inspector', () => {
    resetOverlayState(); $uiTheme.set(DEFAULT_THEME)
    return withScreen(
      <AgentPanelOverlay
        history={[]}
        liveAgents={[
          agent({ id: 'a0', title: 'Auth Migration', status: 'queued', goal: 'move sessions table to the new schema', notes: ['overwrite packages/auth/schema.sql?'] }),
          agent(),
          agent({ id: 'a2', title: 'Docs Sweep', status: 'completed', summary: 'README and CLI help are back in sync.' }),
        ]}
        onClose={() => undefined}
        t={DEFAULT_THEME}
      />,
      async ({ screen }) => { dump('F6 overlay', expectFrame(screen, ['WORKING', 'TOOL CALLS'])) },
      { height: 34, width: 150 },
    )
  })

  it('rail at 150x40', () => {
    resetOverlayState(); $uiTheme.set(DEFAULT_THEME)
    return withScreen(
      <box flexDirection="row" height="100%" width="100%"><box flexGrow={1} /><box flexShrink={0} width={44}>
        <AgentPanel history={[]} liveAgents={[agent(), agent({ id: 'a2', title: 'Docs Sweep', status: 'completed', summary: 'README and CLI help are back in sync.' }), agent({ id: 'a3', title: 'Pdf Export', status: 'failed' })]} t={DEFAULT_THEME} />
      </box></box>,
      async ({ screen }) => { dump('rail', expectFrame(screen, ['● Structure Analyzer', 'Completed · 1', 'running', 'failed'], ['● Docs Sweep', 'reading src/index.ts'])) },
      { height: 40, width: 150 },
    )
  })

  it('session at 150x40', () => {
    seedUi({ busy: false, info: { cwd: '/repo', mode: 'code', model: 'claude-sonnet-4.6', version: '0.9.4' } as never, sessionTitle: 'scheduler drops tasks on worker death', sid: 'sess-4a91', usage: { context_max: 200000, context_used: 18200 } as never })
    const { props: base, row } = makeLayoutFixtures(150)
    const rows = [
      row({ role: 'user', text: "the scheduler drops tasks when a worker dies mid-flight. find out why and fix it — don't touch the public API." }),
      row({ role: 'assistant', text: 'Three suspects: the requeue path, the heartbeat timeout, and the in-flight lease. Reading the scheduler first.', thinking: 'worker lifecycle and requeue semantics', thinkingTokens: 1400 }, { rail: 'mid' }),
      row({ kind: 'trail', role: 'system', text: '', tools: [buildToolTrailLine('read_file', 'packages/runtime/scheduler.ts', false, '', 0.2), buildToolTrailLine('grep', 'heartbeat|lease', false, '', 0.1), buildToolTrailLine('edit', 'packages/runtime/scheduler.ts', false, '+21 −6', 0.4)] }, { rail: 'end', turnSeconds: 11.4, turnTools: 6 }),
    ]
    const layoutProps = { ...base, composer: { ...base.composer, empty: false }, transcript: { ...base.transcript, virtualRows: rows, virtualHistory: { ...base.transcript.virtualHistory, end: rows.length, totalHeight: 12 } } } as unknown as AppLayoutProps
    return withScreen(<AppLayout {...layoutProps} />, async ({ screen }) => {
      const frame = expectFrame(screen, ['> the scheduler drops tasks', 'code · claude-sonnet-4.6 · 9% ctx'], ['╭─'])
      dump('session', frame)
      const lines = frame.split('\n')
      const firstRow = lines.findIndex(line => line.includes('the scheduler drops tasks'))
      expect(lines[0] ?? '').toContain('✦ Xerxes')
      expect(lines[1]).toBe('─'.repeat(150))
      expect(firstRow).toBeGreaterThanOrEqual(2)
      expect(firstRow).toBeLessThanOrEqual(4)
      expect(lines.findIndex((line, i) => i > firstRow && line === '─'.repeat(150))).toBeGreaterThan(firstRow)
    }, { height: 40, width: 150 })
  })

  it('home at 150x40', () => {
    seedUi({ busy: false, info: { cwd: '/repo', mode: 'plan', model: 'claude-sonnet-4.6', version: '0.9.4' } as never, usage: { context_max: 200000, context_used: 18200 } as never })
    return withScreen(<AppLayout {...makeLayoutFixtures(150).props} />, async ({ screen }) => {
      const frame = expectFrame(screen, ['Xerxes v0.9.4', 'Many agents, one terminal.', '> Ask anything, or / for commands', 'plan · claude-sonnet-4.6 · 9% ctx'], ['╭─', 'START WITH', 'What are we working on?'])
      dump('home', frame)
      expect(frame.split('\n')[0] ?? '').toContain('✦ Xerxes')
    }, { height: 40, width: 150 })
  })
})

describe('interaction mode visibility', () => {
  const renderWithMode = (mode: string, busy: boolean) => {
    seedUi({ busy, info: { cwd: '/repo', mode, model: 'claude-sonnet-4.6', version: '0.9.4' } as never, sessionTitle: 'roadmap slices', sid: 'sess-795d', usage: { context_max: 262100, context_used: 127000 } as never })
    return withScreen(<AppLayout {...makeLayoutFixtures(150).props} />, async ({ screen }) => frameText(screen), { height: 30, width: 150 })
  }
  it('keeps the mode on screen while a turn is running', async () => {
    expect(await renderWithMode('objective', true)).toContain('objective')
    expect(await renderWithMode('plan', true)).toContain('plan')
  })
  it('still states the mode when idle', async () => {
    expect(await renderWithMode('objective', false)).toContain('objective')
    expect(await renderWithMode('code', false)).toContain('code')
  })
})

it.each([[80, 24], [40, 18]])('wraps recovery notices and opens all content from the keyboard at %ix%i', async (width, height) => {
  const previous = $uiState.get()
  resetOverlayState()
  $uiState.set({ ...previous, sid: 'notice-owner', busy: false, notice: { level: 'error', text: 'Provider profile removed-provider cannot serve gpt-4o. Use /model to select its provider and model together.' } })
  try {
    await withScreen(<AppLayout {...makeLayoutFixtures(width).props} />, async ({ screen }) => {
      expectFrame(screen, width === 80 ? ['Alt+N', '/model'] : ['Alt+N'])
      await pressKey(screen, 'n', { meta: true })
      expectFrame(screen, ['Notice', '/model', 'together.'])
    }, { width, height })
  } finally { $uiState.set(previous); resetOverlayState() }
})
