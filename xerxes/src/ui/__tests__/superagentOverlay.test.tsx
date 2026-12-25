// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { act } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import { formatElapsedSeconds, SuperagentOverlay } from '../opentui/superagentOverlay.js'
import { jobStatusLabel, parseSuperagentJobs } from '../superagent/jobs.js'
import {
  $superagent, bindLocalSuperagentGateway, cleanLocalHostname, disposeSuperagent,
  formatSuperagentModelLabel, handleLocalSuperagentEvent, setSuperagentOpener, type SuperagentView
} from '../superagent/superagentSession.js'
import { DARK_THEME } from '../theme.js'
import {
  expectFrame, makeSuperagentOverlayFixtures, pressEscape, pressKey, pressKeys,
  settle, typeText, waitForCond, waitForFrame, withGateway, withScreen
} from './support/overlayRenderHarness.js'

const { liveView, jobsReply: JOBS_REPLY } = makeSuperagentOverlayFixtures()
const BASE_CONTROL = { revision: 1, paused: false, killed: false, limits: {}, usage: { actions: 0, wakes: 0, modelCalls: 0, tokens: null, usd: null } }
const BASE_WS = { id: 'ws-local', label: 'Demo Workspace', health: 'online', project_dir: '/repo', session_count: 1 }

const openReply = (over: Record<string, unknown> = {}) => ({
  ok: true, hostname: 'demo-host-Pro.local',
  config: { profile: 'claude-code', model: 'claude-code/opus', effort: 'high' },
  messages: [], confirmations: [], working: false, steps: [], workspaces: [],
  autopilot: { enabled: false, mode: 'auto' }, control: BASE_CONTROL, ...over
})

const makeHubOpener = (handler: (method: string, params: Record<string, unknown>) => unknown | Promise<unknown>) => {
  let statusCb: ((s: { state: 'live' }) => void) | undefined
  const connection = {
    connect: () => { statusCb?.({ state: 'live' }) }, close: () => {},
    status: () => ({ state: 'live' as const }), helloInfo: () => ({ userId: 'owner-1' }),
    onStatus: (cb: (s: { state: 'live' }) => void) => { statusCb = cb; return () => {} },
    onNotice: () => () => {}, subscribe: () => ({ dispose: () => {}, cursor: () => undefined }),
    request: async (m: string, p: Record<string, unknown> = {}) => {
      if (m === 'hub.inbox') return { self_user_id: 'owner-1', workspaces: [], tasks: [] }
      if (m === 'supervisor.autopilot.get') return { can_edit: true, workspaces: [] }
      if (m === 'supervisor.control.get') return { control: { revision: 1, paused: false, killed: false, limits: {} }, usage: BASE_CONTROL.usage }
      return (await handler(m, p)) ?? { ok: true }
    }
  }
  setSuperagentOpener(async () => ({ connection: connection as never, offlineReason: () => undefined, dispose: () => {} }))
}

const openLocal = (
  sid: string,
  handler: (method: string, params: Record<string, unknown>) => unknown | Promise<unknown>,
  size: { width?: number; height?: number } = { width: 120, height: 30 }
) => {
  const request = vi.fn(async (m: string, p: Record<string, unknown> = {}) => (await handler(m, p)) ?? { ok: true })
  bindLocalSuperagentGateway({ request }, () => sid)
  patchOverlayState({ superagent: true })
  return {
    request,
    run: (fn: Parameters<typeof withGateway>[1]) => withGateway(<SuperagentOverlay t={DARK_THEME} />, fn, { request, ...size })
  }
}

afterEach(() => {
  bindLocalSuperagentGateway(undefined)
  setSuperagentOpener(undefined)
  disposeSuperagent()
  resetOverlayState()
})

it.each([[80, 24], [160, 48]])('renders the superagent chat with messages and a pending card at %ix%i', async (width, height) => {
  setSuperagentOpener(() => new Promise(() => {}))
  patchOverlayState({ superagent: true })
  await withScreen(<SuperagentOverlay t={DARK_THEME} />, async ({ screen }) => {
    act(() => $superagent.set(liveView()))
    const frame = await waitForFrame(screen, 'Two tasks are running')
    expectFrame(frame, ['Superagent', 'How are my tasks?', 'Two tasks are running', 'Needs your OK', 'Esc'])
  }, { width, height })
})

it('shows the failure reason and closes on Escape', async () => {
  setSuperagentOpener(async () => ({ error: 'No Hub is set up yet.' }))
  patchOverlayState({ superagent: true })
  await withScreen(<SuperagentOverlay t={DARK_THEME} />, async ({ screen }) => {
    expectFrame(await waitForFrame(screen, 'No Hub is set up yet.'), ['No Hub is set up yet.'])
    await pressEscape(screen)
    await waitForCond(() => expect(getOverlayState().superagent).toBe(false))
  }, { width: 80, height: 24 })
})

it('parses the jobs list, drops malformed rows and labels status', () => {
  const jobs = parseSuperagentJobs(JOBS_REPLY)
  expect(jobs.map(j => j.id)).toEqual(['job-1', 'job-2'])
  expect(jobs[0]?.evidence[0]?.verdict).toBe('retry')
  expect(jobStatusLabel(jobs[0]!)).toBe('working · attempt 2/3')
  expect(jobStatusLabel(jobs[1]!)).toBe('needs you')
  expect(() => parseSuperagentJobs({ nope: true })).toThrow('cannot read')
})

it.each([[80, 24], [160, 48]])('o in browse mode shows the Jobs pane at %ix%i', async (width, height) => {
  setSuperagentOpener(() => new Promise(() => {}))
  patchOverlayState({ superagent: true })
  await withScreen(<SuperagentOverlay t={DARK_THEME} />, async ({ screen }) => {
    act(() => $superagent.set({ ...liveView(), jobs: { phase: 'ready', list: parseSuperagentJobs(JOBS_REPLY) } }))
    await settle(screen)
    await pressKeys(screen, ['TAB', 'o'])
    const frame = await waitForFrame(screen, 'Fix the flaky login test')
    expectFrame(frame, ['Jobs', 'Fix the flaky login test', 'working · attempt 2/3', 'needs you', ...(height >= 40 ? ['still red on run 3'] : [])])
  }, { width, height })
})

it('renders Job DAG dependencies, runtime/model badges, artifacts, Memory & Schedules, and Fleet tabs', async () => {
  setSuperagentOpener(() => new Promise(() => {}))
  patchOverlayState({ superagent: true })
  const base = liveView()
  const richView: SuperagentView = {
    ...base,
    hub: {
      ...base.hub,
      workspaceOrder: ['ws-a', 'ws-b'],
      workspaces: {
        'ws-a': { id: 'ws-a', label: 'Backend API', health: 'online', models: [{ profile: 'cc', model: 'claude-opus-4-6', label: 'Opus 4.6' }], efforts: ['high'] },
        'ws-b': { id: 'ws-b', label: 'Mobile App', health: 'stale', readOnly: true, models: [], efforts: [] }
      },
      tasks: {
        'ws-a:t1': {
          workspaceId: 'ws-a', id: 't1', title: 'Refactor auth middleware', status: 'working', model: 'claude-opus-4-6',
          goalSummary: '', pendingCount: 1, interactionIds: ['i1'], agents: { total: 2, active: 1 },
          updatedAt: '2026-12-07T10:00:00Z', stale: false, interrupted: false, activity: { kind: 'thinking' }
        }
      }
    },
    jobs: {
      phase: 'ready',
      list: parseSuperagentJobs({ jobs: [{
        id: 'job-dag-1', workspace_id: 'ws-a', objective: 'Deploy verified auth patch', criteria: ['integration suite passes'],
        status: 'open', attempt: 1, max_attempts: 3, strategy: 'default', task_id: null, verifier_task_id: null, evidence: [],
        updated_at: '2026-12-07T10:00:00Z', depends_on: ['job-0'], blocked_by: ['job-0'], runtime: 'claude-code', model: 'claude-opus-4-6',
        artifacts: [{ label: 'audit-report', summary: 'Zero critical findings across auth routes', path: 'docs/audit.md' }, { label: 'bench-log', summary: 'p99 latency unchanged' }]
      }] })
    },
    memory: { phase: 'ready', list: [{ key: 'ci-policy', kind: 'playbook', text: 'Always run bun run verify before tagging.', tags: ['ci'], workspaceHint: 'ws-a' }] },
    schedules: { phase: 'unsupported', list: [] }
  }
  await withScreen(<SuperagentOverlay t={DARK_THEME} />, async ({ screen }) => {
    act(() => $superagent.set(richView))
    await settle(screen)
    await pressKeys(screen, ['TAB', '3'])
    act(() => $superagent.set({ ...richView, pane: 'jobs' }))
    await settle(screen)
    expectFrame(screen, [
      'Deploy verified auth patch', '[claude-code (claude-opus-4-6)]', 'blocked by job-0',
      'artifacts (2): audit-report (docs/audit.md) · bench-log', 'Zero critical findings across auth routes'
    ])
    await pressKey(screen, '4')
    act(() => $superagent.set({ ...richView, pane: 'memory' }))
    await settle(screen)
    expectFrame(screen, ['Operator Memory', '[playbook] ci-policy', 'Always run bun run verify before tagging.', 'Recurring schedules are not supported by this Hub version.'])
    await pressKey(screen, '6')
    expectFrame(screen, ['2 workspaces · 1 active / 1 task', 'Backend API (ws-a)', '1 models', 'Refactor auth middleware', 'Mobile App (ws-b)', 'read-only'])
  }, { width: 120, height: 32 })
})

it('shows inline / slash autocomplete, actionable unconfigured model hint, and opens/saves/closes XERXES Model Picker', async () => {
  const savedCalls: Array<Record<string, unknown>> = []
  makeHubOpener((m, p) => {
    if (m === 'supervisor.thread.open') return { thread_id: 'sup', messages: [], confirmations: [], working: false }
    if (m === 'hub.machines.list') return { machines: [{ id: 'm1', label: 'Mac Studio', health: 'online', read_only: false, models_supported: true, workspace_ids: [] }] }
    if (m === 'supervisor.config.get') return { status: 'unconfigured', can_edit: true }
    if (m === 'supervisor.config.options') return {
      machine_id: 'm1', profiles: [{ name: 'cc', label: 'Claude Code', provider: 'anthropic', default_model: 'claude-opus-4-6' }],
      profile: 'cc', models: [{ id: 'claude-opus-4-6', label: 'Claude Opus 4.6' }, { id: 'claude-sonnet-4-6', label: 'Claude Sonnet 4.6' }],
      model: 'claude-opus-4-6', efforts: [{ effort: 'low' }, { effort: 'high' }], default_effort: 'high'
    }
    if (m === 'supervisor.config.set') {
      savedCalls.push(p)
      return { status: 'configured', can_edit: true, config: { machine_id: 'm1', machine_label: 'Mac Studio', profile: 'cc', model: p.model, effort: p.effort ?? null } }
    }
    return undefined
  })
  patchOverlayState({ superagent: true })
  await withScreen(<SuperagentOverlay t={DARK_THEME} />, async ({ screen }) => {
    expectFrame(await waitForFrame(screen, "Type /model to pick XERXES's model right here."), ['no model · type /model', "Type /model to pick XERXES's model right here."])
    await typeText(screen, '/mo')
    expectFrame(screen, ['/model', 'pick XERXES provider profile and model'])
    await pressKey(screen, 'RETURN')
    expectFrame(await waitForFrame(screen, 'Claude Sonnet 4.6'), ['XERXES Model', 'Mac Studio', 'Claude Code', 'Claude Opus 4.6', 'Claude Sonnet 4.6'])
    await pressEscape(screen)
    expectFrame(await waitForFrame(screen, f => !f.includes('STEP 1 profile')), [], ['STEP 1 profile'])
    expect(getOverlayState().superagent).toBe(true)
    await pressKeys(screen, [{ type: '/model sonnet' }, 'RETURN'])
    expectFrame(await waitForFrame(screen, 'Claude Sonnet 4.6'), ['Claude Sonnet 4.6'])
    await pressKey(screen, 'RETURN')
    const afterSave = await waitForFrame(screen, 'XERXES model set to claude-sonnet-4-6')
    expect(savedCalls).toHaveLength(1)
    expect(savedCalls[0]).toMatchObject({ machine_id: 'm1', profile: 'cc', model: 'claude-sonnet-4-6' })
    expectFrame(afterSave, ['claude-sonnet-4-6', 'XERXES model set to claude-sonnet-4-6'])
  }, { width: 120, height: 34 })
})

it('shows visible Machine strip with (this machine), jumps to local Mac on broken remote model, and resets profile on Tab switch', async () => {
  const optionRequests: Array<Record<string, unknown>> = []
  makeHubOpener((m, p) => {
    if (m === 'supervisor.thread.open') return { thread_id: 'sup', messages: [{ id: 'err-1', role: 'system', text: 'XERXES could not reach its model: Not logged in', at: '2026-12-07T10:00:00Z', source: 'system' }], confirmations: [], working: false }
    if (m === 'hub.machines.list') return { machines: [
      { id: 'tpu-pod', label: 'demo-remote', health: 'online', read_only: false, models_supported: true, workspace_ids: [] },
      { id: 'local', label: 'Local Mac', health: 'online', read_only: false, models_supported: true, workspace_ids: [] }
    ] }
    if (m === 'supervisor.config.get') return { status: 'configured', can_edit: true, config: { machine_id: 'tpu-pod', machine_label: 'demo-remote', profile: 'remote-tpu-prof', model: 'remote-broken', effort: 'high' } }
    if (m === 'supervisor.config.options') {
      optionRequests.push(p)
      if (p.machine_id === 'local') return {
        machine_id: 'local', profiles: [{ name: 'mac-kimi', label: 'Mac Kimi', provider: 'kimi', default_model: 'k3' }, { name: 'mac-cc', label: 'Mac Claude', provider: 'anthropic', default_model: 'claude-opus-4-6' }],
        profile: String(p.profile ?? 'mac-kimi'), models: [{ id: 'k3', label: 'K3 Local' }], model: 'k3', efforts: [], default_effort: null
      }
      return { machine_id: 'tpu-pod', profiles: [{ name: 'remote-tpu-prof', label: 'TPU Profile', provider: 'anthropic', default_model: 'remote-broken' }], profile: 'remote-tpu-prof', models: [{ id: 'remote-broken', label: 'Remote Broken' }], model: 'remote-broken', efforts: [], default_effort: null }
    }
    return undefined
  })
  patchOverlayState({ superagent: true })
  await withScreen(<SuperagentOverlay t={DARK_THEME} />, async ({ screen }) => {
    expectFrame(await waitForFrame(screen, '@demo-remote (remote)'), ['@demo-remote (remote)'])
    await pressKeys(screen, [{ type: '/model' }, 'RETURN'])
    expectFrame(await waitForFrame(screen, 'K3 Local'), ['Machine:', 'Local Mac (this machine)', 'demo-remote (remote)', 'Mac Kimi', 'K3 Local'])
    expect(optionRequests.some(r => r.machine_id === 'local' && r.profile === 'remote-tpu-prof')).toBe(false)
    await pressKey(screen, 'TAB')
    expectFrame(await waitForFrame(screen, 'TPU Profile'), ['TPU Profile'])
    expect(optionRequests.some(r => r.machine_id === 'tpu-pod' && r.profile === 'mac-kimi')).toBe(false)
  }, { width: 130, height: 34 })
})

it('runs local-first by default and mounts the exact CLI ModelPicker with local profiles on /model', async () => {
  const savedConfigs: Array<Record<string, unknown>> = []
  const { run } = openLocal('sess-local', (m, p) => {
    if (m === 'superagent.open') return openReply({
      hostname: 'demo-host', config: { profile: 'openrouter', model: 'anthropic/claude-opus-4-6', effort: 'high' },
      messages: [{ id: 'm1', role: 'xerxes', text: 'Local MacBook Superagent online.', created_at: 1700000000000 }], workspaces: [BASE_WS]
    })
    if (m === 'superagent.config') {
      if (p.profile && p.model) { savedConfigs.push(p); return { ok: true, config: { profile: String(p.profile), model: String(p.model), effort: (p.effort ?? null) as string | null } } }
      return { ok: true, config: { profile: 'openrouter', model: 'anthropic/claude-opus-4-6', effort: 'high' } }
    }
    if (m === 'model.options') return {
      model: 'anthropic/claude-opus-4-6', provider: 'openrouter',
      providers: [
        { slug: 'openrouter', name: 'OpenRouter', provider_type: 'openrouter', configured_model: 'anthropic/claude-opus-4-6', is_current: true },
        { slug: 'qwen-plan', name: 'QwenPlan', provider_type: 'openai', configured_model: 'qwen3-coder', is_current: false }
      ]
    }
    if (m === 'model.models') return p.profile_name === 'qwen-plan' ? { models: ['qwen3-coder', 'qwen3-max'], source: 'remote' } : { models: ['anthropic/claude-opus-4-6', 'anthropic/claude-sonnet-4-6'], source: 'remote' }
    return undefined
  }, { width: 120, height: 32 })
  await run(async ({ screen }) => {
    expectFrame(await waitForFrame(screen, 'Local MacBook Superagent online.'), ['Superagent · demo-host', 'openrouter/anthropic/claude-opus-4-6 · high', 'Local MacBook Superagent online.'])
    await pressKeys(screen, [{ type: '/model' }, 'RETURN'])
    expectFrame(await waitForFrame(screen, 'anthropic/claude-sonnet-4-6'), ['XERXES Model (Local)', 'OpenRouter', 'QwenPlan', 'anthropic/claude-sonnet-4-6', '(superagent)', 'Ctrl+E'], ['Claude-ACP', '(session)'])
    await pressKeys(screen, [{ arrow: 'right' }, { arrow: 'down' }, 'RETURN'])
    const updated = await waitForFrame(screen, 'XERXES model set to openrouter/anthropic/claude-sonnet-4-6.')
    expect(savedConfigs).toHaveLength(1)
    expect(savedConfigs[0]).toMatchObject({ profile: 'openrouter', model: 'anthropic/claude-sonnet-4-6' })
    expectFrame(updated, ['openrouter/anthropic/claude-sonnet-4-6', 'XERXES model set to openrouter/anthropic/claude-sonnet-4-6.'])
    expect(getOverlayState().superagent).toBe(true)
  })
})

it('dedupes profile/model prefixes, strips .local from hostname, trims leading whitespace, and renders crisp header/tab/composer hierarchy', async () => {
  expect(formatSuperagentModelLabel('claude-code', 'claude-code/opus')).toBe('claude-code/opus')
  expect(formatSuperagentModelLabel('openrouter', 'anthropic/claude-opus-4-6')).toBe('openrouter/anthropic/claude-opus-4-6')
  expect(cleanLocalHostname('demo-host-Pro.local')).toBe('demo-host-Pro')
  const { run } = openLocal('sess-clean', m => m === 'superagent.open' ? openReply({
    messages: [{ id: 'u1', role: 'user', text: '  hey', created_at: 1700000000000 }, { id: 'x1', role: 'xerxes', text: '\n  Hey! Ready to help.', created_at: 1700000001000 }],
    workspaces: [BASE_WS]
  }) : undefined, { width: 120, height: 28 })
  await run(async ({ screen }) => {
    expectFrame(await waitForFrame(screen, 'Hey! Ready to help.'), [
      'Superagent · demo-host-Pro', 'claude-code/opus · high', '● Chat', '2 Satraps', '3 Jobs',
      '4 Memory & Watches', '5 Inbox', '6 Fleet (1)', '> hey', 'Hey! Ready to help.', '> Ask anything, or / for commands', 'local · claude-code/opus · high'
    ], ['✦ XERXES', 'demo-host-Pro.local', 'claude-code/claude-code/opus', /^\s*You\s*$/m])
  })
})

it('renders animated BrailleSpinner + ShimmerText when working (even with empty steps), streams live steps, cancels on Esc, and has zero static ⣿ glyphs', async () => {
  expect(readFileSync(fileURLToPath(new URL('../opentui/superagentOverlay.tsx', import.meta.url)), 'utf8')).not.toContain('⣿')
  expect([formatElapsedSeconds(0), formatElapsedSeconds(3), formatElapsedSeconds(72)]).toEqual(['0s', '3s', '1m 12s'])
  let cancelCount = 0
  const { run } = openLocal('sess-live', m => {
    if (m === 'superagent.open') return openReply({ messages: [{ id: 'u1', role: 'user', text: 'Check why CI is slow', created_at: 1700000000000 }], working: true })
    if (m === 'superagent.cancel') { cancelCount += 1; return { ok: true, cancelled: true } }
    return undefined
  }, { width: 120, height: 28 })
  await run(async ({ screen }) => {
    expectFrame(await waitForFrame(screen, 'Thinking…'), ['> Check why CI is slow', 'Thinking…', 'working', 'Esc stop', /[⣿⣷⣯⣟⡿⢿⣻⣽]/])
    act(() => {
      handleLocalSuperagentEvent({ kind: 'step', step: { text: 'Reading workspace state', at: 1700000001000 } })
      handleLocalSuperagentEvent({ kind: 'step', step: { text: 'Inspecting git status…', at: 1700000002000 } })
    })
    expectFrame(await waitForFrame(screen, 'Inspecting git status…'), ['● Reading workspace state', 'Inspecting git status…'])
    await pressEscape(screen)
    const idle = await waitForFrame(screen, 'Esc close')
    expect(cancelCount).toBe(1)
    expect(getOverlayState().superagent).toBe(true)
    expectFrame(idle, ['Esc close'], ['Thinking…'])
  })
})

it('opens Local Effort Picker on /effort and Ctrl+E from local /model, queries reasoning_levels, and saves via superagent.config', async () => {
  const savedConfigs: Array<Record<string, unknown>> = [], queriedMethods: string[] = []
  let currentEffort: string | null = 'high'
  const { run } = openLocal('sess-effort', (m, p) => {
    queriedMethods.push(m)
    if (m === 'superagent.open') return openReply({ config: { profile: 'openrouter', model: 'anthropic/claude-opus-4-6', effort: currentEffort }, messages: [{ id: 'm1', role: 'xerxes', text: 'Ready.', created_at: 1700000000000 }] })
    if (m === 'model.options') return { model: 'anthropic/claude-opus-4-6', provider: 'openrouter', providers: [{ slug: 'openrouter', name: 'OpenRouter', provider_type: 'openrouter', configured_model: 'anthropic/claude-opus-4-6', is_current: true }] }
    if (m === 'model.models') return { models: ['anthropic/claude-opus-4-6'], source: 'remote' }
    if (m === 'reasoning_levels') return { ok: true, current: currentEffort ?? '', default: 'medium', levels: [{ effort: 'low', description: 'Fast light reasoning' }, { effort: 'medium', description: 'Balanced reasoning' }, { effort: 'high', description: 'Deep reasoning' }] }
    if (m === 'superagent.config') {
      if (p.profile || p.model || 'effort' in p) { savedConfigs.push(p); currentEffort = (p.effort ?? null) as string | null }
      return { ok: true, config: { profile: String(p.profile ?? 'openrouter'), model: String(p.model ?? 'anthropic/claude-opus-4-6'), effort: currentEffort } }
    }
    return undefined
  })
  await run(async ({ screen }) => {
    await waitForFrame(screen, 'Ready.')
    await pressKeys(screen, [{ type: '/model' }, 'RETURN'])
    await waitForFrame(screen, 'XERXES Model (Local)')
    await pressKey(screen, 'e', { ctrl: true })
    const effortFrame = await waitForFrame(screen, 'Balanced reasoning')
    expect(queriedMethods).toContain('reasoning_levels')
    expectFrame(effortFrame, ['Thinking Effort (Local)', 'default', 'Provider default (medium)', 'low', 'medium', 'high ●'])
    await pressKeys(screen, [{ arrow: 'up' }, 'RETURN'])
    const saved = await waitForFrame(screen, 'XERXES effort set to medium.')
    expect(savedConfigs).toHaveLength(1)
    expect(savedConfigs[0]).toMatchObject({ profile: 'openrouter', model: 'anthropic/claude-opus-4-6', effort: 'medium' })
    expectFrame(saved, ['openrouter/anthropic/claude-opus-4-6 · medium'])
    expect(getOverlayState().superagent).toBe(true)
  })
})

it('renders clickable [Confirm]/[Cancel] on pending cards, compact 1-line settled cards (capped to 2), and clean warning system notices', async () => {
  setSuperagentOpener(() => new Promise(() => {}))
  patchOverlayState({ superagent: true })
  const base = liveView()
  const viewWithCards: SuperagentView = {
    ...base,
    hub: { ...base.hub, supervisor: {
      ...base.hub.supervisor,
      messages: [...base.hub.supervisor.messages, { id: 'sys-warn', role: 'system', text: 'Autopilot needs you: the outcome is unknown.', at: '2026-12-07T10:00:06.000Z', source: 'system' }],
      confirmations: [
        { id: 's0', tool: 'old.dropped', summary: 'Should be trimmed beyond 2 settled', targets: ['ws-old'], state: 'expired' },
        { id: 's1', tool: 'task.start', summary: 'First settled summary', targets: ['ws-a'], state: 'failed', message: 'Long raw error paragraph that must not dump below replies' },
        { id: 's2', tool: 'task.steer', summary: 'Steer build task', targets: ['ws-a'], state: 'confirmed' },
        { id: 'p1', tool: 'git.push', summary: 'Push release branch', targets: ['origin/main'], state: 'pending' }
      ]
    } }
  }
  await withScreen(<SuperagentOverlay t={DARK_THEME} />, async ({ screen }) => {
    act(() => $superagent.set(viewWithCards))
    expectFrame(await waitForFrame(screen, '[Confirm]'), [
      '· Autopilot needs you: the outcome is unknown.', '✗ failed · task.start', '✓ confirmed · task.steer',
      '◆ Needs your OK', 'git.push · Push release branch', '[Confirm]', '[Cancel]'
    ], ['old.dropped', 'Long raw error paragraph'])
  }, { width: 120, height: 30 })
})

it('progressively sheds header/footer metadata at 84x26 with zero middle-ellipsis truncation', async () => {
  const { run } = openLocal('sess-compact', m => m === 'superagent.open' ? openReply({
    messages: [{ id: 'u1', role: 'user', text: 'Summarize the repo status', created_at: 1700000000000 }, { id: 'x1', role: 'xerxes', text: 'All checks are green across 168 UI test suites.', created_at: 1700000001000 }],
    confirmations: [{ id: 'p1', tool: 'task.start', summary: 'Run overnight benchmark', targets: ['ws-local'], state: 'pending', expires_at: 1700000600000 }],
    workspaces: [BASE_WS], autopilot: { enabled: true, mode: 'observe' }
  }) : undefined, { width: 84, height: 26 })
  await run(async ({ screen }) => {
    expectFrame(await waitForFrame(screen, 'All checks are green'), ['Superagent · demo-host-Pro', '● ready', 'claude-code/opus', 'Enter send', 'Esc close'], ['...'])
  })
})

it('renders live SuperagentSessionRoster on Chat (working shimmer, waiting, done, failed, overflow) and hides cleanly when empty, including 84x26', async () => {
  const taskRow = (id: string, title: string, status: 'working' | 'waiting' | 'failed' | 'idle', relation: 'started' | 'steered' | 'job', idx: number, extra: Record<string, unknown> = {}) => ({
    id, workspace_id: 'ws-local', workspace_label: 'Demo Workspace', title, status, model: 'claude-code/opus',
    active_subagents: 0, total_subagents: 0, pending_count: 0, updated_at: `2026-12-08T01:4${idx}:00Z`,
    relation, touched_at: 1700000000000 + idx * 10000, ...extra
  })
  const { request, run } = openLocal('sess-roster', m => m === 'superagent.open' ? openReply({
    messages: [{ id: 'u1', role: 'user', text: 'Kick off parallel research', created_at: 1700000000000 }, { id: 'x1', role: 'xerxes', text: 'Started your research sessions.', created_at: 1700000001000 }],
    workspaces: [{ ...BASE_WS, session_count: 5 }], tasks: []
  }) : undefined, { width: 140, height: 32 })
  await run(async ({ screen }) => {
    expectFrame(await waitForFrame(screen, 'Started your research sessions.'), [], ['6 · Fleet'])
    act(() => handleLocalSuperagentEvent({ kind: 'tasks', tasks: [
      taskRow('a1b2c3d49999', 'Research Bun SQLite WAL', 'working', 'started', 5, { activity: 'DuckDuckGoSearch', active_subagents: 2, total_subagents: 2 }),
      taskRow('b2c3d4e50000', 'Approve prod deploy', 'waiting', 'steered', 4, { pending_count: 1 }),
      taskRow('c3d4e5f60000', 'Broken build check', 'failed', 'job', 3),
      taskRow('d4e5f6070000', 'Benchmark suite', 'idle', 'started', 2),
      taskRow('e5f607180000', 'Fifth overflow session', 'idle', 'started', 1)
    ] }))
    expectFrame(await waitForFrame(screen, 'Research Bun SQLite WAL'), [
      'Sessions', '1 working · 1 waiting', '6 · Fleet', /[⣿⣷⣯⣟⡿⢿⣻⣽]\s+Research Bun SQLite WAL/,
      'a1b2c3d4 · started · DuckDuckGoSearch · opus · 2 agents', '◆ Approve prod deploy · b2c3d4e5 · steered · needs approval',
      '✗ Broken build check · c3d4e5f6 · job · failed', '● Benchmark suite · d4e5f607 · started · done', '+1 more · press 6 for Fleet'
    ])
    await pressKeys(screen, ['TAB', '6'])
    expectFrame(await waitForFrame(screen, '[started]'), ['[started]', 'Research Bun SQLite WAL', 'Benchmark suite'])
  })
  act(() => $superagent.set({ ...$superagent.get(), pane: 'chat' }))
  await withGateway(<SuperagentOverlay t={DARK_THEME} />, async ({ screen }) => {
    expectFrame(await waitForFrame(screen, 'Sessions'), ['Sessions', '1 working · 1 waiting', 'Esc close'], ['...'])
  }, { request, width: 84, height: 26 })
})

it('renders a quiet · update separator between consecutive xerxes replies but not between normal user -> xerxes turns', async () => {
  setSuperagentOpener(() => new Promise(() => {}))
  patchOverlayState({ superagent: true })
  const base = liveView()
  await withScreen(<SuperagentOverlay t={DARK_THEME} />, async ({ screen }) => {
    act(() => $superagent.set(base))
    expectFrame(await waitForFrame(screen, 'Two tasks are running'), [], ['· update'])
    const wakeAt = new Date(2026, 11, 8, 9, 5, 0).toISOString()
    act(() => $superagent.set({ ...base, hub: { ...base.hub, supervisor: { ...base.hub.supervisor, messages: [...base.hub.supervisor.messages, { id: 'm3', role: 'xerxes', text: 'Follow-up wake summary arrived.', at: wakeAt, source: 'text' }] } } }))
    const wakeFrame = await waitForFrame(screen, 'Follow-up wake summary arrived.')
    expect(wakeFrame).toContain('· update · 09:05')
    expect(wakeFrame.split('· update').length - 1).toBe(1)
  }, { width: 100, height: 28 })
})

it('collapses consecutive tool calls into Used N tools, merges running->error by id without duplicates, and renders clean say narration', async () => {
  const { run } = openLocal('sess-compact-tools', m => m === 'superagent.open' ? openReply({ messages: [{ id: 'u1', role: 'user', text: 'Audit DemoProject releases', created_at: 1700000000000 }], working: true }) : undefined)
  await run(async ({ screen }) => {
    await waitForFrame(screen, 'Thinking…')
    act(() => {
      handleLocalSuperagentEvent({ kind: 'step', step: { id: 'gh-err', kind: 'tool', tool: 'github_read', text: 'GitHub demo-account/DemoProject (issues)', state: 'running', at: 1700000001000 } })
      handleLocalSuperagentEvent({ kind: 'step', step: { id: 'gh-err', kind: 'tool', tool: 'github_read', text: 'GitHub demo-account/DemoProject (issues)', state: 'error', at: 1700000001500 } })
      handleLocalSuperagentEvent({ kind: 'step', step: { id: 'say-mid', kind: 'say', text: 'Gathering web references instead.', state: 'done', at: 1700000002000 } })
      for (let i = 1; i <= 5; i++) handleLocalSuperagentEvent({ kind: 'step', step: { id: `wf-${i}`, kind: 'tool', tool: 'web_fetch', text: `Fetching page ${i}`, state: 'done', at: 1700000002000 + i * 100 } })
      for (let i = 1; i <= 2; i++) handleLocalSuperagentEvent({ kind: 'step', step: { id: `ws-${i}`, kind: 'tool', tool: 'web_search', text: `Searching web: "q${i}"`, state: 'done', at: 1700000003000 + i * 100 } })
      handleLocalSuperagentEvent({ kind: 'step', step: { id: 'live-1', kind: 'tool', tool: 'web_fetch', text: 'Fetching github.com/demo-account/DemoProject', state: 'running', at: 1700000004000 } })
    })
    const frame = await waitForFrame(screen, 'Used 7 tools (fetch ×5 · search ×2)')
    expect(frame.split('GitHub demo-account/DemoProject (issues)').length - 1).toBe(1)
    expectFrame(frame, ['● GitHub demo-account/DemoProject (issues) (failed)', 'Gathering web references instead.', '● Used 7 tools (fetch ×5 · search ×2)', /[⣿⣷⣯⣟⡿⢿⣻⣽]\s+Fetching github\.com\/demo-account\/DemoProject/], ['● Gathering web references instead.', 'Fetching page 1'])
    act(() => handleLocalSuperagentEvent({ kind: 'step', step: { id: 'live-1', kind: 'tool', tool: 'web_fetch', text: 'Fetching github.com/demo-account/DemoProject', state: 'done', at: 1700000005000 } }))
    expectFrame(await waitForFrame(screen, 'Used 8 tools (fetch ×6 · search ×2)'), ['● Used 8 tools (fetch ×6 · search ×2)', 'Thinking…'])
  })
})

it('renders Multi-Dot Agents tab, World Watchers, Proactive Inbox with live unread badge, /agent switching, and 84x26 zero-truncation', async () => {
  const controlCalls: Array<Record<string, unknown>> = [], openCalls: Array<Record<string, unknown>> = []
  const dotWire = {
    id: 'dot-ed', name: 'demo-project-watcher', charter: 'Monitor demo-account/DemoProject releases and summarize breaking changes', status: 'active' as const,
    workspace_id: 'ws-local', cadence_cron: '0 9 * * *', timezone: 'UTC', next_wake_at: 1700010000000, last_wake_at: 1700000000000,
    last_outcome: 'silent_noop' as const, last_summary: 'No new release since v0.1.5', silent_ticks: 4, wake_count: 6, depth: 1, memory_count: 3
  }
  let inboxItems = [{ id: 'in-1', dot_id: 'dot-ed', dot_name: 'demo-project-watcher', kind: 'briefing' as const, title: 'Morning DemoProject digest', body: 'Zero regressions across 12 TPU benchmark suites.', read: false, created_at: 1700000005000 }]
  const { request, run } = openLocal('sess-cockpit', (m, p) => {
    if (m === 'superagent.open') {
      openCalls.push(p)
      const isDot = p.dot_id === 'dot-ed'
      return openReply({
        messages: [{ id: isDot ? 'dot-m1' : 'main-m1', role: 'xerxes', text: isDot ? 'DemoProject watcher online.' : 'Main Superagent online.', created_at: 1700000000000 }],
        workspaces: [BASE_WS], dots: [dotWire], active_dot: isDot ? dotWire : null, inbox_unread: inboxItems.filter(i => !i.read).length
      })
    }
    if (m === 'superagent.list') {
      if (p.kind === 'dots') return { ok: true, dots: [dotWire] }
      if (p.kind === 'memory') return { ok: true, entries: [] }
      if (p.kind === 'schedules') return { ok: true, schedules: [] }
      if (p.kind === 'watches') return { ok: true, watches: [{ id: 'w-gh-1', dot_id: 'dot-ed', name: 'DemoProject Releases', kind: 'github', target: 'demo-account/DemoProject', view: 'releases', interval_seconds: 900, enabled: true, last_checked_at: 1700000000000, last_changed_at: 1700000000000, change_count: 2, last_preview: 'v0.1.5 published', last_error: null }] }
      if (p.kind === 'inbox') return { ok: true, items: inboxItems, unread_count: inboxItems.filter(i => !i.read).length }
    }
    if (m === 'superagent.control') {
      controlCalls.push(p)
      if (p.inbox_read === 'all') { inboxItems = inboxItems.map(i => ({ ...i, read: true })); return { ok: true, unread_count: 0 } }
    }
    return undefined
  }, { width: 130, height: 32 })
  await run(async ({ screen }) => {
    expectFrame(await waitForFrame(screen, 'Main Superagent online.'), ['2 Satraps (1)', '5 Inbox (1)'])
    await pressKeys(screen, ['TAB', '2'])
    expectFrame(await waitForFrame(screen, 'demo-project-watcher'), ['Satraps (Persistent Agents)', 'demo-project-watcher', '4 quiet · 6 wakes', '[Chat]', '[Pause]', '[Wake]'])
    await pressKeys(screen, [{ arrow: 'down' }, 'RETURN'])
    expectFrame(await waitForFrame(screen, 'DemoProject watcher online.'), ['Superagent › demo-project-watcher (/agent main)'])
    expect(openCalls.some(p => p.dot_id === 'dot-ed')).toBe(true)
    await pressKeys(screen, ['TAB', '4'])
    expectFrame(await waitForFrame(screen, 'World Watchers'), ['github · demo-account/DemoProject (releases)', '2 changes', '[Check]'])
    await pressKey(screen, '5')
    expectFrame(await waitForFrame(screen, 'Morning DemoProject digest'), ['[briefing]', '[Mark all read]', '[Mark read]'])
    act(() => handleLocalSuperagentEvent({ kind: 'inbox', item: { id: 'in-2', dot_id: 'dot-ed', dot_name: 'demo-project-watcher', kind: 'alert', title: 'v0.1.6 tag detected', body: 'New release tag pushed', read: false, created_at: 1700000010000 }, unread_count: 2 }))
    expectFrame(await waitForFrame(screen, 'v0.1.6 tag detected'), ['● Inbox (2)', '[alert]'])
    await pressKey(screen, 'm')
    expectFrame(await waitForFrame(screen, '0 unread'), [], ['[Mark all read]'])
    expect(controlCalls.some(c => c.inbox_read === 'all')).toBe(true)
    const longTailMarker = 'UNIQUE_LONG_BODY_TAIL_987654321'
    act(() => handleLocalSuperagentEvent({ kind: 'inbox', item: { id: 'in-long', dot_id: 'superagent', dot_name: 'superagent', kind: 'result', title: 'Long plan artifact', body: `**Goal:** ${'Detailed strategy step. '.repeat(12)}\n\n## Final milestone\n${longTailMarker}`, read: false, created_at: 1700000020000 }, unread_count: 1 }))
    expectFrame(await waitForFrame(screen, 'Long plan artifact'), ['[Open]'], [longTailMarker])
    await pressKey(screen, 'RETURN')
    expectFrame(await waitForFrame(screen, longTailMarker), ['← Back to Inbox', 'Long plan artifact', longTailMarker])
    await pressEscape(screen)
    expectFrame(await waitForFrame(screen, 'Proactive Inbox'), ['Long plan artifact'])
  })
  act(() => $superagent.set({ ...$superagent.get(), pane: 'chat' }))
  await withGateway(<SuperagentOverlay t={DARK_THEME} />, async ({ screen }) => {
    expectFrame(await waitForFrame(screen, 'Superagent › demo-project-watcher'), ['● Chat', '2 Satraps', '5 Inbox', '6 Fleet', 'Esc close'], ['...'])
  }, { request, width: 84, height: 26 })
})
