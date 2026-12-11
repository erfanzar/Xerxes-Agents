// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

import { testRender } from '@opentui/react/test-utils'
import { act } from 'react'
import { afterEach, expect, it, vi } from 'vitest'

import { initialHubState } from '../../client/hubStore.js'
import { GatewayProvider } from '../app/gatewayContext.js'
import type { GatewayServices } from '../app/interfaces.js'
import { getOverlayState, patchOverlayState, resetOverlayState } from '../app/overlayStore.js'
import type { GatewayClient } from '../gatewayClient.js'
import { formatElapsedSeconds, SuperagentOverlay } from '../opentui/superagentOverlay.js'
import { jobStatusLabel, parseSuperagentJobs } from '../superagent/jobs.js'
import {
  $superagent,
  bindLocalSuperagentGateway,
  cleanLocalHostname,
  disposeSuperagent,
  formatSuperagentModelLabel,
  handleLocalSuperagentEvent,
  setSuperagentOpener,
  type SuperagentView
} from '../superagent/superagentSession.js'
import { DARK_THEME } from '../theme.js'

afterEach(() => {
  bindLocalSuperagentGateway(undefined)
  setSuperagentOpener(undefined)
  disposeSuperagent()
  resetOverlayState()
})

async function waitForFrame(
  screen: Awaited<ReturnType<typeof testRender>>,
  expected: string | ((frame: string) => boolean),
  timeoutMs = 2_000
): Promise<string> {
  const match = typeof expected === 'string' ? (frame: string) => frame.includes(expected) : expected
  const deadline = Date.now() + timeoutMs
  let frame = ''
  do {
    await act(async () => { await Bun.sleep(20) })
    await screen.flush()
    frame = screen.captureCharFrame()
  } while (!match(frame) && Date.now() < deadline)
  return frame
}

function liveView(): SuperagentView {
  const base = initialHubState()
  return {
    phase: 'open',
    hub: {
      ...base,
      connection: { state: 'live' },
      supervisor: {
        ...base.supervisor,
        phase: 'ready',
        messages: [
          { id: 'm1', role: 'user', text: 'How are my tasks?', at: '2026-12-07T10:00:00.000Z', source: 'text' },
          { id: 'm2', role: 'xerxes', text: 'Two tasks are running and one waits on you.', at: '2026-12-07T10:00:05.000Z', source: 'text' }
        ],
        confirmations: [{ id: 'c1', tool: 'task.stop', summary: 'Stop the build task', targets: ['ws-a'], state: 'pending' }]
      }
    }
  }
}

it.each([[80, 24], [160, 48]])('renders the superagent chat with messages and a pending card at %ix%i', async (width, height) => {
  // The opener never settles: the test drives the view directly, with no network.
  setSuperagentOpener(() => new Promise(() => {}))
  patchOverlayState({ superagent: true })
  const screen = await testRender(<SuperagentOverlay t={DARK_THEME} />, { width, height })
  try {
    await screen.flush()
    act(() => $superagent.set(liveView()))
    const frame = await waitForFrame(screen, 'Two tasks are running')
    expect(frame).toContain('Superagent')
    expect(frame).toContain('How are my tasks?')
    expect(frame).toContain('Two tasks are running')
    expect(frame).toContain('Needs your OK')
    expect(frame).toContain('Esc')
  } finally { act(() => screen.renderer.destroy()) }
})

it('shows the failure reason and closes on Escape', async () => {
  setSuperagentOpener(async () => ({ error: 'No Hub is set up yet.' }))
  patchOverlayState({ superagent: true })
  const screen = await testRender(<SuperagentOverlay t={DARK_THEME} />, { width: 80, height: 24 })
  try {
    const frame = await waitForFrame(screen, 'No Hub is set up yet.')
    expect(frame).toContain('No Hub is set up yet.')
    act(() => screen.mockInput.pressKey('ESCAPE'))
    await vi.waitFor(async () => { await screen.flush(); expect(getOverlayState().superagent).toBe(false) })
  } finally { act(() => screen.renderer.destroy()) }
})

const JOBS_REPLY = {
  jobs: [
    { id: 'job-1', workspace_id: 'w1', objective: 'Fix the flaky login test', criteria: ['login.test.ts passes 5 runs'], status: 'running',
      attempt: 2, max_attempts: 3, strategy: 'stronger_model', task_id: 'task-9', verifier_task_id: null,
      evidence: [{ attempt: 1, verdict: 'retry', summary: 'still red on run 3', at: '2026-12-07T10:00:00.000Z' }], updated_at: '2026-12-07T10:01:00.000Z' },
    { id: 'job-2', workspace_id: 'w1', objective: 'Bump the docs', criteria: ['docs build'], status: 'escalated',
      attempt: 3, max_attempts: 3, strategy: 'ask_owner', task_id: null, verifier_task_id: null, evidence: [], updated_at: '2026-12-07T09:00:00.000Z' },
    { id: 'bad', status: 'running' },
  ],
}

it('parses the jobs list, drops malformed rows and labels status', () => {
  const jobs = parseSuperagentJobs(JOBS_REPLY)
  expect(jobs.map(job => job.id)).toEqual(['job-1', 'job-2'])
  expect(jobs[0]?.evidence[0]?.verdict).toBe('retry')
  expect(jobStatusLabel(jobs[0]!)).toBe('working · attempt 2/3')
  expect(jobStatusLabel(jobs[1]!)).toBe('needs you')
  expect(() => parseSuperagentJobs({ nope: true })).toThrow('cannot read')
})

it.each([[80, 24], [160, 48]])('o in browse mode shows the Jobs pane at %ix%i', async (width, height) => {
  setSuperagentOpener(() => new Promise(() => {}))
  patchOverlayState({ superagent: true })
  const screen = await testRender(<SuperagentOverlay t={DARK_THEME} />, { width, height })
  try {
    await screen.flush()
    act(() => $superagent.set({ ...liveView(), jobs: { phase: 'ready', list: parseSuperagentJobs(JOBS_REPLY) } }))
    await screen.flush()
    act(() => screen.mockInput.pressKey('TAB'))
    await screen.flush()
    act(() => screen.mockInput.pressKey('o'))
    await vi.waitFor(async () => {
      await act(async () => { await Bun.sleep(20) })
      await screen.flush()
      const frame = screen.captureCharFrame()
      expect(frame).toContain('Jobs')
      expect(frame).toContain('Fix the flaky login test')
      expect(frame).toContain('working · attempt 2/3')
    })
    const frame = screen.captureCharFrame()
    expect(frame).toContain('needs you')
    if (height >= 40) expect(frame).toContain('still red on run 3')
  } finally { act(() => screen.renderer.destroy()) }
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
        'ws-a': {
          id: 'ws-a',
          label: 'Backend API',
          health: 'online',
          models: [{ profile: 'cc', model: 'claude-opus-4-6', label: 'Opus 4.6' }],
          efforts: ['high']
        },
        'ws-b': {
          id: 'ws-b',
          label: 'Mobile App',
          health: 'stale',
          readOnly: true,
          models: [],
          efforts: []
        }
      },
      tasks: {
        'ws-a:t1': {
          workspaceId: 'ws-a',
          id: 't1',
          title: 'Refactor auth middleware',
          status: 'working',
          model: 'claude-opus-4-6',
          goalSummary: '',
          pendingCount: 1,
          interactionIds: ['i1'],
          agents: { total: 2, active: 1 },
          updatedAt: '2026-12-07T10:00:00Z',
          stale: false,
          interrupted: false,
          activity: { kind: 'thinking' }
        }
      }
    },
    jobs: {
      phase: 'ready',
      list: parseSuperagentJobs({
        jobs: [
          {
            id: 'job-dag-1',
            workspace_id: 'ws-a',
            objective: 'Deploy verified auth patch',
            criteria: ['integration suite passes'],
            status: 'open',
            attempt: 1,
            max_attempts: 3,
            strategy: 'default',
            task_id: null,
            verifier_task_id: null,
            evidence: [],
            updated_at: '2026-12-07T10:00:00Z',
            depends_on: ['job-0'],
            blocked_by: ['job-0'],
            runtime: 'claude-code',
            model: 'claude-opus-4-6',
            artifacts: [
              { label: 'audit-report', summary: 'Zero critical findings across auth routes', path: 'docs/audit.md' },
              { label: 'bench-log', summary: 'p99 latency unchanged' }
            ]
          }
        ]
      })
    },
    memory: {
      phase: 'ready',
      list: [
        { key: 'ci-policy', kind: 'playbook', text: 'Always run bun run verify before tagging.', tags: ['ci'], workspaceHint: 'ws-a' }
      ]
    },
    schedules: {
      phase: 'unsupported',
      list: []
    }
  }

  const screen = await testRender(<SuperagentOverlay t={DARK_THEME} />, { width: 120, height: 32 })
  try {
    await screen.flush()
    act(() => $superagent.set(richView))
    await screen.flush()

    // Tab enters browse mode; 3 switches to Jobs tab with DAG badges, runtime/model, and artifacts.
    act(() => screen.mockInput.pressKey('TAB'))
    await screen.flush()
    act(() => screen.mockInput.pressKey('3'))
    await act(async () => { await Bun.sleep(20) })
    await screen.flush()
    // Re-seed ready jobs after loadSuperagentJobs() (which marks offline because opener never resolved).
    act(() => $superagent.set({ ...richView, pane: 'jobs' }))
    await screen.flush()
    const jobsFrame = screen.captureCharFrame()
    expect(jobsFrame).toContain('Deploy verified auth patch')
    expect(jobsFrame).toContain('[claude-code (claude-opus-4-6)]')
    expect(jobsFrame).toContain('blocked by job-0')
    expect(jobsFrame).toContain('artifacts (2): audit-report (docs/audit.md) · bench-log')
    expect(jobsFrame).toContain('Zero critical findings across auth routes')

    // 4 switches to Memory & Watches tab (populated memory + graceful unsupported schedules).
    act(() => screen.mockInput.pressKey('4'))
    await act(async () => { await Bun.sleep(20) })
    act(() => $superagent.set({ ...richView, pane: 'memory' }))
    await screen.flush()
    const memoryFrame = screen.captureCharFrame()
    expect(memoryFrame).toContain('Operator Memory')
    expect(memoryFrame).toContain('[playbook] ci-policy')
    expect(memoryFrame).toContain('Always run bun run verify before tagging.')
    expect(memoryFrame).toContain('Recurring schedules are not supported by this Hub version.')

    // 6 switches to Fleet tab showing connected workspaces, health, and active tasks.
    act(() => screen.mockInput.pressKey('6'))
    await screen.flush()
    const fleetFrame = screen.captureCharFrame()
    expect(fleetFrame).toContain('2 workspaces · 1 active / 1 task')
    expect(fleetFrame).toContain('Backend API (ws-a)')
    expect(fleetFrame).toContain('1 models')
    expect(fleetFrame).toContain('Refactor auth middleware')
    expect(fleetFrame).toContain('Mobile App (ws-b)')
    expect(fleetFrame).toContain('read-only')
  } finally { act(() => screen.renderer.destroy()) }
})

it('shows inline / slash autocomplete, actionable unconfigured model hint, and opens/saves/closes XERXES Model Picker', async () => {
  const savedCalls: Array<Record<string, unknown>> = []
  let statusCb: ((status: { state: 'live' }) => void) | undefined
  const fakeConnection = {
    connect: () => { statusCb?.({ state: 'live' }) },
    close: () => {},
    status: () => ({ state: 'live' as const }),
    helloInfo: () => ({ userId: 'owner-1' }),
    onStatus: (cb: (status: { state: 'live' }) => void) => { statusCb = cb; return () => {} },
    onNotice: () => () => {},
    subscribe: () => ({ dispose: () => {}, cursor: () => undefined }),
    request: async (method: string, params: Record<string, unknown> = {}) => {
      if (method === 'hub.inbox') return { self_user_id: 'owner-1', workspaces: [], tasks: [] }
      if (method === 'supervisor.thread.open') {
        return { thread_id: 'sup', messages: [], confirmations: [], working: false }
      }
      if (method === 'hub.machines.list') {
        return { machines: [{ id: 'm1', label: 'Mac Studio', health: 'online', read_only: false, models_supported: true, workspace_ids: [] }] }
      }
      if (method === 'supervisor.config.get') {
        return { status: 'unconfigured', can_edit: true }
      }
      if (method === 'supervisor.config.options') {
        return {
          machine_id: 'm1',
          profiles: [{ name: 'cc', label: 'Claude Code', provider: 'anthropic', default_model: 'claude-opus-4-6' }],
          profile: 'cc',
          models: [
            { id: 'claude-opus-4-6', label: 'Claude Opus 4.6' },
            { id: 'claude-sonnet-4-6', label: 'Claude Sonnet 4.6' }
          ],
          model: 'claude-opus-4-6',
          efforts: [{ effort: 'low' }, { effort: 'high' }],
          default_effort: 'high'
        }
      }
      if (method === 'supervisor.config.set') {
        savedCalls.push(params)
        return {
          status: 'configured',
          can_edit: true,
          config: { machine_id: 'm1', machine_label: 'Mac Studio', profile: 'cc', model: params.model, effort: params.effort ?? null }
        }
      }
      if (method === 'supervisor.autopilot.get') return { can_edit: true, workspaces: [] }
      if (method === 'supervisor.control.get') {
        return { control: { revision: 1, paused: false, killed: false, limits: {} }, usage: { actions: 0, wakes: 0, modelCalls: 0, tokens: null, usd: null } }
      }
      return { ok: true }
    }
  }

  setSuperagentOpener(async () => ({
    connection: fakeConnection as never,
    offlineReason: () => undefined,
    dispose: () => {}
  }))
  patchOverlayState({ superagent: true })

  const screen = await testRender(<SuperagentOverlay t={DARK_THEME} />, { width: 120, height: 34 })
  try {
    const initialFrame = await waitForFrame(screen, "Type /model to pick XERXES's model right here.")
    expect(initialFrame).toContain('no model · type /model')
    expect(initialFrame).toContain("Type /model to pick XERXES's model right here.")

    // Typing `/mo` displays the inline slash completion menu.
    await act(async () => { await screen.mockInput.typeText('/mo') })
    await screen.flush()
    const slashFrame = screen.captureCharFrame()
    expect(slashFrame).toContain('/model')
    expect(slashFrame).toContain('pick XERXES provider profile and model')

    // Pressing Enter runs `/model` and opens the inline XERXES Model Picker.
    act(() => screen.mockInput.pressEnter())
    const pickerFrame = await waitForFrame(screen, 'Claude Sonnet 4.6')
    expect(pickerFrame).toContain('XERXES Model')
    expect(pickerFrame).toContain('Mac Studio')
    expect(pickerFrame).toContain('Claude Code')
    expect(pickerFrame).toContain('Claude Opus 4.6')
    expect(pickerFrame).toContain('Claude Sonnet 4.6')

    // Esc closes the inline picker back to Chat WITHOUT closing the `/superagent` overlay!
    act(() => screen.mockInput.pressKey('ESCAPE'))
    const closedPickerFrame = await waitForFrame(screen, f => !f.includes('STEP 1 profile'))
    expect(getOverlayState().superagent).toBe(true)
    expect(closedPickerFrame).not.toContain('STEP 1 profile')

    // Re-open with `/model sonnet` (pre-filtered!) and press Enter to save Claude Sonnet 4.6.
    await act(async () => { await screen.mockInput.typeText('/model sonnet') })
    await screen.flush()
    act(() => screen.mockInput.pressEnter())
    const filteredFrame = await waitForFrame(screen, 'Claude Sonnet 4.6')
    expect(filteredFrame).toContain('Claude Sonnet 4.6')
    act(() => screen.mockInput.pressEnter())
    const afterSave = await waitForFrame(screen, 'XERXES model set to claude-sonnet-4-6')

    expect(savedCalls).toHaveLength(1)
    expect(savedCalls[0]).toMatchObject({ machine_id: 'm1', profile: 'cc', model: 'claude-sonnet-4-6' })
    expect(afterSave).toContain('claude-sonnet-4-6')
    expect(afterSave).toContain('XERXES model set to claude-sonnet-4-6')
  } finally { act(() => screen.renderer.destroy()) }
})

it('shows visible Machine strip with (this machine), jumps to local Mac on broken remote model, and resets profile on Tab switch', async () => {
  const optionRequests: Array<Record<string, unknown>> = []
  let statusCb: ((status: { state: 'live' }) => void) | undefined
  const fakeConnection = {
    connect: () => { statusCb?.({ state: 'live' }) },
    close: () => {},
    status: () => ({ state: 'live' as const }),
    helloInfo: () => ({ userId: 'owner-1' }),
    onStatus: (cb: (status: { state: 'live' }) => void) => { statusCb = cb; return () => {} },
    onNotice: () => () => {},
    subscribe: () => ({ dispose: () => {}, cursor: () => undefined }),
    request: async (method: string, params: Record<string, unknown> = {}) => {
      if (method === 'hub.inbox') return { self_user_id: 'owner-1', workspaces: [], tasks: [] }
      if (method === 'supervisor.thread.open') {
        return {
          thread_id: 'sup',
          messages: [{ id: 'err-1', role: 'system', text: 'XERXES could not reach its model: Not logged in', at: '2026-12-07T10:00:00Z', source: 'system' }],
          confirmations: [],
          working: false
        }
      }
      if (method === 'hub.machines.list') {
        return {
          machines: [
            { id: 'tpu-pod', label: 'prism-v5p-128_dev_1', health: 'online', read_only: false, models_supported: true, workspace_ids: [] },
            { id: 'local', label: 'Local Mac', health: 'online', read_only: false, models_supported: true, workspace_ids: [] }
          ]
        }
      }
      if (method === 'supervisor.config.get') {
        return {
          status: 'configured',
          can_edit: true,
          config: { machine_id: 'tpu-pod', machine_label: 'prism-v5p-128_dev_1', profile: 'remote-tpu-prof', model: 'remote-broken', effort: 'high' }
        }
      }
      if (method === 'supervisor.config.options') {
        optionRequests.push(params)
        if (params.machine_id === 'local') {
          return {
            machine_id: 'local',
            profiles: [
              { name: 'mac-kimi', label: 'Mac Kimi', provider: 'kimi', default_model: 'k3' },
              { name: 'mac-cc', label: 'Mac Claude', provider: 'anthropic', default_model: 'claude-opus-4-6' }
            ],
            profile: String(params.profile ?? 'mac-kimi'),
            models: [{ id: 'k3', label: 'K3 Local' }],
            model: 'k3',
            efforts: [],
            default_effort: null
          }
        }
        return {
          machine_id: 'tpu-pod',
          profiles: [{ name: 'remote-tpu-prof', label: 'TPU Profile', provider: 'anthropic', default_model: 'remote-broken' }],
          profile: 'remote-tpu-prof',
          models: [{ id: 'remote-broken', label: 'Remote Broken' }],
          model: 'remote-broken',
          efforts: [],
          default_effort: null
        }
      }
      if (method === 'supervisor.autopilot.get') return { can_edit: true, workspaces: [] }
      if (method === 'supervisor.control.get') {
        return { control: { revision: 1, paused: false, killed: false, limits: {} }, usage: { actions: 0, wakes: 0, modelCalls: 0, tokens: null, usd: null } }
      }
      return { ok: true }
    }
  }

  setSuperagentOpener(async () => ({
    connection: fakeConnection as never,
    offlineReason: () => undefined,
    dispose: () => {}
  }))
  patchOverlayState({ superagent: true })

  const screen = await testRender(<SuperagentOverlay t={DARK_THEME} />, { width: 130, height: 34 })
  try {
    const headerFrame = await waitForFrame(screen, '@prism-v5p-128_dev_1 (remote)')
    expect(headerFrame).toContain('@prism-v5p-128_dev_1 (remote)')

    // Open `/model`: because the remote model failed ("Not logged in"), picker auto-selects Local Mac (this machine)!
    await act(async () => { await screen.mockInput.typeText('/model') })
    await screen.flush()
    act(() => screen.mockInput.pressEnter())
    const localPickerFrame = await waitForFrame(screen, 'K3 Local')
    expect(localPickerFrame).toContain('Machine:')
    expect(localPickerFrame).toContain('Local Mac (this machine)')
    expect(localPickerFrame).toContain('prism-v5p-128_dev_1 (remote)')
    expect(localPickerFrame).toContain('Mac Kimi')
    expect(localPickerFrame).toContain('K3 Local')
    // Must never send stale remote profile name when requesting local machine options.
    expect(optionRequests.some(req => req.machine_id === 'local' && req.profile === 'remote-tpu-prof')).toBe(false)

    // Tab cycles to prism-v5p-128_dev_1 and resets profileName cleanly (never sending mac-kimi to tpu-pod).
    act(() => screen.mockInput.pressKey('TAB'))
    const remotePickerFrame = await waitForFrame(screen, 'TPU Profile')
    expect(remotePickerFrame).toContain('TPU Profile')
    expect(optionRequests.some(req => req.machine_id === 'tpu-pod' && req.profile === 'mac-kimi')).toBe(false)
  } finally { act(() => screen.renderer.destroy()) }
})

it('runs local-first by default and mounts the exact CLI ModelPicker with local profiles on /model', async () => {
  const savedConfigs: Array<Record<string, unknown>> = []
  const request = vi.fn(async (method: string, params: Record<string, unknown> = {}) => {
    if (method === 'superagent.open') {
      return {
        ok: true,
        hostname: 'Erfans-MacBook',
        config: { profile: 'openrouter', model: 'anthropic/claude-opus-4-6', effort: 'high' },
        messages: [{ id: 'm1', role: 'xerxes', text: 'Local MacBook Superagent online.', created_at: 1700000000000 }],
        confirmations: [],
        working: false,
        steps: [],
        workspaces: [{ id: 'ws-local', label: 'Xerxes-Agents', health: 'online', project_dir: '/repo', session_count: 1 }],
        autopilot: { enabled: false, mode: 'auto' },
        control: { revision: 1, paused: false, killed: false, limits: {}, usage: { actions: 0, wakes: 0, modelCalls: 0, tokens: null, usd: null } }
      }
    }
    if (method === 'superagent.config') {
      if (params.profile && params.model) {
        savedConfigs.push(params)
        return { ok: true, config: { profile: String(params.profile), model: String(params.model), effort: (params.effort ?? null) as string | null } }
      }
      return { ok: true, config: { profile: 'openrouter', model: 'anthropic/claude-opus-4-6', effort: 'high' } }
    }
    if (method === 'model.options') {
      return {
        model: 'anthropic/claude-opus-4-6',
        provider: 'openrouter',
        providers: [
          { slug: 'openrouter', name: 'OpenRouter', provider_type: 'openrouter', configured_model: 'anthropic/claude-opus-4-6', is_current: true },
          { slug: 'qwen-plan', name: 'QwenPlan', provider_type: 'openai', configured_model: 'qwen3-coder', is_current: false }
        ]
      }
    }
    if (method === 'model.models') {
      if (params.profile_name === 'qwen-plan') {
        return { models: ['qwen3-coder', 'qwen3-max'], source: 'remote' }
      }
      return { models: ['anthropic/claude-opus-4-6', 'anthropic/claude-sonnet-4-6'], source: 'remote' }
    }
    return { ok: true }
  })

  bindLocalSuperagentGateway({ request }, () => 'sess-local')
  patchOverlayState({ superagent: true })

  const services = {
    gw: { request } as unknown as GatewayClient,
    rpc: vi.fn()
  } as unknown as GatewayServices

  const screen = await testRender(
    <GatewayProvider value={services}>
      <SuperagentOverlay t={DARK_THEME} />
    </GatewayProvider>,
    { width: 120, height: 32 }
  )
  try {
    const homeFrame = await waitForFrame(screen, 'Local MacBook Superagent online.')
    expect(homeFrame).toContain('Superagent · Erfans-MacBook')
    expect(homeFrame).toContain('openrouter/anthropic/claude-opus-4-6 · high')
    expect(homeFrame).toContain('Local MacBook Superagent online.')

    // Open `/model` -> mounts the exact CLI 2-pane ModelPicker (hiding ACP rows) with all local profiles!
    await act(async () => { await screen.mockInput.typeText('/model') })
    await screen.flush()
    act(() => screen.mockInput.pressEnter())
    const pickerFrame = await waitForFrame(screen, 'anthropic/claude-sonnet-4-6')
    expect(pickerFrame).toContain('XERXES Model (Local)')
    expect(pickerFrame).toContain('OpenRouter')
    expect(pickerFrame).toContain('QwenPlan')
    expect(pickerFrame).not.toContain('Claude-ACP')
    expect(pickerFrame).toContain('anthropic/claude-sonnet-4-6')
    expect(pickerFrame).toContain('(superagent)')
    expect(pickerFrame).not.toContain('(session)')
    expect(pickerFrame).toContain('Ctrl+E')

    // Move into model pane, pick second model (claude-sonnet-4-6), and press Enter -> calls superagent.config!
    act(() => screen.mockInput.pressArrow('right'))
    await act(async () => { await Bun.sleep(10) })
    act(() => screen.mockInput.pressArrow('down'))
    await act(async () => { await Bun.sleep(10) })
    act(() => screen.mockInput.pressEnter())
    const updatedFrame = await waitForFrame(screen, 'XERXES model set to openrouter/anthropic/claude-sonnet-4-6.')

    expect(savedConfigs).toHaveLength(1)
    expect(savedConfigs[0]).toMatchObject({ profile: 'openrouter', model: 'anthropic/claude-sonnet-4-6' })
    expect(updatedFrame).toContain('openrouter/anthropic/claude-sonnet-4-6')
    expect(updatedFrame).toContain('XERXES model set to openrouter/anthropic/claude-sonnet-4-6.')
    expect(getOverlayState().superagent).toBe(true)
  } finally { act(() => screen.renderer.destroy()) }
})

it('dedupes profile/model prefixes, strips .local from hostname, trims leading whitespace, and renders crisp header/tab/composer hierarchy', async () => {
  expect(formatSuperagentModelLabel('claude-code', 'claude-code/opus')).toBe('claude-code/opus')
  expect(formatSuperagentModelLabel('openrouter', 'anthropic/claude-opus-4-6')).toBe('openrouter/anthropic/claude-opus-4-6')
  expect(cleanLocalHostname('Erfans-MacBook-Pro.local')).toBe('Erfans-MacBook-Pro')

  const request = vi.fn(async (method: string) => {
    if (method === 'superagent.open') {
      return {
        ok: true,
        hostname: 'Erfans-MacBook-Pro.local',
        config: { profile: 'claude-code', model: 'claude-code/opus', effort: 'high' },
        messages: [
          { id: 'u1', role: 'user', text: '  hey', created_at: 1700000000000 },
          { id: 'x1', role: 'xerxes', text: '\n  Hey! Ready to help.', created_at: 1700000001000 }
        ],
        confirmations: [],
        working: false,
        steps: [],
        workspaces: [{ id: 'ws-local', label: 'Xerxes-Agents', health: 'online', project_dir: '/repo', session_count: 1 }],
        autopilot: { enabled: false, mode: 'auto' },
        control: { revision: 1, paused: false, killed: false, limits: {}, usage: { actions: 0, wakes: 0, modelCalls: 0, tokens: null, usd: null } }
      }
    }
    return { ok: true }
  })

  bindLocalSuperagentGateway({ request }, () => 'sess-clean')
  patchOverlayState({ superagent: true })

  const services = {
    gw: { request } as unknown as GatewayClient,
    rpc: vi.fn()
  } as unknown as GatewayServices

  const screen = await testRender(
    <GatewayProvider value={services}>
      <SuperagentOverlay t={DARK_THEME} />
    </GatewayProvider>,
    { width: 120, height: 28 }
  )
  try {
    const frame = await waitForFrame(screen, 'Hey! Ready to help.')
    expect(frame).toContain('Superagent · Erfans-MacBook-Pro')
    expect(frame).not.toContain('✦ XERXES')
    expect(frame).not.toContain('Erfans-MacBook-Pro.local')
    expect(frame).toContain('claude-code/opus · high')
    expect(frame).not.toContain('claude-code/claude-code/opus')
    expect(frame).toContain('● Chat')
    expect(frame).toContain('2 Satraps')
    expect(frame).toContain('3 Jobs')
    expect(frame).toContain('4 Memory & Watches')
    expect(frame).toContain('5 Inbox')
    expect(frame).toContain('6 Fleet (1)')
    expect(frame).toContain('> hey')
    expect(frame).not.toMatch(/^\s*You\s*$/m)
    expect(frame).toContain('Hey! Ready to help.')
    expect(frame).toContain('> Ask anything, or / for commands')
    expect(frame).toContain('local · claude-code/opus · high')
  } finally { act(() => screen.renderer.destroy()) }
})

it('renders animated BrailleSpinner + ShimmerText when working (even with empty steps), streams live steps, cancels on Esc, and has zero static ⣿ glyphs', async () => {
  const overlaySrc = readFileSync(fileURLToPath(new URL('../opentui/superagentOverlay.tsx', import.meta.url)), 'utf8')
  expect(overlaySrc).not.toContain('⣿')
  expect(formatElapsedSeconds(0)).toBe('0s')
  expect(formatElapsedSeconds(3)).toBe('3s')
  expect(formatElapsedSeconds(72)).toBe('1m 12s')

  let cancelCount = 0
  const request = vi.fn(async (method: string) => {
    if (method === 'superagent.open') {
      return {
        ok: true,
        hostname: 'Erfans-MacBook-Pro.local',
        config: { profile: 'claude-code', model: 'claude-code/opus', effort: 'high' },
        messages: [
          { id: 'u1', role: 'user', text: 'Check why CI is slow', created_at: 1700000000000 }
        ],
        confirmations: [],
        working: true,
        steps: [],
        workspaces: [],
        autopilot: { enabled: false, mode: 'auto' },
        control: { revision: 1, paused: false, killed: false, limits: {}, usage: { actions: 0, wakes: 0, modelCalls: 0, tokens: null, usd: null } }
      }
    }
    if (method === 'superagent.cancel') {
      cancelCount += 1
      return { ok: true, cancelled: true }
    }
    return { ok: true }
  })

  bindLocalSuperagentGateway({ request }, () => 'sess-live')
  patchOverlayState({ superagent: true })

  const services = {
    gw: { request } as unknown as GatewayClient,
    rpc: vi.fn()
  } as unknown as GatewayServices

  const screen = await testRender(
    <GatewayProvider value={services}>
      <SuperagentOverlay t={DARK_THEME} />
    </GatewayProvider>,
    { width: 120, height: 28 }
  )
  try {
    // Working with empty steps MUST render Thinking… + working header + Esc stop (never a blank void).
    const thinkingFrame = await waitForFrame(screen, 'Thinking…')
    expect(thinkingFrame).toContain('> Check why CI is slow')
    expect(thinkingFrame).toContain('Thinking…')
    expect(thinkingFrame).toContain('working')
    expect(thinkingFrame).toContain('Esc stop')
    expect(thinkingFrame).toMatch(/[⣿⣷⣯⣟⡿⢿⣻⣽]/)

    // Live steps arrive: completed prior step shows with `● `, active step shows with animated spinner/shimmer.
    act(() => {
      handleLocalSuperagentEvent({ kind: 'step', step: { text: 'Reading workspace state', at: 1700000001000 } })
      handleLocalSuperagentEvent({ kind: 'step', step: { text: 'Inspecting git status…', at: 1700000002000 } })
    })
    const stepsFrame = await waitForFrame(screen, 'Inspecting git status…')
    expect(stepsFrame).toContain('● Reading workspace state')
    expect(stepsFrame).toContain('Inspecting git status…')

    // Esc while working cancels the active turn WITHOUT closing the overlay.
    act(() => screen.mockInput.pressKey('ESCAPE'))
    const idleFrame = await waitForFrame(screen, 'Esc close')
    expect(cancelCount).toBe(1)
    expect(getOverlayState().superagent).toBe(true)
    expect(idleFrame).toContain('Esc close')
    expect(idleFrame).not.toContain('Thinking…')
  } finally { act(() => screen.renderer.destroy()) }
})

it('opens Local Effort Picker on /effort and Ctrl+E from local /model, queries reasoning_levels, and saves via superagent.config', async () => {
  const savedConfigs: Array<Record<string, unknown>> = []
  const queriedMethods: string[] = []
  let currentEffort: string | null = 'high'
  const request = vi.fn(async (method: string, params: Record<string, unknown> = {}) => {
    queriedMethods.push(method)
    if (method === 'superagent.open') {
      return {
        ok: true,
        hostname: 'Erfans-MacBook-Pro.local',
        config: { profile: 'openrouter', model: 'anthropic/claude-opus-4-6', effort: currentEffort },
        messages: [{ id: 'm1', role: 'xerxes', text: 'Ready.', created_at: 1700000000000 }],
        confirmations: [],
        working: false,
        steps: [],
        workspaces: [],
        autopilot: { enabled: false, mode: 'auto' },
        control: { revision: 1, paused: false, killed: false, limits: {}, usage: { actions: 0, wakes: 0, modelCalls: 0, tokens: null, usd: null } }
      }
    }
    if (method === 'model.options') {
      return {
        model: 'anthropic/claude-opus-4-6',
        provider: 'openrouter',
        providers: [{ slug: 'openrouter', name: 'OpenRouter', provider_type: 'openrouter', configured_model: 'anthropic/claude-opus-4-6', is_current: true }]
      }
    }
    if (method === 'model.models') {
      return { models: ['anthropic/claude-opus-4-6'], source: 'remote' }
    }
    if (method === 'reasoning_levels') {
      return {
        ok: true,
        current: currentEffort ?? '',
        default: 'medium',
        levels: [
          { effort: 'low', description: 'Fast light reasoning' },
          { effort: 'medium', description: 'Balanced reasoning' },
          { effort: 'high', description: 'Deep reasoning' }
        ]
      }
    }
    if (method === 'superagent.config') {
      if (params.profile || params.model || 'effort' in params) {
        savedConfigs.push(params)
        currentEffort = (params.effort ?? null) as string | null
      }
      return {
        ok: true,
        config: {
          profile: String(params.profile ?? 'openrouter'),
          model: String(params.model ?? 'anthropic/claude-opus-4-6'),
          effort: currentEffort
        }
      }
    }
    return { ok: true }
  })

  bindLocalSuperagentGateway({ request }, () => 'sess-effort')
  patchOverlayState({ superagent: true })

  const services = {
    gw: { request } as unknown as GatewayClient,
    rpc: vi.fn()
  } as unknown as GatewayServices

  const screen = await testRender(
    <GatewayProvider value={services}>
      <SuperagentOverlay t={DARK_THEME} />
    </GatewayProvider>,
    { width: 120, height: 30 }
  )
  try {
    await waitForFrame(screen, 'Ready.')

    // Open `/model`, then press Ctrl+E -> transitions seamlessly into Local Effort Picker!
    await act(async () => { await screen.mockInput.typeText('/model') })
    await screen.flush()
    act(() => screen.mockInput.pressEnter())
    await waitForFrame(screen, 'XERXES Model (Local)')

    act(() => screen.mockInput.pressKey('e', { ctrl: true }))
    const effortFrame = await waitForFrame(screen, 'Balanced reasoning')
    expect(queriedMethods).toContain('reasoning_levels')
    expect(effortFrame).toContain('Thinking Effort (Local)')
    expect(effortFrame).toContain('default')
    expect(effortFrame).toContain('Provider default (medium)')
    expect(effortFrame).toContain('low')
    expect(effortFrame).toContain('medium')
    expect(effortFrame).toContain('high ●')

    // Cursor opens on active `high` (index 3); press up once -> `medium`, Enter -> saves!
    act(() => screen.mockInput.pressArrow('up'))
    await act(async () => { await Bun.sleep(10) })
    act(() => screen.mockInput.pressEnter())

    const savedFrame = await waitForFrame(screen, 'XERXES effort set to medium.')
    expect(savedConfigs).toHaveLength(1)
    expect(savedConfigs[0]).toMatchObject({ profile: 'openrouter', model: 'anthropic/claude-opus-4-6', effort: 'medium' })
    expect(savedFrame).toContain('openrouter/anthropic/claude-opus-4-6 · medium')
    expect(getOverlayState().superagent).toBe(true)
  } finally { act(() => screen.renderer.destroy()) }
})

it('renders clickable [Confirm]/[Cancel] on pending cards, compact 1-line settled cards (capped to 2), and clean warning system notices', async () => {
  setSuperagentOpener(() => new Promise(() => {}))
  patchOverlayState({ superagent: true })
  const base = liveView()
  const viewWithCards: SuperagentView = {
    ...base,
    hub: {
      ...base.hub,
      supervisor: {
        ...base.hub.supervisor,
        messages: [
          ...base.hub.supervisor.messages,
          { id: 'sys-warn', role: 'system', text: 'Autopilot needs you: the outcome is unknown.', at: '2026-12-07T10:00:06.000Z', source: 'system' }
        ],
        confirmations: [
          { id: 's0', tool: 'old.dropped', summary: 'Should be trimmed beyond 2 settled', targets: ['ws-old'], state: 'expired' },
          { id: 's1', tool: 'task.start', summary: 'First settled summary', targets: ['ws-a'], state: 'failed', message: 'Long raw error paragraph that must not dump below replies' },
          { id: 's2', tool: 'task.steer', summary: 'Steer build task', targets: ['ws-a'], state: 'confirmed' },
          { id: 'p1', tool: 'git.push', summary: 'Push release branch', targets: ['origin/main'], state: 'pending' }
        ]
      }
    }
  }

  const screen = await testRender(<SuperagentOverlay t={DARK_THEME} />, { width: 120, height: 30 })
  try {
    await screen.flush()
    act(() => $superagent.set(viewWithCards))
    const frame = await waitForFrame(screen, '[Confirm]')
    expect(frame).toContain('· Autopilot needs you: the outcome is unknown.')
    // Settled cards are compact 1-line and capped to last 2 (s0 dropped, multi-line message omitted).
    expect(frame).not.toContain('old.dropped')
    expect(frame).toContain('✗ failed · task.start')
    expect(frame).not.toContain('Long raw error paragraph')
    expect(frame).toContain('✓ confirmed · task.steer')
    // Pending card has prominent actionable controls.
    expect(frame).toContain('◆ Needs your OK')
    expect(frame).toContain('git.push · Push release branch')
    expect(frame).toContain('[Confirm]')
    expect(frame).toContain('[Cancel]')
  } finally { act(() => screen.renderer.destroy()) }
})

it('progressively sheds header/footer metadata at 84x26 with zero middle-ellipsis truncation', async () => {
  const request = vi.fn(async (method: string) => {
    if (method === 'superagent.open') {
      return {
        ok: true,
        hostname: 'Erfans-MacBook-Pro.local',
        config: { profile: 'claude-code', model: 'claude-code/opus', effort: 'high' },
        messages: [
          { id: 'u1', role: 'user', text: 'Summarize the repo status', created_at: 1700000000000 },
          { id: 'x1', role: 'xerxes', text: 'All checks are green across 168 UI test suites.', created_at: 1700000001000 }
        ],
        confirmations: [
          { id: 'p1', tool: 'task.start', summary: 'Run overnight benchmark', targets: ['ws-local'], state: 'pending', expires_at: 1700000600000 }
        ],
        working: false,
        steps: [],
        workspaces: [{ id: 'ws-local', label: 'Xerxes-Agents', health: 'online', project_dir: '/repo', session_count: 1 }],
        autopilot: { enabled: true, mode: 'observe' },
        control: { revision: 1, paused: false, killed: false, limits: {}, usage: { actions: 0, wakes: 0, modelCalls: 0, tokens: null, usd: null } }
      }
    }
    return { ok: true }
  })

  bindLocalSuperagentGateway({ request }, () => 'sess-compact')
  patchOverlayState({ superagent: true })

  const services = {
    gw: { request } as unknown as GatewayClient,
    rpc: vi.fn()
  } as unknown as GatewayServices

  const screen = await testRender(
    <GatewayProvider value={services}>
      <SuperagentOverlay t={DARK_THEME} />
    </GatewayProvider>,
    { width: 84, height: 26 }
  )
  try {
    const frame = await waitForFrame(screen, 'All checks are green')
    // Zero OpenTUI '...' middle-truncation anywhere on the 84x26 frame!
    expect(frame).not.toContain('...')
    expect(frame).toContain('Superagent · Erfans-MacBook-Pro')
    expect(frame).toContain('● ready')
    expect(frame).toContain('claude-code/opus')
    expect(frame).toContain('Enter send')
    expect(frame).toContain('Esc close')
  } finally { act(() => screen.renderer.destroy()) }
})

it('renders live SuperagentSessionRoster on Chat (working shimmer, waiting, done, failed, overflow) and hides cleanly when empty, including 84x26', async () => {
  const request = vi.fn(async (method: string) => {
    if (method === 'superagent.open') {
      return {
        ok: true,
        hostname: 'Erfans-MacBook-Pro.local',
        config: { profile: 'claude-code', model: 'claude-code/opus', effort: 'high' },
        messages: [
          { id: 'u1', role: 'user', text: 'Kick off parallel research', created_at: 1700000000000 },
          { id: 'x1', role: 'xerxes', text: 'Started your research sessions.', created_at: 1700000001000 }
        ],
        confirmations: [],
        working: false,
        steps: [],
        workspaces: [{ id: 'ws-local', label: 'Xerxes-Agents', health: 'online', project_dir: '/repo', session_count: 5 }],
        tasks: [],
        autopilot: { enabled: false, mode: 'auto' },
        control: { revision: 1, paused: false, killed: false, limits: {}, usage: { actions: 0, wakes: 0, modelCalls: 0, tokens: null, usd: null } }
      }
    }
    return { ok: true }
  })

  bindLocalSuperagentGateway({ request }, () => 'sess-roster')
  patchOverlayState({ superagent: true })

  const services = {
    gw: { request } as unknown as GatewayClient,
    rpc: vi.fn()
  } as unknown as GatewayServices

  // 1. Wide 140x32: empty tasks -> roster returns null (no "Sessions" header), then streams 5 tasks live!
  const screen = await testRender(
    <GatewayProvider value={services}>
      <SuperagentOverlay t={DARK_THEME} />
    </GatewayProvider>,
    { width: 140, height: 32 }
  )
  try {
    const emptyFrame = await waitForFrame(screen, 'Started your research sessions.')
    expect(emptyFrame).not.toContain('6 · Fleet')

    act(() => {
      handleLocalSuperagentEvent({
        kind: 'tasks',
        tasks: [
          {
            id: 'a1b2c3d49999',
            workspace_id: 'ws-local',
            workspace_label: 'Xerxes-Agents',
            title: 'Research Bun SQLite WAL',
            status: 'working',
            model: 'claude-code/opus',
            activity: 'DuckDuckGoSearch',
            active_subagents: 2,
            total_subagents: 2,
            pending_count: 0,
            updated_at: '2026-12-08T01:45:00Z',
            relation: 'started',
            touched_at: 1700000050000
          },
          {
            id: 'b2c3d4e50000',
            workspace_id: 'ws-local',
            workspace_label: 'Xerxes-Agents',
            title: 'Approve prod deploy',
            status: 'waiting',
            model: 'claude-code/opus',
            active_subagents: 0,
            total_subagents: 0,
            pending_count: 1,
            updated_at: '2026-12-08T01:44:00Z',
            relation: 'steered',
            touched_at: 1700000040000
          },
          {
            id: 'c3d4e5f60000',
            workspace_id: 'ws-local',
            workspace_label: 'Xerxes-Agents',
            title: 'Broken build check',
            status: 'failed',
            model: 'claude-code/opus',
            active_subagents: 0,
            total_subagents: 0,
            pending_count: 0,
            updated_at: '2026-12-08T01:43:00Z',
            relation: 'job',
            touched_at: 1700000030000
          },
          {
            id: 'd4e5f6070000',
            workspace_id: 'ws-local',
            workspace_label: 'Xerxes-Agents',
            title: 'Benchmark suite',
            status: 'idle',
            model: 'claude-code/opus',
            active_subagents: 0,
            total_subagents: 0,
            pending_count: 0,
            updated_at: '2026-12-08T01:42:00Z',
            relation: 'started',
            touched_at: 1700000020000
          },
          {
            id: 'e5f607180000',
            workspace_id: 'ws-local',
            workspace_label: 'Xerxes-Agents',
            title: 'Fifth overflow session',
            status: 'idle',
            model: 'claude-code/opus',
            active_subagents: 0,
            total_subagents: 0,
            pending_count: 0,
            updated_at: '2026-12-08T01:41:00Z',
            relation: 'started',
            touched_at: 1700000010000
          }
        ]
      })
    })

    const rosterFrame = await waitForFrame(screen, 'Research Bun SQLite WAL')
    expect(rosterFrame).toContain('Sessions')
    expect(rosterFrame).toContain('1 working · 1 waiting')
    expect(rosterFrame).toContain('6 · Fleet')
    expect(rosterFrame).toMatch(/[⣿⣷⣯⣟⡿⢿⣻⣽]\s+Research Bun SQLite WAL/)
    expect(rosterFrame).toContain('a1b2c3d4 · started · DuckDuckGoSearch · opus · 2 agents')
    expect(rosterFrame).toContain('◆ Approve prod deploy · b2c3d4e5 · steered · needs approval')
    expect(rosterFrame).toContain('✗ Broken build check · c3d4e5f6 · job · failed')
    expect(rosterFrame).toContain('● Benchmark suite · d4e5f607 · started · done')
    expect(rosterFrame).toContain('+1 more · press 6 for Fleet')

    // Switch to Fleet tab (Tab -> 6) and verify relation tags render beside interacted sessions!
    act(() => screen.mockInput.pressKey('TAB'))
    await screen.flush()
    act(() => screen.mockInput.pressKey('6'))
    const fleetFrame = await waitForFrame(screen, '[started]')
    expect(fleetFrame).toContain('[started]')
    expect(fleetFrame).toContain('Research Bun SQLite WAL')
    expect(fleetFrame).toContain('Benchmark suite')
  } finally { act(() => screen.renderer.destroy()) }

  // 2. Compact 84x26: roster fits cleanly with ZERO '...' middle-ellipsis collision!
  act(() => {
    $superagent.set({ ...$superagent.get(), pane: 'chat' })
  })
  const compactScreen = await testRender(
    <GatewayProvider value={services}>
      <SuperagentOverlay t={DARK_THEME} />
    </GatewayProvider>,
    { width: 84, height: 26 }
  )
  try {
    const compactFrame = await waitForFrame(compactScreen, 'Sessions')
    expect(compactFrame).not.toContain('...')
    expect(compactFrame).toContain('Sessions')
    expect(compactFrame).toContain('1 working · 1 waiting')
    expect(compactFrame).toContain('Esc close')
  } finally { act(() => compactScreen.renderer.destroy()) }
})

it('renders a quiet · update separator between consecutive xerxes replies but not between normal user -> xerxes turns', async () => {
  setSuperagentOpener(() => new Promise(() => {}))
  patchOverlayState({ superagent: true })
  const base = liveView()

  // 1. Normal user -> xerxes pair: NO `· update` separator.
  const screen = await testRender(<SuperagentOverlay t={DARK_THEME} />, { width: 100, height: 28 })
  try {
    await screen.flush()
    act(() => $superagent.set(base))
    const normalFrame = await waitForFrame(screen, 'Two tasks are running')
    expect(normalFrame).not.toContain('· update')

    // 2. Follow-up autonomous wake reply right after previous xerxes reply: renders `· update · HH:MM` separator!
    const wakeAt = new Date(2026, 11, 8, 9, 5, 0).toISOString()
    act(() => {
      $superagent.set({
        ...base,
        hub: {
          ...base.hub,
          supervisor: {
            ...base.hub.supervisor,
            messages: [
              ...base.hub.supervisor.messages,
              { id: 'm3', role: 'xerxes', text: 'Follow-up wake summary arrived.', at: wakeAt, source: 'text' }
            ]
          }
        }
      })
    })
    const wakeFrame = await waitForFrame(screen, 'Follow-up wake summary arrived.')
    expect(wakeFrame).toContain('· update · 09:05')
    // Only one separator (between m2 and m3), NOT above m2 which followed user m1.
    expect(wakeFrame.split('· update').length - 1).toBe(1)
  } finally { act(() => screen.renderer.destroy()) }
})

it('collapses consecutive tool calls into Used N tools, merges running->error by id without duplicates, and renders clean say narration', async () => {
  const request = vi.fn(async (method: string) => {
    if (method === 'superagent.open') {
      return {
        ok: true,
        hostname: 'Erfans-MacBook-Pro.local',
        config: { profile: 'claude-code', model: 'claude-code/opus', effort: 'high' },
        messages: [{ id: 'u1', role: 'user', text: 'Audit EasyDeL releases', created_at: 1700000000000 }],
        confirmations: [],
        working: true,
        steps: [],
        workspaces: [],
        autopilot: { enabled: false, mode: 'auto' },
        control: { revision: 1, paused: false, killed: false, limits: {}, usage: { actions: 0, wakes: 0, modelCalls: 0, tokens: null, usd: null } }
      }
    }
    return { ok: true }
  })

  bindLocalSuperagentGateway({ request }, () => 'sess-compact-tools')
  patchOverlayState({ superagent: true })

  const services = {
    gw: { request } as unknown as GatewayClient,
    rpc: vi.fn()
  } as unknown as GatewayServices

  const screen = await testRender(
    <GatewayProvider value={services}>
      <SuperagentOverlay t={DARK_THEME} />
    </GatewayProvider>,
    { width: 120, height: 30 }
  )
  try {
    await waitForFrame(screen, 'Thinking…')

    act(() => {
      // Single tool transitions running -> error on the same id (must NOT print twice!)
      handleLocalSuperagentEvent({
        kind: 'step',
        step: { id: 'gh-err', kind: 'tool', tool: 'github_read', text: 'GitHub erfanzar/EasyDeL (issues)', state: 'running', at: 1700000001000 }
      })
      handleLocalSuperagentEvent({
        kind: 'step',
        step: { id: 'gh-err', kind: 'tool', tool: 'github_read', text: 'GitHub erfanzar/EasyDeL (issues)', state: 'error', at: 1700000001500 }
      })
      // Clean say narration (no bullet)
      handleLocalSuperagentEvent({
        kind: 'step',
        step: { id: 'say-mid', kind: 'say', text: 'Gathering web references instead.', state: 'done', at: 1700000002000 }
      })
      // 5 web_fetch + 2 web_search -> collapses into ONE summary row!
      for (let i = 1; i <= 5; i += 1) {
        handleLocalSuperagentEvent({
          kind: 'step',
          step: { id: `wf-${i}`, kind: 'tool', tool: 'web_fetch', text: `Fetching page ${i}`, state: 'done', at: 1700000002000 + i * 100 }
        })
      }
      for (let i = 1; i <= 2; i += 1) {
        handleLocalSuperagentEvent({
          kind: 'step',
          step: { id: `ws-${i}`, kind: 'tool', tool: 'web_search', text: `Searching web: "q${i}"`, state: 'done', at: 1700000003000 + i * 100 }
        })
      }
      // Currently running tool shimmers at bottom (never duplicated above!)
      handleLocalSuperagentEvent({
        kind: 'step',
        step: { id: 'live-1', kind: 'tool', tool: 'web_fetch', text: 'Fetching github.com/erfanzar/EasyDeL', state: 'running', at: 1700000004000 }
      })
    })

    const frame = await waitForFrame(screen, 'Used 7 tools (fetch ×5 · search ×2)')
    expect(frame).toContain('● GitHub erfanzar/EasyDeL (issues) (failed)')
    expect(frame.split('GitHub erfanzar/EasyDeL (issues)').length - 1).toBe(1)
    expect(frame).toContain('Gathering web references instead.')
    expect(frame).not.toContain('● Gathering web references instead.')
    expect(frame).toContain('● Used 7 tools (fetch ×5 · search ×2)')
    expect(frame).not.toContain('Fetching page 1')
    expect(frame).toMatch(/[⣿⣷⣯⣟⡿⢿⣻⣽]\s+Fetching github\.com\/erfanzar\/EasyDeL/)

    // Once the running tool finishes, count becomes 8 tools (fetch ×6 · search ×2) and bottom shimmer shows Thinking…!
    act(() => {
      handleLocalSuperagentEvent({
        kind: 'step',
        step: { id: 'live-1', kind: 'tool', tool: 'web_fetch', text: 'Fetching github.com/erfanzar/EasyDeL', state: 'done', at: 1700000005000 }
      })
    })
    const afterDone = await waitForFrame(screen, 'Used 8 tools (fetch ×6 · search ×2)')
    expect(afterDone).toContain('● Used 8 tools (fetch ×6 · search ×2)')
    expect(afterDone).toContain('Thinking…')
  } finally { act(() => screen.renderer.destroy()) }
})

it('renders Multi-Dot Agents tab, World Watchers, Proactive Inbox with live unread badge, /agent switching, and 84x26 zero-truncation', async () => {
  const controlCalls: Array<Record<string, unknown>> = []
  const openCalls: Array<Record<string, unknown>> = []
  const dotWire = {
    id: 'dot-ed',
    name: 'easydel-watcher',
    charter: 'Monitor erfanzar/EasyDeL releases and summarize breaking changes',
    status: 'active' as const,
    workspace_id: 'ws-local',
    cadence_cron: '0 9 * * *',
    timezone: 'UTC',
    next_wake_at: 1700010000000,
    last_wake_at: 1700000000000,
    last_outcome: 'silent_noop' as const,
    last_summary: 'No new release since v0.1.5',
    silent_ticks: 4,
    wake_count: 6,
    depth: 1,
    memory_count: 3
  }
  let inboxItems = [
    {
      id: 'in-1',
      dot_id: 'dot-ed',
      dot_name: 'easydel-watcher',
      kind: 'briefing' as const,
      title: 'Morning EasyDeL digest',
      body: 'Zero regressions across 12 TPU benchmark suites.',
      read: false,
      created_at: 1700000005000
    }
  ]

  const request = vi.fn(async (method: string, params: Record<string, unknown> = {}) => {
    if (method === 'superagent.open') {
      openCalls.push(params)
      const isDot = params.dot_id === 'dot-ed'
      return {
        ok: true,
        hostname: 'Erfans-MacBook-Pro.local',
        config: { profile: 'claude-code', model: 'claude-code/opus', effort: 'high' },
        messages: [
          {
            id: isDot ? 'dot-m1' : 'main-m1',
            role: 'xerxes',
            text: isDot ? 'EasyDeL watcher online.' : 'Main Superagent online.',
            created_at: 1700000000000
          }
        ],
        confirmations: [],
        working: false,
        steps: [],
        workspaces: [{ id: 'ws-local', label: 'Xerxes-Agents', health: 'online', project_dir: '/repo', session_count: 1 }],
        dots: [dotWire],
        active_dot: isDot ? dotWire : null,
        inbox_unread: inboxItems.filter(i => !i.read).length,
        autopilot: { enabled: false, mode: 'auto' },
        control: { revision: 1, paused: false, killed: false, limits: {}, usage: { actions: 0, wakes: 0, modelCalls: 0, tokens: null, usd: null } }
      }
    }
    if (method === 'superagent.list') {
      if (params.kind === 'dots') return { ok: true, dots: [dotWire] }
      if (params.kind === 'memory') return { ok: true, entries: [] }
      if (params.kind === 'schedules') return { ok: true, schedules: [] }
      if (params.kind === 'watches') {
        return {
          ok: true,
          watches: [
            {
              id: 'w-gh-1',
              dot_id: 'dot-ed',
              name: 'EasyDeL Releases',
              kind: 'github',
              target: 'erfanzar/EasyDeL',
              view: 'releases',
              interval_seconds: 900,
              enabled: true,
              last_checked_at: 1700000000000,
              last_changed_at: 1700000000000,
              change_count: 2,
              last_preview: 'v0.1.5 published',
              last_error: null
            }
          ]
        }
      }
      if (params.kind === 'inbox') {
        return { ok: true, items: inboxItems, unread_count: inboxItems.filter(i => !i.read).length }
      }
    }
    if (method === 'superagent.control') {
      controlCalls.push(params)
      if (params.inbox_read === 'all') {
        inboxItems = inboxItems.map(i => ({ ...i, read: true }))
        return { ok: true, unread_count: 0 }
      }
      return { ok: true }
    }
    return { ok: true }
  })

  bindLocalSuperagentGateway({ request }, () => 'sess-cockpit')
  patchOverlayState({ superagent: true })

  const services = {
    gw: { request } as unknown as GatewayClient,
    rpc: vi.fn()
  } as unknown as GatewayServices

  const screen = await testRender(
    <GatewayProvider value={services}>
      <SuperagentOverlay t={DARK_THEME} />
    </GatewayProvider>,
    { width: 130, height: 32 }
  )
  try {
    const chatFrame = await waitForFrame(screen, 'Main Superagent online.')
    expect(chatFrame).toContain('2 Satraps (1)')
    expect(chatFrame).toContain('5 Inbox (1)')

    // Switch to Tab 2 (Agents) via browse mode (`Tab` -> `2`)
    act(() => screen.mockInput.pressKey('TAB'))
    await screen.flush()
    act(() => screen.mockInput.pressKey('2'))
    const agentsFrame = await waitForFrame(screen, 'easydel-watcher')
    expect(agentsFrame).toContain('Satraps (Persistent Agents)')
    expect(agentsFrame).toContain('easydel-watcher')
    expect(agentsFrame).toContain('4 quiet · 6 wakes')
    expect(agentsFrame).toContain('[Chat]')
    expect(agentsFrame).toContain('[Pause]')
    expect(agentsFrame).toContain('[Wake]')

    // Arrow down to easydel-watcher and press Enter -> switches Chat thread into that Dot!
    act(() => screen.mockInput.pressArrow('down'))
    await screen.flush()
    act(() => screen.mockInput.pressEnter())
    const dotChatFrame = await waitForFrame(screen, 'EasyDeL watcher online.')
    expect(dotChatFrame).toContain('Superagent › easydel-watcher (/agent main)')
    expect(openCalls.some(p => p.dot_id === 'dot-ed')).toBe(true)

    // Switch to Tab 4 (Memory & Watches) and verify World Watchers section
    act(() => screen.mockInput.pressKey('TAB'))
    await screen.flush()
    act(() => screen.mockInput.pressKey('4'))
    const watchesFrame = await waitForFrame(screen, 'World Watchers')
    expect(watchesFrame).toContain('github · erfanzar/EasyDeL (releases)')
    expect(watchesFrame).toContain('2 changes')
    expect(watchesFrame).toContain('[Check]')

    // Switch to Tab 5 (Inbox), push a live inbox event, then press `m` to mark all read!
    act(() => screen.mockInput.pressKey('5'))
    const inboxFrame = await waitForFrame(screen, 'Morning EasyDeL digest')
    expect(inboxFrame).toContain('[briefing]')
    expect(inboxFrame).toContain('[Mark all read]')
    expect(inboxFrame).toContain('[Mark read]')

    act(() => {
      handleLocalSuperagentEvent({
        kind: 'inbox',
        item: {
          id: 'in-2',
          dot_id: 'dot-ed',
          dot_name: 'easydel-watcher',
          kind: 'alert',
          title: 'v0.1.6 tag detected',
          body: 'New release tag pushed',
          read: false,
          created_at: 1700000010000
        },
        unread_count: 2
      })
    })
    const liveInboxFrame = await waitForFrame(screen, 'v0.1.6 tag detected')
    expect(liveInboxFrame).toContain('● Inbox (2)')
    expect(liveInboxFrame).toContain('[alert]')

    act(() => screen.mockInput.pressKey('m'))
    const clearedInboxFrame = await waitForFrame(screen, '0 unread')
    expect(controlCalls.some(c => c.inbox_read === 'all')).toBe(true)
    expect(clearedInboxFrame).not.toContain('[Mark all read]')

    // Push a long Markdown inbox item, select it, press Enter to open the full reader, then Esc back to list.
    const longTailMarker = 'UNIQUE_LONG_BODY_TAIL_987654321'
    act(() => {
      handleLocalSuperagentEvent({
        kind: 'inbox',
        item: {
          id: 'in-long',
          dot_id: 'superagent',
          dot_name: 'superagent',
          kind: 'result',
          title: 'Long plan artifact',
          body: `**Goal:** ${'Detailed strategy step. '.repeat(12)}\n\n## Final milestone\n${longTailMarker}`,
          read: false,
          created_at: 1700000020000
        },
        unread_count: 1
      })
    })
    const withLongFrame = await waitForFrame(screen, 'Long plan artifact')
    expect(withLongFrame).toContain('[Open]')
    expect(withLongFrame).not.toContain(longTailMarker)

    act(() => screen.mockInput.pressEnter())
    const detailFrame = await waitForFrame(screen, longTailMarker)
    expect(detailFrame).toContain('← Back to Inbox')
    expect(detailFrame).toContain('Long plan artifact')
    expect(detailFrame).toContain(longTailMarker)

    act(() => screen.mockInput.pressEscape())
    const backToListFrame = await waitForFrame(screen, 'Proactive Inbox')
    expect(backToListFrame).toContain('Long plan artifact')
  } finally { act(() => screen.renderer.destroy()) }

  // Compact 84x26 with all 6 tabs + active Dot + badges: ZERO '...' middle-ellipsis collision!
  act(() => {
    $superagent.set({ ...$superagent.get(), pane: 'chat' })
  })
  const compactScreen = await testRender(
    <GatewayProvider value={services}>
      <SuperagentOverlay t={DARK_THEME} />
    </GatewayProvider>,
    { width: 84, height: 26 }
  )
  try {
    const compactFrame = await waitForFrame(compactScreen, 'Superagent › easydel-watcher')
    expect(compactFrame).not.toContain('...')
    expect(compactFrame).toContain('● Chat')
    expect(compactFrame).toContain('2 Satraps')
    expect(compactFrame).toContain('5 Inbox')
    expect(compactFrame).toContain('6 Fleet')
    expect(compactFrame).toContain('Esc close')
  } finally { act(() => compactScreen.renderer.destroy()) }
})
