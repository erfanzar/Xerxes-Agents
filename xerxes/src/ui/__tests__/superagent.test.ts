// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import { initialHubState } from '../../client/hubStore.js'
import { liveSteps } from '../../client/supervisorSteps.js'
import { COCKPIT_SOCKET_EVENT } from '../../desktop/hubShared.js'
import { HUB_SETTINGS_FILE } from '../../desktop/main/hubStorage.js'
import { $overlayState, OVERLAY_FLAG_KEYS, dismissOpenOverlayPatch, resetOverlayState } from '../app/overlayStore.js'
import { findSlashCommand } from '../app/slash/registry.js'
import { tuiSlashCompletions } from '../hooks/useCompletion.js'
import { pendingCards, superagentHeaderSummary, superagentStatusLine } from '../opentui/superagentOverlay.js'
import {
  createSocketRouter,
  createTerminalHubStorage,
  NO_HUB_MESSAGE,
  openTerminalHubLink,
  TERMINAL_HUB_SESSION_FILE
} from '../superagent/hubLink.js'
import {
  isUnsupportedSuperagentRpc,
  parseSuperagentDots,
  parseSuperagentInbox,
  parseSuperagentJobs,
  parseSuperagentMemory,
  parseSuperagentSchedules,
  parseSuperagentWatches
} from '../superagent/jobs.js'
import {
  $superagent,
  bindLocalSuperagentGateway,
  cancelSuperagentTurn,
  compactSuperagentLiveSteps,
  controlSuperagentDot,
  controlSuperagentWatch,
  detectLocalMachineId,
  disposeSuperagent,
  filterSuperagentSlashCommands,
  handleLocalSuperagentEvent,
  hasSupervisorModelFailure,
  loadSuperagentDots,
  loadSuperagentInbox,
  loadSuperagentJobs,
  loadSuperagentMemoryAndSchedules,
  loadSuperagentWatches,
  markSuperagentInboxRead,
  openSuperagent,
  respondToSuperagentCard,
  runSuperagentSlashCommand,
  selectSuperagentDot,
  selectSuperagentSessionRoster,
  sendToSuperagent,
  setSuperagentOpener,
  type SuperagentView
} from '../superagent/superagentSession.js'
import { resolveInitialPickerMachine } from '../opentui/superagentModelPicker.js'

const dirs: string[] = []
const tempDir = () => {
  const dir = mkdtempSync(join(tmpdir(), 'xerxes-superagent-'))
  dirs.push(dir)
  return dir
}

afterEach(() => {
  bindLocalSuperagentGateway(undefined)
  setSuperagentOpener(undefined)
  disposeSuperagent()
  resetOverlayState()
  for (const dir of dirs.splice(0)) rmSync(dir, { force: true, recursive: true })
})

describe('terminal Hub storage', () => {
  it('reads the desktop Hub address, never writes it, and keeps its own session at 0600', async () => {
    const dir = tempDir()
    const storage = createTerminalHubStorage(dir)
    expect(storage.loadSettings()).toBeUndefined()
    writeFileSync(join(dir, HUB_SETTINGS_FILE), JSON.stringify({ mode: 'local', target: null, origin: 'http://127.0.0.1:11997' }))
    expect(storage.loadSettings()?.origin).toBe('http://127.0.0.1:11997')
    expect(() => storage.saveSettings(undefined)).toThrow(/Desktop/)

    await storage.saveSession('jar-text')
    const sessionPath = join(dir, TERMINAL_HUB_SESSION_FILE)
    expect(readFileSync(sessionPath, 'utf8')).toBe('jar-text')
    if (process.platform !== 'win32') expect(statSync(sessionPath).mode & 0o777).toBe(0o600)
    expect(await storage.loadSession()).toBe('jar-text')
    await storage.saveSession(undefined)
    expect(await storage.loadSession()).toBeUndefined()
  })

  it('reports a missing Hub without running any CLI command', async () => {
    const dir = tempDir()
    const runs: string[][] = []
    const result = await openTerminalHubLink({
      home: dir,
      runner: { run: async args => { runs.push([...args]); return { exitCode: 1, stdout: '', stderr: '', timedOut: false } } },
      http: async () => { throw new Error('no network in tests') }
    })
    expect(result).toEqual({ error: NO_HUB_MESSAGE })
    expect(runs).toEqual([])
  })
})

describe('socket router', () => {
  it('routes cockpit socket events by id and forgets a socket once it closes', () => {
    const router = createSocketRouter()
    const seen: string[] = []
    router.live.set('a', {
      open: () => seen.push('open'),
      message: data => seen.push(`msg:${data}`),
      binary: () => seen.push('bin'),
      error: () => seen.push('err'),
      close: code => seen.push(`close:${code}`)
    })
    router.emit(1, COCKPIT_SOCKET_EVENT, { id: 'a', type: 'open' })
    router.emit(1, COCKPIT_SOCKET_EVENT, { id: 'a', type: 'message', data: 'hi' })
    router.emit(1, 'other.channel', { id: 'a', type: 'open' })
    router.emit(1, COCKPIT_SOCKET_EVENT, { id: 'unknown', type: 'open' })
    router.emit(1, COCKPIT_SOCKET_EVENT, { id: 'a', type: 'close', code: 1000, reason: '' })
    router.emit(1, COCKPIT_SOCKET_EVENT, { id: 'a', type: 'message', data: 'late' })
    expect(seen).toEqual(['open', 'msg:hi', 'close:1000'])
    expect(router.live.size).toBe(0)
  })
})

describe('superagent session and view', () => {
  it('a failed link shows its reason instead of a fake connection', async () => {
    await openSuperagent(async () => ({ error: 'no hub here' }))
    expect($superagent.get().phase).toBe('failed')
    expect($superagent.get().error).toBe('no hub here')
    expect(superagentStatusLine($superagent.get())).toBe('not connected')
  })

  it('status line follows the connection and the thread', () => {
    const base = initialHubState()
    const view = (patch: Partial<SuperagentView>): SuperagentView => ({ phase: 'open', hub: base, ...patch })
    expect(superagentStatusLine(view({ phase: 'opening' }))).toMatch(/connecting/)
    expect(superagentStatusLine(view({ hub: { ...base, connection: { state: 'reconnecting', attempt: 2 } }, offlineReason: 'Hub down' })))
      .toBe('reconnecting (attempt 2) · Hub down')
    expect(superagentStatusLine(view({ hub: { ...base, connection: { state: 'revoked', reason: 'signed out' } } }))).toMatch(/signed out/)
    const live = { ...base, connection: { state: 'live' as const } }
    expect(superagentStatusLine(view({ hub: { ...live, supervisor: { ...base.supervisor, phase: 'unsupported' } } }))).toMatch(/no superagent/)
    expect(superagentStatusLine(view({ hub: { ...live, supervisor: { ...base.supervisor, phase: 'ready' } } }))).toBe('ready')
  })

  it('only pending, non-Autopilot cards wait on the owner', () => {
    const base = initialHubState()
    const card = (id: string, state: 'pending' | 'confirmed', auto = false) => ({ id, tool: 'task.start', summary: 's', targets: [], state, ...(auto ? { auto } : {}) })
    const view: SuperagentView = {
      phase: 'open',
      hub: { ...base, supervisor: { ...base.supervisor, confirmations: [card('a', 'pending'), card('b', 'confirmed'), card('c', 'pending', true)] } }
    }
    expect(pendingCards(view).map(c => c.id)).toEqual(['a'])
  })
})

describe('/superagent overlay wiring', () => {
  it('the overlay flag is registered, closable, and blocks background hotkeys', () => {
    expect(OVERLAY_FLAG_KEYS).toContain('superagent')
    $overlayState.set({ ...$overlayState.get(), superagent: true })
    expect(dismissOpenOverlayPatch($overlayState.get())).toEqual({ superagent: false })
  })

  it('/superagent, /sa, and /god open the cockpit with tab subcommands and prompt forwarding', () => {
    setSuperagentOpener(() => new Promise(() => {}))
    const cmd = findSlashCommand('superagent')
    expect(cmd?.name).toBe('superagent')
    expect(findSlashCommand('sa')?.name).toBe('superagent')
    expect(findSlashCommand('god')?.name).toBe('superagent')
    expect(tuiSlashCompletions('/go', null)).toContainEqual(expect.objectContaining({ display: 'god', text: '/god' }))

    cmd!.run('jobs', {} as never)
    expect($overlayState.get().superagent).toBe(true)
    expect($superagent.get().pane).toBe('jobs')

    cmd!.run('memory', {} as never)
    expect($superagent.get().pane).toBe('memory')

    cmd!.run('schedules', {} as never)
    expect($superagent.get().pane).toBe('memory')

    cmd!.run('fleet', {} as never)
    expect($superagent.get().pane).toBe('fleet')

    cmd!.run('agents', {} as never)
    expect($superagent.get().pane).toBe('agents')

    cmd!.run('dots', {} as never)
    expect($superagent.get().pane).toBe('agents')

    cmd!.run('watches', {} as never)
    expect($superagent.get().pane).toBe('memory')

    cmd!.run('inbox', {} as never)
    expect($superagent.get().pane).toBe('inbox')

    cmd!.run('briefing', {} as never)
    expect($superagent.get().pane).toBe('chat')

    cmd!.run('Check nightly builds across all repos', {} as never)
    expect($superagent.get().pane).toBe('chat')
  })

  it('parses optional Job DAG fields, operator memory, schedules, and degrades gracefully on older Hubs', async () => {
    const jobs = parseSuperagentJobs({
      jobs: [
        {
          id: 'job-dag',
          workspace_id: 'ws-api',
          objective: 'Ship v2 migration',
          criteria: ['migrations green'],
          status: 'open',
          attempt: 0,
          max_attempts: 3,
          strategy: 'default',
          task_id: null,
          verifier_task_id: null,
          evidence: [],
          updated_at: '2026-12-07T12:00:00Z',
          depends_on: ['job-schema'],
          blocked_by: ['job-schema'],
          runtime: 'claude-code',
          model: 'claude-opus-4-6',
          artifacts: [{ label: 'schema-diff', summary: 'Added 2 tables cleanly', path: 'docs/schema.md' }]
        }
      ]
    })
    expect(jobs[0]?.dependsOn).toEqual(['job-schema'])
    expect(jobs[0]?.blockedBy).toEqual(['job-schema'])
    expect(jobs[0]?.runtime).toBe('claude-code')
    expect(jobs[0]?.model).toBe('claude-opus-4-6')
    expect(jobs[0]?.artifacts?.[0]).toMatchObject({ label: 'schema-diff', path: 'docs/schema.md' })

    const mem = parseSuperagentMemory({
      entries: [
        { key: 'deploy-window', kind: 'preference', text: 'Only deploy on weekdays', tags: ['ops'], workspace_hint: 'prod' },
        { invalid: true }
      ]
    })
    expect(mem).toHaveLength(1)
    expect(mem[0]).toMatchObject({ key: 'deploy-window', kind: 'preference', tags: ['ops'], workspaceHint: 'prod' })

    const sched = parseSuperagentSchedules({
      schedules: [
        { id: 's1', name: 'Morning digest', cron_expr: '0 8 * * *', timezone: 'UTC', reason: 'Summarize PRs', enabled: 1, workspace: 'ws-api' }
      ]
    })
    expect(sched).toHaveLength(1)
    expect(sched[0]).toMatchObject({ id: 's1', cronExpr: '0 8 * * *', enabled: true })

    expect(isUnsupportedSuperagentRpc(new Error('method_not_found: supervisor.memory.list'))).toBe(true)
    expect(isUnsupportedSuperagentRpc(new Error('network timeout'))).toBe(false)

    // Inject a fake older Hub connection that returns method_not_found for memory & schedules.
    const fakeConnection = {
      connect: () => {},
      close: () => {},
      status: () => ({ state: 'live' as const }),
      helloInfo: () => ({ userId: 'owner-1' }),
      onStatus: () => () => {},
      onNotice: () => () => {},
      subscribe: () => ({ dispose: () => {}, cursor: () => undefined }),
      request: async (method: string) => {
        if (method === 'supervisor.memory.list' || method === 'supervisor.schedules.list') {
          throw new Error(`method_not_found: ${method}`)
        }
        return { ok: true }
      }
    }
    await openSuperagent(async () => ({
      connection: fakeConnection as never,
      offlineReason: () => undefined,
      dispose: () => {}
    }))
    await loadSuperagentMemoryAndSchedules()
    expect($superagent.get().memory?.phase).toBe('unsupported')
    expect($superagent.get().schedules?.phase).toBe('unsupported')
  })

  it('routes /god model, /god effort, /god autopilot, /god safety and runs inline slash commands against Hub RPCs', async () => {
    const calls: Array<{ method: string; params: Record<string, unknown> }> = []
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
        calls.push({ method, params })
        if (method === 'hub.inbox') return { self_user_id: 'owner-1', workspaces: [], tasks: [] }
        if (method === 'supervisor.thread.open') return { thread_id: 'sup', messages: [], confirmations: [], working: false }
        if (method === 'hub.machines.list') {
          return { machines: [{ id: 'm1', label: 'Mac Studio', health: 'online', read_only: false, models_supported: true, workspace_ids: ['ws-a'] }] }
        }
        if (method === 'supervisor.config.get') {
          return {
            status: 'configured',
            can_edit: true,
            config: { machine_id: 'm1', machine_label: 'Mac Studio', profile: 'cc', model: 'claude-opus-4-6', effort: 'medium' }
          }
        }
        if (method === 'supervisor.config.set') {
          return {
            status: 'configured',
            can_edit: true,
            config: {
              machine_id: params.machine_id,
              machine_label: 'Mac Studio',
              profile: params.profile,
              model: params.model,
              effort: params.effort ?? null
            }
          }
        }
        if (method === 'supervisor.autopilot.get') {
          return {
            can_edit: true,
            all: { workspace_id: '*', label: 'All workspaces', enabled: true, instruction: '', expires_at: null, enabled_by: null, updated_at: null, active: true, mode: 'auto' },
            workspaces: []
          }
        }
        if (method === 'supervisor.autopilot.set') {
          return {
            workspace: { workspace_id: String(params.workspace_id ?? '*'), label: 'All workspaces', enabled: Boolean(params.enabled), instruction: '', expires_at: null, enabled_by: null, updated_at: null, active: Boolean(params.enabled), mode: params.mode ?? 'auto' }
          }
        }
        if (method === 'supervisor.control.get') {
          return { control: { revision: 3, paused: false, killed: false, limits: {} }, usage: { actions: 4, wakes: 2, modelCalls: 9, tokens: 1200, usd: 0.12 } }
        }
        if (method === 'supervisor.control.set') {
          return { control: { revision: 4, paused: Boolean(params.paused), killed: false, limits: {} }, usage: { actions: 4, wakes: 2, modelCalls: 9, tokens: 1200, usd: 0.12 } }
        }
        return { ok: true }
      }
    }

    setSuperagentOpener(async () => ({
      connection: fakeConnection as never,
      offlineReason: () => undefined,
      dispose: () => {}
    }))

    // `/god model opus` opens the overlay directly into the inline model picker with initial filter.
    const godCmd = findSlashCommand('god')!
    godCmd.run('model opus', {} as never)
    expect($overlayState.get().superagent).toBe(true)
    expect($superagent.get().picker).toBe('model')
    expect($superagent.get().pickerFilter).toBe('opus')

    // Wait for async warm-up calls to complete.
    await new Promise(resolve => setTimeout(resolve, 25))
    expect($superagent.get().hub.supervisorConfig.config?.model).toBe('claude-opus-4-6')
    expect(superagentHeaderSummary($superagent.get())).toContain('claude-opus-4-6 (medium)')
    expect(superagentHeaderSummary($superagent.get())).toContain('Autopilot auto')

    // `/effort high` and `/reasoning default` save via supervisor.config.set (never supervisor.send).
    expect(await runSuperagentSlashCommand('/effort high')).toBe(true)
    expect(calls.some(c => c.method === 'supervisor.config.set' && c.params.effort === 'high')).toBe(true)
    expect($superagent.get().notice).toContain('high')

    expect(await runSuperagentSlashCommand('/reasoning default')).toBe(true)
    expect(calls.some(c => c.method === 'supervisor.config.set' && c.params.effort === null)).toBe(true)

    // `/autopilot observe` and `/autopilot off`
    expect(await runSuperagentSlashCommand('/autopilot observe')).toBe(true)
    expect(calls.some(c => c.method === 'supervisor.autopilot.set' && c.params.enabled === true && c.params.mode === 'observe')).toBe(true)
    expect(await runSuperagentSlashCommand('/autopilot off')).toBe(true)
    expect(calls.some(c => c.method === 'supervisor.autopilot.set' && c.params.enabled === false)).toBe(true)

    // `/safety pause`, `/safety resume`, and safe `/safety kill` refusal
    expect(await runSuperagentSlashCommand('/safety pause')).toBe(true)
    expect(calls.some(c => c.method === 'supervisor.control.set' && c.params.paused === true)).toBe(true)
    expect(superagentHeaderSummary($superagent.get())).toContain('PAUSED')

    expect(await runSuperagentSlashCommand('/safety resume')).toBe(true)
    expect(calls.some(c => c.method === 'supervisor.control.set' && c.params.paused === false)).toBe(true)

    expect(await runSuperagentSlashCommand('/safety kill')).toBe(true)
    expect($superagent.get().notice).toContain('owner confirmation')
    expect(calls.some(c => c.method === 'supervisor.control.set' && c.params.killed === true)).toBe(false)

    // None of these slash commands should ever be forwarded to supervisor.send.
    expect(calls.some(c => c.method === 'supervisor.send')).toBe(false)

    // Prefix filtering for inline `/` autocomplete.
    expect(filterSuperagentSlashCommands('/mo').map(c => c.name)).toEqual(['model'])
    expect(filterSuperagentSlashCommands('/eff').map(c => c.name)).toEqual(['effort'])
    expect(filterSuperagentSlashCommands('/model foo')).toEqual([])
  })

  it('detects (this machine) by hostname, local id, or cwd workspace and labels header @(this machine) vs @(remote)', () => {
    const machines = [
      { id: 'tpu-1', label: 'prism-v5p-128_dev_1', health: 'online' as const, readOnly: false, modelsSupported: true, workspaceIds: ['ws-tpu'] },
      { id: 'mac-offline', label: 'Erfans-MacBook-Pro', health: 'offline' as const, readOnly: false, modelsSupported: true, workspaceIds: [] },
      { id: 'mac-online', label: 'Erfans-MacBook-Pro.local', health: 'online' as const, readOnly: false, modelsSupported: true, workspaceIds: ['ws-xerxes'] },
      { id: 'local', label: 'Local', health: 'online' as const, readOnly: false, modelsSupported: true, workspaceIds: [] }
    ]
    const workspaces = {
      'ws-tpu': { id: 'ws-tpu', label: 'EasyDeL', health: 'online' as const, models: [], efforts: [] },
      'ws-xerxes': { id: 'ws-xerxes', label: 'Xerxes-Agents', health: 'online' as const, models: [], efforts: [] }
    }

    // 1. Matches online machine by hostname (stripping .local) over offline duplicate.
    expect(detectLocalMachineId(machines, workspaces, { hostname: 'Erfans-MacBook-Pro.local', cwd: '/tmp' })).toBe('mac-online')
    expect(detectLocalMachineId(machines, workspaces, { hostname: 'erfans-macbook-pro', cwd: '/tmp' })).toBe('mac-online')

    // 2. Falls back to explicit 'local' id when hostname doesn't match.
    expect(detectLocalMachineId(machines, workspaces, { hostname: 'unmatched-host', cwd: '/tmp' })).toBe('local')

    // 3. Falls back to workspace basename matching cwd when no hostname or 'local' machine exists.
    const noLocal = machines.filter(m => m.id !== 'local')
    expect(detectLocalMachineId(noLocal, workspaces, { hostname: 'unmatched-host', cwd: '/Users/erfan/Documents/Projects/Xerxes-Agents' })).toBe('mac-online')

    // Header summary shows @(remote) vs @(this machine).
    const base = initialHubState()
    const remoteView: SuperagentView = {
      phase: 'open',
      hub: {
        ...base,
        connection: { state: 'live' },
        workspaces,
        machines: { phase: 'ready', list: noLocal },
        supervisor: { ...base.supervisor, phase: 'ready' },
        supervisorConfig: {
          ...base.supervisorConfig,
          phase: 'ready',
          status: 'configured',
          canEdit: true,
          config: { machineId: 'tpu-1', machineLabel: 'prism-v5p-128_dev_1', profile: 'cc', model: 'claude-code/opus', effort: 'xhigh' }
        }
      }
    }
    expect(superagentHeaderSummary(remoteView, { hostname: 'Erfans-MacBook-Pro.local', cwd: '/tmp' }))
      .toContain('claude-code/opus (xhigh) · @prism-v5p-128_dev_1 (remote)')

    const localView: SuperagentView = {
      ...remoteView,
      hub: {
        ...remoteView.hub,
        supervisorConfig: {
          ...remoteView.hub.supervisorConfig,
          config: { machineId: 'mac-online', machineLabel: 'Erfans-MacBook-Pro.local', profile: 'cc', model: 'claude-opus-4-6', effort: 'high' }
        }
      }
    }
    expect(superagentHeaderSummary(localView, { hostname: 'Erfans-MacBook-Pro.local', cwd: '/tmp' }))
      .toContain('claude-opus-4-6 (high) · @Erfans-MacBook-Pro.local (this machine)')

    // Model failure detection + smart fallback to (this machine).
    const failedRemoteView: SuperagentView = {
      ...remoteView,
      hub: {
        ...remoteView.hub,
        supervisor: {
          ...remoteView.hub.supervisor,
          messages: [{ id: 'm1', role: 'system', text: 'XERXES could not reach its model: Not logged in', at: '2026-12-07T10:00:00Z', source: 'system' }]
        }
      }
    }
    expect(hasSupervisorModelFailure(failedRemoteView)).toBe(true)
    expect(
      resolveInitialPickerMachine({
        config: failedRemoteView.hub.supervisorConfig,
        initialFilter: '',
        localMachineId: 'mac-online',
        preferLocalMachine: true,
        sortedMachines: noLocal
      })
    ).toEqual({ machineId: 'mac-online', useSavedProfile: false })

    // `/model local` jumps straight to local machine even when remote is healthy.
    expect(
      resolveInitialPickerMachine({
        config: remoteView.hub.supervisorConfig,
        initialFilter: 'local',
        localMachineId: 'mac-online',
        preferLocalMachine: false,
        sortedMachines: noLocal
      })
    ).toEqual({ machineId: 'mac-online', useSavedProfile: false })
  })

  it('runs local-first by default via local daemon superagent.* RPCs, streams superagent_event, and switches /hub <-> /local', async () => {
    const rpcCalls: Array<{ method: string; params: Record<string, unknown> }> = []
    const localGw = {
      request: async (method: string, params: Record<string, unknown> = {}) => {
        rpcCalls.push({ method, params })
        if (method === 'superagent.open') {
          return {
            ok: true,
            hostname: 'Erfans-MacBook-Pro',
            config: { profile: 'openrouter', model: 'anthropic/claude-opus-4-6', effort: 'high' },
            messages: [{ id: 'm0', role: 'xerxes', text: 'Local Superagent ready.', created_at: 1700000000000 }],
            confirmations: [],
            working: false,
            steps: [],
            workspaces: [{ id: 'ws-local', label: 'Xerxes-Agents', health: 'online', project_dir: '/repo', session_count: 2 }],
            autopilot: { enabled: false, mode: 'auto' },
            control: { revision: 1, paused: false, killed: false, limits: {}, usage: { actions: 1, wakes: 0, modelCalls: 2, tokens: 500, usd: 0.02 } }
          }
        }
        if (method === 'superagent.send') return { ok: true, accepted: true, message_id: 'm1' }
        if (method === 'superagent.cancel') return { ok: true, cancelled: true }
        if (method === 'superagent.respond') return { ok: true, state: 'confirmed' }
        if (method === 'superagent.config') {
          return {
            ok: true,
            config: {
              profile: String(params.profile ?? 'openrouter'),
              model: String(params.model ?? 'anthropic/claude-opus-4-6'),
              effort: params.effort === undefined ? 'high' : (params.effort as string | null)
            }
          }
        }
        if (method === 'superagent.list') {
          if (params.kind === 'jobs') return { ok: true, jobs: [] }
          if (params.kind === 'memory') return { ok: true, entries: [{ key: 'pref', kind: 'preference', text: 'Use Bun', tags: ['runtime'] }] }
          if (params.kind === 'schedules') return { ok: true, schedules: [{ id: 's1', name: 'Morning', cron_expr: '0 8 * * *', reason: 'Digest', enabled: true }] }
          if (params.kind === 'control') return { ok: true, control: { revision: 1, paused: false, killed: false, limits: {}, usage: { actions: 1, wakes: 0, modelCalls: 2, tokens: 500, usd: 0.02 } } }
          if (params.kind === 'autopilot') return { ok: true, autopilot: { enabled: false, mode: 'auto' } }
        }
        if (method === 'superagent.control') {
          return {
            ok: true,
            ...(typeof params.paused === 'boolean'
              ? { control: { revision: 2, paused: params.paused, killed: false, limits: {}, usage: { actions: 1, wakes: 0, modelCalls: 2, tokens: 500, usd: 0.02 } } }
              : {}),
            ...(params.autopilot ? { autopilot: params.autopilot } : {})
          }
        }
        return { ok: true }
      }
    }

    bindLocalSuperagentGateway(localGw, () => 'sess-main')
    await openSuperagent()

    expect($superagent.get().mode).toBe('local')
    expect($superagent.get().phase).toBe('open')
    expect($superagent.get().localHostname).toBe('Erfans-MacBook-Pro')
    expect(superagentHeaderSummary($superagent.get())).toContain('openrouter/anthropic/claude-opus-4-6 (high)')
    expect(rpcCalls[0]).toEqual({ method: 'superagent.open', params: { session_key: 'sess-main' } })

    // Live streaming via superagent_event notifications (even when step timestamp matches prior reply)
    handleLocalSuperagentEvent({ kind: 'status', working: true })
    handleLocalSuperagentEvent({ kind: 'step', step: { text: 'Inspecting local repo…', at: 1700000000000 } })
    expect($superagent.get().hub.supervisor.working).toBe(true)
    expect($superagent.get().hub.supervisor.steps?.at(-1)?.text).toBe('Inspecting local repo…')
    expect(liveSteps($superagent.get().hub.supervisor.steps, $superagent.get().hub.supervisor.messages).at(-1)?.text).toBe('Inspecting local repo…')

    handleLocalSuperagentEvent({
      kind: 'confirmation',
      confirmation: { id: 'card-1', tool: 'git.push', summary: 'Push branch', targets: ['origin/main'], state: 'pending', expires_at: 1700000060000 }
    })
    expect(pendingCards($superagent.get()).map(c => c.id)).toEqual(['card-1'])

    await respondToSuperagentCard('card-1', 'confirm')
    expect(rpcCalls.some(c => c.method === 'superagent.respond' && c.params.confirmation_id === 'card-1')).toBe(true)
    expect(pendingCards($superagent.get())).toHaveLength(0)

    handleLocalSuperagentEvent({ kind: 'message', message: { id: 'm2', role: 'xerxes', text: 'Done locally!', created_at: 1700000002000 } })
    handleLocalSuperagentEvent({ kind: 'status', working: false })
    expect($superagent.get().hub.supervisor.messages.at(-1)?.text).toBe('Done locally!')
    expect($superagent.get().hub.supervisor.working).toBe(false)

    // Send, cancel, list, effort, pause, autopilot all route to local superagent.* RPCs
    expect(await sendToSuperagent('Check tests')).toBe(true)
    expect($superagent.get().hub.supervisor.working).toBe(true)
    expect(await cancelSuperagentTurn()).toBe(true)
    expect($superagent.get().hub.supervisor.working).toBe(false)
    await loadSuperagentJobs()
    await loadSuperagentMemoryAndSchedules()
    expect($superagent.get().memory?.list[0]?.key).toBe('pref')
    expect($superagent.get().schedules?.list[0]?.name).toBe('Morning')

    expect(await runSuperagentSlashCommand('/effort medium')).toBe(true)
    expect(rpcCalls.some(c => c.method === 'superagent.config' && c.params.effort === 'medium')).toBe(true)
    expect(await runSuperagentSlashCommand('/safety pause')).toBe(true)
    expect(rpcCalls.some(c => c.method === 'superagent.control' && c.params.paused === true)).toBe(true)
    expect(await runSuperagentSlashCommand('/autopilot on')).toBe(true)
    expect(rpcCalls.some(c => c.method === 'superagent.control' && Boolean(c.params.autopilot))).toBe(true)

    // `/hub` switches to remote Hub mode and `/local` switches right back to local mode!
    setSuperagentOpener(async () => ({ error: 'No remote Hub configured' }))
    expect(await runSuperagentSlashCommand('/hub')).toBe(true)
    expect($superagent.get().mode).toBe('hub')
    expect($superagent.get().phase).toBe('failed')

    expect(await runSuperagentSlashCommand('/local')).toBe(true)
    expect($superagent.get().mode).toBe('local')
    expect($superagent.get().phase).toBe('open')

    // Live tasks streaming via superagent_event { kind: 'tasks' } populates hub.tasks + selectSuperagentSessionRoster.
    handleLocalSuperagentEvent({
      kind: 'tasks',
      tasks: [
        {
          id: 'idle-unrelated',
          workspace_id: 'ws-local',
          workspace_label: 'Xerxes-Agents',
          title: 'Unrelated old idle session',
          status: 'idle',
          model: 'claude-opus-4-6',
          active_subagents: 0,
          total_subagents: 0,
          pending_count: 0,
          updated_at: '2026-12-08T01:00:00Z'
        },
        {
          id: 'done-started-1234',
          workspace_id: 'ws-local',
          workspace_label: 'Xerxes-Agents',
          title: 'Audit auth routes',
          status: 'idle',
          model: 'claude-code/opus',
          active_subagents: 0,
          total_subagents: 0,
          pending_count: 0,
          updated_at: '2026-12-08T01:02:00Z',
          relation: 'started',
          touched_at: 1700000010000
        },
        {
          id: 'wait-99990000',
          workspace_id: 'ws-local',
          workspace_label: 'Xerxes-Agents',
          title: 'Deploy staging migration',
          status: 'waiting',
          model: 'claude-code/opus',
          active_subagents: 0,
          total_subagents: 0,
          pending_count: 1,
          updated_at: '2026-12-08T01:03:00Z',
          relation: 'steered',
          touched_at: 1700000020000
        },
        {
          id: 'work-abcdef1234',
          workspace_id: 'ws-local',
          workspace_label: 'Xerxes-Agents',
          title: 'Research Bun SQLite WAL mode',
          status: 'working',
          model: 'openrouter/anthropic/claude-opus-4-6',
          activity: 'DuckDuckGoSearch',
          active_subagents: 2,
          total_subagents: 3,
          pending_count: 0,
          updated_at: '2026-12-08T01:04:00Z',
          relation: 'started',
          touched_at: 1700000030000
        }
      ]
    })

    const localRoster = selectSuperagentSessionRoster($superagent.get())
    expect(localRoster.workingCount).toBe(1)
    expect(localRoster.waitingCount).toBe(1)
    expect(localRoster.sessions.map(s => `${s.id}:${s.status}:${s.relation ?? ''}`)).toEqual([
      'work-abcdef1234:working:started',
      'wait-99990000:waiting:steered',
      'done-started-1234:done:started'
    ])
    expect(localRoster.sessions[0]?.activity).toBe('DuckDuckGoSearch')
    expect(localRoster.sessions[0]?.activeSubagents).toBe(2)
    expect($superagent.get().hub.tasks['ws-local:work-abcdef1234']?.title).toBe('Research Bun SQLite WAL mode')
  })

  it('selectSuperagentSessionRoster works in Hub mode across job-attached, confirmation-touched, and active sessions', () => {
    const base = initialHubState()
    const hubView: SuperagentView = {
      phase: 'open',
      mode: 'hub',
      hub: {
        ...base,
        connection: { state: 'live' },
        workspaces: {
          'ws-api': { id: 'ws-api', label: 'Backend API', health: 'online', models: [], efforts: [] }
        },
        workspaceOrder: ['ws-api'],
        tasks: {
          'ws-api:t-job': {
            workspaceId: 'ws-api',
            id: 't-job',
            title: 'Verify migration',
            status: 'idle',
            model: 'claude-opus-4-6',
            goalSummary: '',
            pendingCount: 0,
            interactionIds: [],
            agents: { total: 0, active: 0 },
            updatedAt: '2026-12-08T01:00:00Z',
            stale: false,
            interrupted: false,
            activity: { kind: 'none' }
          },
          'ws-api:t-steer': {
            workspaceId: 'ws-api',
            id: 't-steer',
            title: 'Patch rate limiter',
            status: 'working',
            model: 'claude-sonnet-4-6',
            goalSummary: '',
            pendingCount: 0,
            interactionIds: [],
            agents: { total: 1, active: 1 },
            updatedAt: '2026-12-08T01:05:00Z',
            stale: false,
            interrupted: false,
            activity: { kind: 'tool', name: 'FileEdit' }
          },
          'ws-api:t-unrelated': {
            workspaceId: 'ws-api',
            id: 't-unrelated',
            title: 'Old idle thread',
            status: 'idle',
            model: 'claude-opus-4-6',
            goalSummary: '',
            pendingCount: 0,
            interactionIds: [],
            agents: { total: 0, active: 0 },
            updatedAt: '2026-12-07T01:00:00Z',
            stale: false,
            interrupted: false,
            activity: { kind: 'none' }
          }
        },
        supervisor: {
          ...base.supervisor,
          phase: 'ready',
          confirmations: [
            { id: 'c1', tool: 'task.steer', summary: 'Steer rate limiter', targets: ['ws-api:t-steer'], state: 'confirmed' }
          ]
        }
      },
      jobs: {
        phase: 'ready',
        list: [
          {
            id: 'job-1',
            workspaceId: 'ws-api',
            objective: 'Ship migration',
            criteria: [],
            status: 'running',
            attempt: 1,
            maxAttempts: 3,
            strategy: 'default',
            taskId: 't-job',
            verifierTaskId: null,
            evidence: [],
            updatedAt: '2026-12-08T01:01:00Z'
          }
        ]
      }
    }

    const roster = selectSuperagentSessionRoster(hubView)
    expect(roster.workingCount).toBe(1)
    expect(roster.waitingCount).toBe(0)
    expect(roster.sessions.map(s => `${s.id}:${s.status}:${s.relation ?? ''}`)).toEqual([
      't-steer:working:steered',
      't-job:done:job'
    ])
    expect(roster.sessions[0]?.activity).toBe('FileEdit')
  })

  it('upserts structured steps by id in place and collapses consecutive tool calls cleanly', async () => {
    const localGw = {
      request: async (method: string) => {
        if (method === 'superagent.open') {
          return {
            ok: true,
            hostname: 'Erfans-MacBook-Pro',
            config: { profile: 'claude-code', model: 'claude-code/opus', effort: 'high' },
            messages: [],
            confirmations: [],
            working: true,
            steps: [],
            workspaces: []
          }
        }
        return { ok: true }
      }
    }
    bindLocalSuperagentGateway(localGw, () => 'sess-steps')
    await openSuperagent()

    // 1. Same id running -> error merges in place (never 2 duplicate steps).
    handleLocalSuperagentEvent({
      kind: 'step',
      step: { id: 'gh-1', kind: 'tool', tool: 'github_read', text: 'GitHub erfanzar/EasyDeL (issues)', state: 'running', at: 1700000001000 }
    })
    handleLocalSuperagentEvent({
      kind: 'step',
      step: { id: 'gh-1', kind: 'tool', tool: 'github_read', text: 'GitHub erfanzar/EasyDeL (issues)', state: 'error', at: 1700000002000 }
    })
    expect($superagent.get().hub.supervisor.steps).toHaveLength(1)
    expect($superagent.get().hub.supervisor.steps?.[0]).toMatchObject({
      id: 'gh-1',
      kind: 'tool',
      tool: 'github_read',
      state: 'error'
    })

    // 2. Interleaved say narration + 5 web_fetch + 2 web_search + 1 running tool collapse cleanly.
    handleLocalSuperagentEvent({
      kind: 'step',
      step: { id: 'say-1', kind: 'say', text: 'Checking docs and release notes next.', state: 'done', at: 1700000003000 }
    })
    for (let i = 1; i <= 5; i += 1) {
      handleLocalSuperagentEvent({
        kind: 'step',
        step: { id: `fetch-${i}`, kind: 'tool', tool: 'web_fetch', text: `Fetching docs page ${i}`, state: 'done', at: 1700000003000 + i * 100 }
      })
    }
    for (let i = 1; i <= 2; i += 1) {
      handleLocalSuperagentEvent({
        kind: 'step',
        step: { id: `search-${i}`, kind: 'tool', tool: 'web_search', text: `Searching web: "query ${i}"`, state: 'done', at: 1700000004000 + i * 100 }
      })
    }
    handleLocalSuperagentEvent({
      kind: 'step',
      step: { id: 'run-live', kind: 'tool', tool: 'workspace_read', text: 'Reading README.md', state: 'running', at: 1700000005000 }
    })

    const compacted = compactSuperagentLiveSteps($superagent.get().hub.supervisor.steps ?? [])
    expect(compacted.items).toEqual([
      { kind: 'tool_single', id: 'gh-1', text: 'GitHub erfanzar/EasyDeL (issues)', state: 'error' },
      { kind: 'say', id: 'say-1', text: 'Checking docs and release notes next.' },
      { kind: 'tool_group', id: 'group:fetch-1:7', total: 7, failedCount: 0, summary: 'Used 7 tools (fetch ×5 · search ×2)' }
    ])
    expect(compacted.activeText).toBe('Reading README.md')
  })

  it('parses Dots, World Watchers, and Inbox, routes dot_id switching & controls, streams live events, and degrades on older Hubs', async () => {
    const parsedDots = parseSuperagentDots({
      dots: [
        {
          id: 'dot-1',
          name: 'easydel-watcher',
          charter: 'Track EasyDeL releases',
          status: 'active',
          workspace_id: 'ws-local',
          cadence_cron: '0 9 * * *',
          timezone: 'UTC',
          next_wake_at: 1700010000000,
          last_wake_at: 1700000000000,
          last_outcome: 'silent_noop',
          last_summary: 'No new release',
          silent_ticks: 4,
          wake_count: 6,
          depth: 1,
          memory_count: 3
        },
        { bad: true }
      ]
    })
    expect(parsedDots).toHaveLength(1)
    expect(parsedDots[0]).toMatchObject({ id: 'dot-1', name: 'easydel-watcher', silentTicks: 4, wakeCount: 6, memoryCount: 3 })

    const parsedWatches = parseSuperagentWatches({
      watches: [
        {
          id: 'w-1',
          dot_id: 'dot-1',
          name: 'EasyDeL Releases',
          kind: 'github',
          target: 'erfanzar/EasyDeL',
          view: 'releases',
          interval_seconds: 900,
          enabled: true,
          last_checked_at: 1700000000000,
          last_changed_at: 1700000000000,
          change_count: 2,
          last_preview: 'v0.1.5 released',
          last_error: null
        },
        { id: 'bad-kind', name: 'Nope', kind: 'ftp', target: 'x' }
      ]
    })
    expect(parsedWatches).toHaveLength(1)
    expect(parsedWatches[0]).toMatchObject({ id: 'w-1', kind: 'github', target: 'erfanzar/EasyDeL', view: 'releases', changeCount: 2 })

    const parsedInbox = parseSuperagentInbox({
      items: [
        { id: 'in-1', dot_id: 'dot-1', dot_name: 'easydel-watcher', kind: 'alert', title: 'New release v0.1.5', body: 'Published 2m ago', read: false, created_at: 1700000005000 },
        { invalid: true }
      ],
      unread_count: 1
    })
    expect(parsedInbox.items).toHaveLength(1)
    expect(parsedInbox.unreadCount).toBe(1)

    const calls: Array<{ method: string; params: Record<string, unknown> }> = []
    const localGw = {
      request: async (method: string, params: Record<string, unknown> = {}) => {
        calls.push({ method, params })
        if (method === 'superagent.open') {
          const isDot = params.dot_id === 'dot-1'
          return {
            ok: true,
            hostname: 'Erfans-MacBook-Pro',
            config: { profile: 'claude-code', model: 'claude-code/opus', effort: 'high' },
            messages: [
              { id: isDot ? 'dm1' : 'mm1', role: 'xerxes', text: isDot ? 'Dot thread ready.' : 'Main thread ready.', created_at: 1700000000000 }
            ],
            confirmations: [],
            working: false,
            steps: [],
            workspaces: [],
            dots: [
              {
                id: 'dot-1',
                name: 'easydel-watcher',
                charter: 'Track EasyDeL releases',
                status: 'active',
                workspace_id: 'ws-local',
                cadence_cron: '0 9 * * *',
                timezone: 'UTC',
                next_wake_at: null,
                last_wake_at: null,
                last_outcome: 'silent_noop',
                last_summary: 'Quiet check',
                silent_ticks: 4,
                wake_count: 6,
                depth: 1,
                memory_count: 2
              }
            ],
            active_dot: isDot ? { id: 'dot-1', name: 'easydel-watcher', charter: 'Track EasyDeL releases', status: 'active', workspace_id: 'ws-local', cadence_cron: '0 9 * * *', timezone: 'UTC', next_wake_at: null, last_wake_at: null, last_outcome: 'silent_noop', last_summary: 'Quiet check', silent_ticks: 4, wake_count: 6, depth: 1, memory_count: 2 } : null,
            inbox_unread: 1
          }
        }
        if (method === 'superagent.list') {
          if (params.kind === 'dots') return { ok: true, dots: [{ id: 'dot-1', name: 'easydel-watcher', charter: 'Track EasyDeL releases', status: 'paused', workspace_id: null, cadence_cron: '0 9 * * *', timezone: 'UTC', next_wake_at: null, last_wake_at: null, last_outcome: null, last_summary: null, silent_ticks: 4, wake_count: 6, depth: 1, memory_count: 2 }] }
          if (params.kind === 'watches') return { ok: true, watches: [{ id: 'w-1', dot_id: 'dot-1', name: 'EasyDeL', kind: 'github', target: 'erfanzar/EasyDeL', view: 'releases', interval_seconds: 900, enabled: true, last_checked_at: null, last_changed_at: null, change_count: 2, last_preview: null, last_error: null }] }
          if (params.kind === 'inbox') return { ok: true, items: [{ id: 'in-1', dot_id: 'dot-1', dot_name: 'easydel-watcher', kind: 'alert', title: 'New release', body: 'v0.1.5', read: false, created_at: 1700000005000 }], unread_count: 1 }
        }
        if (method === 'superagent.control') return { ok: true, unread_count: 0 }
        if (method === 'superagent.send') return { ok: true, accepted: true }
        return { ok: true }
      }
    }

    bindLocalSuperagentGateway(localGw, () => 'sess-dots')
    await openSuperagent()
    expect($superagent.get().dots?.list[0]?.name).toBe('easydel-watcher')
    expect($superagent.get().inboxUnread).toBe(1)

    // Switch into child Dot via `/agent easydel-watcher` and verify dot_id forwarded on open & send!
    expect(await runSuperagentSlashCommand('/agent easydel-watcher')).toBe(true)
    expect($superagent.get().activeDotId).toBe('dot-1')
    expect($superagent.get().activeDot?.name).toBe('easydel-watcher')
    expect(calls.some(c => c.method === 'superagent.open' && c.params.dot_id === 'dot-1')).toBe(true)

    expect(await sendToSuperagent('Check tags now')).toBe(true)
    expect(calls.some(c => c.method === 'superagent.send' && c.params.dot_id === 'dot-1' && c.params.text === 'Check tags now')).toBe(true)

    // Return to main Superagent via `/agent main`
    expect(await runSuperagentSlashCommand('/agent main')).toBe(true)
    expect($superagent.get().activeDotId).toBeNull()

    // Control Dot, Control Watch, Load Inbox, Mark Read, and Live Events
    expect(await controlSuperagentDot('dot-1', 'pause')).toBe(true)
    expect(calls.some(c => c.method === 'superagent.control' && (c.params.dot as { action?: string } | undefined)?.action === 'pause')).toBe(true)
    expect(await controlSuperagentWatch('w-1', 'check_now')).toBe(true)
    expect(calls.some(c => c.method === 'superagent.control' && (c.params.watch as { action?: string } | undefined)?.action === 'check_now')).toBe(true)

    await loadSuperagentInbox()
    expect($superagent.get().inbox?.unreadCount).toBe(1)
    expect(await markSuperagentInboxRead('in-1')).toBe(true)
    expect($superagent.get().inbox?.unreadCount).toBe(0)

    handleLocalSuperagentEvent({
      kind: 'inbox',
      item: { id: 'in-2', dot_id: 'dot-1', dot_name: 'easydel-watcher', kind: 'briefing', title: 'Daily briefing', body: 'All clear', read: false, created_at: 1700000010000 },
      unread_count: 1
    })
    expect($superagent.get().inboxUnread).toBe(1)
    expect($superagent.get().inbox?.list[0]?.id).toBe('in-2')

    handleLocalSuperagentEvent({
      kind: 'dots',
      dots: [{ id: 'dot-1', name: 'easydel-watcher', charter: 'Updated', status: 'active', workspace_id: null, cadence_cron: '0 9 * * *', timezone: 'UTC', next_wake_at: null, last_wake_at: null, last_outcome: 'acted', last_summary: 'Posted briefing', silent_ticks: 4, wake_count: 7, depth: 1, memory_count: 3 }]
    })
    expect($superagent.get().dots?.list[0]?.wakeCount).toBe(7)

    // Older Hub graceful unsupported degradation
    disposeSuperagent()
    bindLocalSuperagentGateway(undefined)
    const olderHub = {
      connect: () => {},
      close: () => {},
      status: () => ({ state: 'live' as const }),
      helloInfo: () => ({ userId: 'owner-1' }),
      onStatus: () => () => {},
      onNotice: () => () => {},
      subscribe: () => ({ dispose: () => {}, cursor: () => undefined }),
      request: async (method: string) => {
        if (method === 'supervisor.dots.list' || method === 'supervisor.watches.list' || method === 'supervisor.inbox.list') {
          throw new Error(`method_not_found: ${method}`)
        }
        return { ok: true }
      }
    }
    await openSuperagent(async () => ({ connection: olderHub as never, offlineReason: () => undefined, dispose: () => {} }))
    await Promise.all([loadSuperagentDots(), loadSuperagentWatches(), loadSuperagentInbox()])
    expect($superagent.get().dots?.phase).toBe('unsupported')
    expect($superagent.get().watches?.phase).toBe('unsupported')
    expect($superagent.get().inbox?.phase).toBe('unsupported')
  })
})
