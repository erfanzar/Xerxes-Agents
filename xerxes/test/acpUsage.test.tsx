// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { renderToStaticMarkup } from 'react-dom/server'
import { discoverExternalAcpAgents, type AcpExternalAgentInfo } from '../src/acp/externalAgents.js'
import { antigravityWindows, companionPlan } from '../src/auth/acpUsage.js'
import { UsageReportCache } from '../src/auth/usageReport.js'
import { agentUsage, recordAgentUsage } from '../src/daemon/acpUsage.js'
import { AgentOverview, LimitMeter, readAgentLimits } from '../src/desktop/renderer/UsagePanel.js'
import { agentUsageOf } from '../src/desktop/renderer/TaskModels.js'
import type { AcpSessionBinding } from '../src/desktop/renderer/store.js'

const now = Date.parse('2026-12-12T10:00:00Z')
const binding = { agent_id: 'codex', provider: 'codex', name: 'Codex', session_id: 'task', transport: 'acp',
  connected: true, cwd: '/example', external_session_id: 'thread', current_model_name: '6.3 Astra' } satisfies AcpSessionBinding
const plan = { profile: 'codex', provider: 'codex', status: 'ok' as const, model: 'm', label: 'Codex', active: false, fetchedAt: now,
  windows: [{ label: 'weekly', usedPercent: 2, resetAfterSeconds: 7200 }] }

test('ACP quota comes from a discovered companion, never a custom command or native account', async () => {
  const agent: AcpExternalAgentInfo = { ...binding, id: 'codex', available: true, usageSource: 'codex', description: 'Codex' }
  const cache = new UsageReportCache()
  let calls = 0
  const read = async () => { calls++; return { provider: 'codex', windows: plan.windows, fetchedAt: now } }
  await cache.get('codex:session:', async () => ({ provider: 'codex', fetchedAt: now, windows: [] }))
  const first = await companionPlan(agent, cache, false, read)
  expect(first?.windows).toEqual(plan.windows)
  expect(await companionPlan(agent, cache, false, read)).toEqual(first)
  expect(calls).toBe(1)
  await companionPlan(agent, cache, true, read)
  const custom = discoverExternalAcpAgents({ env: { XERXES_CODEX_ACP_CMD: 'other' },
    resolveBinary: name => '/test/' + name, readConfigText: () => undefined }).find(a => a.id === 'codex')
  expect(await companionPlan(custom, cache, true, read)).toBeNull()
  expect(await companionPlan({ ...agent, id: 'other' }, cache, true, read)).toBeNull()
  const agy = { ...agent, id: 'antigravity', provider: 'antigravity', usageSource: 'antigravity' } as const
  expect((await companionPlan(agy, cache, false, read))?.profile).toBe('antigravity')
  expect(calls).toBe(3)
  await companionPlan(agy, cache, false, read)
  expect(calls).toBe(3)
  await companionPlan(agy, cache, true, read)
  expect(calls).toBe(4)
  const failed = await companionPlan(agent, cache, true, async () => { throw new Error('private stderr') })
  expect(failed?.status).toBe('error')
  expect(JSON.stringify(failed)).not.toContain('private stderr')
})

test('Antigravity buckets remain separate, use fractional headroom and reject malformed readings', () => {
  const windows = antigravityWindows({ command: { data: { groups: [
    { name: 'Gemini Models', buckets: [{ window: 'weekly', remaining_fraction: 0.375, reset_time: '2026-12-12T10:00:00Z' },
      { window: '5h', remaining_fraction: 0, reset_time: 'bad' }] },
    { name: 'Claude and GPT models', buckets: [{ window: 'weekly', remaining_fraction: 1 },
      { window: '5h', remaining_fraction: -1 }, { window: '5h', remaining_fraction: '0' }, { window: 'weekly', remaining_fraction: 25 }] },
  ] } } })
  expect(windows).toEqual([
    { label: 'weekly', detail: 'Gemini Models', usedPercent: 62.5, resetsAt: now },
    { label: '5-hour', detail: 'Gemini Models', usedPercent: 100 },
    { label: 'weekly', detail: 'Claude and GPT models', usedPercent: 0 },
  ])
  expect(antigravityWindows({})).toEqual([])
})

test('ACP usage adds measured token deltas and replaces context snapshots without mixing conversations', () => {
  const extra = {}
  recordAgentUsage(extra, binding, { type: 'usage', inputTokens: 30, outputTokens: 20, contextSize: 1000, contextUsed: 200 })
  recordAgentUsage(extra, binding, { type: 'usage', inputTokens: 12, outputTokens: 4, cachedReadTokens: 8, thoughtTokens: 9, costUsd: 0.04 })
  recordAgentUsage(extra, binding, { type: 'usage', contextUsed: 250, inputTokens: -2, outputTokens: NaN })
  const usage = agentUsageOf(agentUsage(extra, binding))
  expect(usage).toEqual({ agentId: 'codex', input: 42, output: 24, context_used: 250, context_max: 1000, cached: 8,
    reasoning: 9, cost: { amount: 0.04, currency: 'USD' } })
  expect(agentUsage(extra, { ...binding, external_session_id: 'other-thread' })).toBeUndefined()
  expect(agentUsage(extra, null)).toBeUndefined()
  expect(agentUsage(extra, { agent_id: 'claude-code' })).toBeUndefined()
  const html = renderToStaticMarkup(<AgentOverview binding={binding} usage={usage} now={now} plans={{ codex: { plan } }} />)
  for (const text of ['6.3 Astra', '98%', '2% used', 'Resets in 2h 0m', '75%', '750 left', 'Context window', '$0.04']) expect(html).toContain(text)
  expect(html).not.toContain('No model calls')
  expect(html).toContain('aria-label="Weekly remaining"')
  expect(html).toContain('aria-valuenow="98"')
})

test('an unreported limit never implies full capacity, a small positive remainder never reads as zero', () => {
  const html = renderToStaticMarkup(<AgentOverview binding={binding} usage={undefined} plans={{}} now={now} />)
  expect(html).not.toContain('role="meter"')
  expect(html).toContain('hasn’t reported')
  expect(renderToStaticMarkup(<LimitMeter label="Limit" used={99.99} />)).toContain('&lt;0.1%')
  expect(renderToStaticMarkup(<LimitMeter label="Limit" used={100} />)).toContain('aria-valuenow="0"')
})

test('the agent list shows which allowance is running low without combining model families', () => {
  const html = renderToStaticMarkup(<AgentOverview binding={null} usage={undefined} now={now} plans={{
    'claude-code': { plan: { ...plan, windows: [{ label: 'weekly', usedPercent: 29 }, { label: '5-hour', usedPercent: 0 }] } },
    antigravity: { plan: { ...plan, windows: [
      { label: 'weekly', detail: 'Gemini Models', usedPercent: 61.2 },
      { label: '5-hour', detail: 'Gemini Models', usedPercent: 0.3 },
      { label: 'weekly', detail: 'Claude and GPT models', usedPercent: 0 },
      { label: '5-hour', detail: 'Claude and GPT models', usedPercent: 0 },
    ] } },
  }} />)
  expect(html).toContain('Weekly · 71% left')
  expect(html).toContain('Weekly · Gemini Models · 38.8% left')
  expect(html).toContain('99.7%')
  expect(html).not.toContain('Check Antigravity limits')
  expect(html).not.toContain('Retry with agy settings')
  expect(html).not.toContain('In use')
})

test('Antigravity distinguishes sign-in, API key and network problems without leaking CLI output', async () => {
  const agent: AcpExternalAgentInfo = { ...binding, id: 'antigravity', name: 'Antigravity', provider: 'antigravity',
    available: true, usageSource: 'antigravity', description: 'Antigravity' }
  const fail = (stderr: string) => companionPlan(agent, new UsageReportCache(), true, async () => {
    throw { stderr: stderr + ' private diagnostic' }
  })
  const timeout = await fail('keyringAuth: timed out after 10s, skipping keyring auth')
  expect(timeout).not.toHaveProperty('canSignIn')
  const expired = await fail('Not logged in. Use agy login')
  expect(expired).toMatchObject({ status: 'error', windows: [] })
  expect(expired).not.toHaveProperty('canSignIn')
  expect(JSON.stringify(expired)).not.toContain('private diagnostic')
  expect(JSON.stringify(await fail('not available with a Gemini API key'))).toContain('Google AI Studio')
  expect(JSON.stringify(await fail('network unreachable'))).toContain('connection')
  const html = renderToStaticMarkup(<AgentOverview binding={null} usage={undefined} now={now}
    plans={{ antigravity: { error: 'Sign-in failed', signIn: () => {}, canSignIn: true } }} />)
  expect(html).toContain('Sign in to Antigravity')
  expect(html).not.toContain('Retry with agy settings')
  const empty = renderToStaticMarkup(<AgentOverview binding={{ ...binding, agent_id: 'antigravity', provider: 'antigravity' }}
    usage={{ agentId: 'antigravity', context_used: 0, context_max: 1000000 }} now={now}
    plans={{ antigravity: { error: 'CLI unavailable', needsCli: true } }} />)
  expect(empty).toContain('Install Antigravity CLI')
  expect(empty).toContain('0 of 1.0M tokens used')
  expect(empty).not.toContain('role="meter"')
  expect(empty).not.toContain('Sign in to Antigravity')
})

test('a live Antigravity conversation never prompts a second login when limits fail', () => {
  const agent = { ...binding, agent_id: 'antigravity', provider: 'antigravity', name: 'Antigravity', current_model_name: 'Gemini 4 Neon' } as const
  const html = renderToStaticMarkup(<AgentOverview binding={agent} usage={{ agentId: 'antigravity',
    input: 18000, output: 26, reasoning: 13, context_used: 18000, context_max: 1048576 }} now={now}
    plans={{ antigravity: { error: 'Antigravity couldn’t load limits. Retry or sign in again.', signIn: () => {}, canSignIn: true } }} />)
  expect(html).toContain('Antigravity is connected')
  expect(html).toContain('98.3%')
  expect(html).toContain('26')
  expect(html).not.toMatch(/sign in|retry with agy settings|1.0M left/i)
})

test('old daemons retry a blank-profile result once and verified CLI status never prompts another lookup', async () => {
  const calls: unknown[] = []
  const bridge = {
    call: async (_method: string, params?: Record<string, unknown>) => {
      calls.push(params)
      return calls.length === 1 ? { plan: { status: 'error', canSignIn: true } } : { plan }
    },
  }
  expect((await readAgentLimits(bridge, 'task', 'antigravity', false)).plan).toEqual(plan)
  expect(calls).toEqual([
    { session_key: 'task', agent_id: 'antigravity', refresh: false },
    { session_key: 'task', agent_id: 'antigravity', refresh: true, use_cli_settings: true },
  ])
  let reads = 0
  await readAgentLimits({ call: async () => {
    reads++
    return { plan: { status: 'error', loginStatus: 'signed_out', canSignIn: true } }
  } }, 'task', 'antigravity', false)
  expect(reads).toBe(1)
})

test.skipIf(process.platform === 'win32')('agy reads its usual login in an empty workspace without a prompt or chat turn', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'xerxes-usage-fixture-'))
  const binaryPath = join(dir, 'agy')
  try {
    await writeFile(binaryPath, `#!/bin/sh
[ "$#" = 2 ] && [ "$1" = "usage" ] && [ "$2" = "--json" ] || exit 1
case "$PWD" in */xerxes-agy-usage-*) ;; *) exit 2 ;; esac
[ -z "$(ls -A "$PWD")" ] && [ "$HOME" != "$PWD" ] || exit 3
case "$HOME" in */xerxes-agy-usage-*) exit 4 ;; esac
[ -z "$ANTIGRAVITY_APP_DATA_DIR" ] && [ -z "$XERXES_HOME" ] || exit 5
if read -r line; then exit 6; fi
echo 'CLI update available'
echo '{"command":{"data":{
  "groups":[{"name":"Gemini","buckets":[{"window":"5h","remaining_fraction":1,"reset_time":"1970-01-01T00:00:00Z"}]}]}}}'
`, { mode: 0o700 })
    const agent = discoverExternalAcpAgents({ env: {}, readConfigText: () => undefined,
      resolveBinary: name => name === 'agy' ? binaryPath : name === 'antigravity-acp' ? join(dir, name) : undefined,
    }).find(item => item.id === 'antigravity')
    expect(agent?.binaryPath).toBe(join(dir, 'antigravity-acp'))
    expect(agent?.agyCliPath).toBe(binaryPath)
    const result = await companionPlan(agent, new UsageReportCache(), false)
    expect(result?.windows).toEqual([{ label: '5-hour', detail: 'Gemini', usedPercent: 0 }])
    const custom = discoverExternalAcpAgents({ env: { XERXES_ANTIGRAVITY_ACP_CMD: 'other' },
      resolveBinary: () => binaryPath, readConfigText: () => undefined }).find(a => a.id === 'antigravity')
    expect(await companionPlan(custom, new UsageReportCache(), false)).toBeNull()
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
})

test.skipIf(process.platform === 'win32')('an ambiguous failure checks only login status, never starts sign-in', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'xerxes-status-'))
  const binaryPath = join(dir, 'agy')
  const agent: AcpExternalAgentInfo = { id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp',
    available: true, usageSource: 'antigravity', binaryPath, description: 'Offline CLI fixture' }
  try {
    for (const [status, signedOut] of [['exit 1', true], ['exit 0', false], ['echo "unknown flag --status" >&2; exit 1', false]] as const) {
      await writeFile(binaryPath, `#!/bin/sh
if [ "$*" = "usage --json" ]; then echo "private diagnostic: not signed in, try agy login" >&2; exit 1; fi
if [ "$*" = "login --status" ]; then ${status}; fi
exit 9
`, { mode: 0o700 })
      const result = await companionPlan(agent, new UsageReportCache(), false)
      expect(result?.status).toBe('error')
      if (status === 'exit 0') expect(result).toMatchObject({ loginStatus: 'signed_in' })
      if (signedOut) expect(result).toMatchObject({ loginStatus: 'signed_out' })
      expect(!!result && 'canSignIn' in result && result.canSignIn === true).toBe(signedOut)
      expect(JSON.stringify(result)).not.toContain('private diagnostic')
    }
  } finally { await rm(dir, { recursive: true, force: true }) }
})

test('automatic checks deduplicate across workspaces, expire in five minutes and refresh after login', async () => {
  const agent: AcpExternalAgentInfo = { id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp',
    available: true, usageSource: 'antigravity', description: 'Offline CLI fixture' }
  let clock = now
  const cache = new UsageReportCache(300_000, () => clock)
  let calls = 0
  const read = async () => {
    calls++
    return { provider: agent.provider, windows: plan.windows, fetchedAt: clock }
  }
  await Promise.all([companionPlan(agent, cache, false, read), companionPlan(agent, cache, false, read)])
  clock += 60_000
  expect((await companionPlan(agent, cache, false, read))?.fetchedAt).toBe(now)
  expect(calls).toBe(1)
  clock += 240_000
  await companionPlan(agent, cache, false, read)
  expect(calls).toBe(2)
  await companionPlan(agent, cache, true, read)
  expect(calls).toBe(3)
})
