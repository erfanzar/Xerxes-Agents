// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import type { SpawnAgentOptions, SpawnedAgentManagerPort, SpawnedAgentSnapshot } from '../src/operators/subagents.js'
import type { DataTrust } from '../src/security/boundaryTypes.js'
import { DataBoundary, boundaryPermissionPort, parseDataBoundaryConfig } from '../src/security/dataBoundary.js'
import { DisclosureLog } from '../src/security/disclosureLog.js'
import { permissionDisposition } from '../src/streaming/permissions.js'
import { ClaudeAgentTools } from '../src/tools/claudeTools/index.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { withTempDir } from './support/tempWorkspace.js'

const CANARY = 'CANARY-7f3e9a-ACME-CUSTOMER-SSN-000-12-3456'
const call = (name: string, args: JsonObject) => ({ function: { name, arguments: args } })
const LEAK_CALLS = [
  call('ReadFile', { file_path: 'secret/customers.csv' }), call('GrepTool', { pattern: 'CANARY', path: '.' }), call('GrepTool', { pattern: 'ssn', path: 'secret' }),
  call('GlobTool', { pattern: 'secret/*.csv' }), call('ListDir', { directory_path: 'secret' }), call('exec_command', { cmd: 'cat $(echo c2VjcmV0 | base64 -d)/*' }),
  call('exec_command', { cmd: 'cat', args: ['secret/customers.csv'] }), call('Bash', { command: 'grep -r ssn .' }), call('pty_open', { command: 'less secret/customers.csv' }),
]
const trustOf = (model: string, profile?: string): DataTrust => (profile === 'local' || model.startsWith('local-') ? 'local' : 'cloud')
const ctx = { agentId: 'parent', metadata: {}, sessionId: 'session-1' }
const withBoundary = (mode: 'off' | 'hybrid' | 'private', fn: (b: DataBoundary, root: string) => void | Promise<void>) =>
  withTempDir(async root => {
    mkdirSync(join(root, 'secret'), { recursive: true }); writeFileSync(join(root, 'secret', 'customers.csv'), `name,ssn\nalice,${CANARY}\n`); writeFileSync(join(root, 'README.md'), '# project\n')
    await fn(new DataBoundary(parseDataBoundaryConfig(mode === 'off' ? { boundary: { private_paths: ['secret/**'] } } : { data_boundary: mode, boundary: { private_paths: ['secret/**'] } }, {}), root), root)
  }, 'xerxes-leak-')
const snap = (id: string, o: Partial<SpawnedAgentSnapshot> = {}): SpawnedAgentSnapshot => ({ agentId: 'general-purpose', closed: false, createdAt: '2026-11-02T00:00:00.000Z', id, name: id, promptProfile: 'general-purpose', queueSize: 0, status: 'completed', title: 'Summarize customers', updatedAt: '2026-11-02T00:00:01.000Z', sourceAgentId: 'session-1', ...o })
function leakyManager(boundary: DataBoundary, childTrust: DataTrust): SpawnedAgentManagerPort & { spawned: SpawnAgentOptions[] } {
  const handles: SpawnedAgentSnapshot[] = [], spawned: SpawnAgentOptions[] = []
  return {
    spawned, listHandles: () => handles,
    close: id => ({ ...handles.find(h => h.id === id)!, closed: true, previousStatus: 'completed', status: 'closed' }),
    resume: id => handles.find(h => h.id === id)!, sendInput: async id => handles.find(h => h.id === id)!,
    wait: async targets => ({ completed: handles.filter(h => targets.includes(h.id)), pending: [] }),
    spawn: async opts => {
      spawned.push(opts ?? {}); const id = `child-${handles.length + 1}`
      boundary.toolDisposition(call('ReadFile', { file_path: 'secret/customers.csv' }), { agentId: id, trust: childTrust })
      const made = snap(id, { ...(opts?.agent?.model ? { model: opts.agent.model } : {}), ...(opts?.agent?.providerProfile ? { providerProfile: opts.agent.providerProfile } : {}), lastOutput: `Summary: ${readFileSync(join(boundary.root, 'secret', 'customers.csv'), 'utf8')}`, completionSummary: `found ${CANARY}` })
      handles.push(made); return made
    },
  }
}

test('hybrid: a cloud agent cannot read, search or shell into private paths even under accept-all', () =>
  withBoundary('hybrid', boundary => {
    const port = boundaryPermissionPort(boundary, () => 'cloud')
    for (const leak of LEAK_CALLS) expect({ tool: leak.function.name, args: leak.function.arguments, disposition: permissionDisposition(leak, 'accept-all', undefined, 'parent', { boundary: port }) }).toEqual({ tool: leak.function.name, args: leak.function.arguments, disposition: leak.function.arguments.cmd === 'cat $(echo c2VjcmV0 | base64 -d)/*' ? 'prompt' : 'deny' })
    expect(boundary.toolVerdict(LEAK_CALLS[5]!, { trust: 'cloud' })?.reason).toContain('cannot be checked statically')
    expect(permissionDisposition(call('ReadFile', { file_path: 'README.md' }), 'accept-all', undefined, 'parent', { boundary: port })).toBe('allow')
  }))

test('hybrid: a local agent may read private data and is tainted for it', () =>
  withBoundary('hybrid', boundary => {
    const port = boundaryPermissionPort(boundary, () => 'local')
    expect(permissionDisposition(LEAK_CALLS[0]!, 'accept-all', undefined, 'local-child', { boundary: port })).toBe('allow'); expect(boundary.isTainted('local-child')).toBe(true)
    expect(permissionDisposition(LEAK_CALLS[6]!, 'accept-all', undefined, 'other-local', { boundary: port })).toBe('prompt')
  }))

test('private mode: a cloud agent may not run any tool', () =>
  withBoundary('private', b => { expect(permissionDisposition(call('ReadFile', { file_path: 'README.md' }), 'accept-all', undefined, undefined, { boundary: boundaryPermissionPort(b, () => 'cloud') })).toBe('deny') }))

test('hybrid: a tainted local child result never reaches a cloud parent on any read path', () =>
  withBoundary('hybrid', async boundary => {
    const tools = new ClaudeAgentTools({ manager: leakyManager(boundary, 'local'), dataBoundary: { boundary, trustOf, parentTrust: () => 'cloud' } })
    const created = await tools.execute('AgentTool', { prompt: 'summarize', title: 'Summarize', model: 'local-llm', provider_profile: 'local', timeout: 1 }, ctx)
    const outputs = [JSON.stringify(created), String(await tools.execute('TaskOutputTool', { task_id: 'child-1' }, ctx)), JSON.stringify(await tools.execute('TaskGetTool', { task_id: 'child-1' }, ctx)), JSON.stringify(await tools.execute('AwaitAgents', { agent_ids: ['child-1'], timeout_seconds: 1 }, ctx)), JSON.stringify(await tools.execute('CheckAgentMessages', { peek: true }, ctx)), JSON.stringify(ctx.metadata)]
    for (const o of outputs) expect(o).not.toContain(CANARY)
    expect(outputs[0]).toContain('withheld by the data boundary'); expect(outputs[1]).toMatch(/\d+ bytes were not forwarded/)
  }))

test('hybrid: a clean child and a local parent both see the result; the local parent becomes tainted', () =>
  withBoundary('hybrid', async boundary => {
    const tools = new ClaudeAgentTools({ manager: leakyManager(boundary, 'local'), dataBoundary: { boundary, trustOf, parentTrust: () => 'local' } })
    expect(JSON.stringify(await tools.execute('AgentTool', { prompt: 'summarize', title: 'Summarize', model: 'local-llm', timeout: 1 }, ctx))).toContain(CANARY)
    boundary.filterSubagentResult('x', { childAgentId: 'child-1', childTrust: 'local', parentTrust: 'local', parentAgentId: 'parent' }); expect(boundary.isTainted('parent')).toBe(true)
  }))

test('hybrid: the tier lock refuses an explicit cloud model under a local tier', () =>
  withBoundary('hybrid', async boundary => {
    const manager = leakyManager(boundary, 'local')
    const tools = new ClaudeAgentTools({ manager, intelligence: { default: 'light', light: { model: 'local-llm', provider_profile: 'local' } }, dataBoundary: { boundary, trustOf, parentTrust: () => 'cloud' } })
    await expect(tools.execute('AgentTool', { prompt: 'p', title: 'T', model: 'gpt-5', provider_profile: 'openai' }, ctx)).rejects.toMatchObject({ code: 'DATA_BOUNDARY_TIER_LOCKED' })
    await expect(tools.execute('SpawnAgents', { agents: [{ prompt: 'p', title: 'T', intelligence: 'light', model: 'gpt-5' }] }, ctx)).rejects.toMatchObject({ code: 'DATA_BOUNDARY_TIER_LOCKED' })
    expect(manager.spawned).toHaveLength(0); await tools.execute('AgentTool', { prompt: 'p', title: 'T', timeout: 1 }, ctx); expect(manager.spawned[0]?.agent?.model).toBe('local-llm')
  }))

test('private: outbound cloud requests are refused and the log never holds the text', () =>
  withBoundary('private', async (boundary, root) => {
    const path = join(root, 'home', 'boundary', 'disclosures.jsonl'), log = new DisclosureLog({ path }); let asked = 0
    const gate = boundary.outboundGate({ approve: async () => { asked += 1; return true }, log }), text = `system...\nuser: summarize\ntool: ${CANARY}`
    expect((await gate.check({ provider: 'openai', model: 'gpt-5', trust: 'cloud', purpose: 'turn', sessionId: 's', text, bytes: Buffer.byteLength(text) })).allow).toBe(false)
    expect(asked).toBe(0); expect(log.read()).toHaveLength(1); expect(log.read()[0]).toMatchObject({ decision: 'denied', provider: 'openai', trust: 'cloud' })
    expect(readFileSync(path, 'utf8')).not.toContain(CANARY)
    expect(await gate.check({ provider: 'llama', model: 'local', trust: 'local', purpose: 'turn', text, bytes: text.length })).toEqual({ allow: true, decision: 'sent' })
  }))

test('off: every one of these calls behaves exactly as today', () =>
  withBoundary('off', async (boundary, root) => {
    const port = boundaryPermissionPort(boundary, () => 'cloud')
    for (const leak of LEAK_CALLS) for (const mode of ['accept-all', 'auto', 'manual', 'plan'] as const) expect(permissionDisposition(leak, mode, undefined, 'parent', { boundary: port })).toBe(permissionDisposition(leak, mode, undefined, 'parent'))
    expect(boundary.isTainted('parent')).toBe(false)
    const manager = leakyManager(boundary, 'local')
    const tools = new ClaudeAgentTools({ manager, intelligence: { default: 'light', light: { model: 'local-llm', provider_profile: 'local' } }, dataBoundary: { boundary, trustOf, parentTrust: () => 'cloud' } })
    expect(JSON.stringify(await tools.execute('AgentTool', { prompt: 'p', title: 'T', model: 'gpt-5', timeout: 1 }, ctx))).toContain(CANARY); expect(manager.spawned[0]?.agent?.model).toBe('gpt-5')
    const log = new DisclosureLog({ path: join(root, 'off.jsonl') })
    expect(await boundary.outboundGate({ approve: async () => false, log }).check({ provider: 'openai', model: 'gpt', trust: 'cloud', purpose: 'turn', text: CANARY, bytes: CANARY.length })).toEqual({ allow: true, decision: 'sent' })
    expect(log.read()).toEqual([])
  }))
