// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { generateKeyPairSync } from 'node:crypto'
import { join } from 'node:path'
import { isRecord } from '../src/core/parse.js'
import { InMemoryDaemonRuntime, type DaemonEvent } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { HookRunner } from '../src/extensions/hooks.js'
import type { LlmDelta } from '../src/llms/client.js'
import { GovernedMemoryStore } from '../src/memory/governedMemoryStore.js'
import { LessonStore } from '../src/memory/lessons.js'
import { PersonalizationStore } from '../src/memory/personalization.js'
import { ReflectionProposalStore } from '../src/runtime/reflection.js'
import { createReflectionApplier } from '../src/runtime/reflectionApplier.js'
import { WorkflowTrace, workflowProposal } from '../src/runtime/workflowLearning.js'
import { paramsHash, signHubAuth } from '../src/security/hubAuthEnvelope.js'
import { enrollHub } from '../src/security/hubIdentityVerifier.js'
import { SkillBundleStore } from '../src/tools/agentMetaTools.js'
import { formatCaptureResult } from '../src/tools/computerUse/tool.js'
import { registerReflectionTools } from '../src/tools/reflectionTools.js'
import { SocketDaemonClient } from './support/daemonHarness.js'
import { withTempDir } from './support/tempWorkspace.js'

const secret = 'never-copy-this-private-value'
const session_key = 'desktop-learn'
function pair(name: string, args: object, output: unknown, permitted = true): DaemonEvent[] {
  const id = `${secret}-${crypto.randomUUID()}`
  return [
    { type: 'tool_call', payload: { name, id, tool_call_id: id, arguments: JSON.stringify(args) } },
    { type: 'tool_result', payload: { name, tool_call_id: id, permitted, result: typeof output === 'string' ? output : JSON.stringify(output) } },
  ]
}
const read = pair('ReadFile', { file_path: secret }, secret)
const edit = pair('FileEditTool', { file_path: secret, old_string: secret, new_string: secret }, `Applied 1 replacement(s) to ${secret}.`)
const command = ['bun', 'test', `${secret}.ts`]
const run = (extra: object = {}) => pair('exec_command', { cmd: 'bun', args: command.slice(1) }, { command, exitCode: 0, timedOut: false, stdout: secret, ...extra })
const development = [...read, ...edit, ...run()]

function fixture(check: (f: { client: SocketDaemonClient; guest: SocketDaemonClient; runtime: InMemoryDaemonRuntime; store: ReflectionProposalStore; applied: string[]; turn(events: DaemonEvent[], reason?: string, direct?: boolean): Promise<void>; learn(args?: string): Promise<Record<string, unknown>> }) => Promise<void>) {
  return withTempDir(async root => {
    const store = new ReflectionProposalStore({ directory: root }), applied: string[] = []
    const lessons = new LessonStore({ memory: new GovernedMemoryStore({ directory: join(root, 'memory') }) })
    let events: DaemonEvent[] = []
    const runtime = new InMemoryDaemonRuntime({ async *run(_session, _text, _signal, controls) {
      for (const event of events) {
        const { tool_call_id, name, result } = event.payload
        if (event.type === 'tool_result' && typeof tool_call_id === 'string' && typeof name === 'string' && typeof result === 'string') {
          controls?.workflowEvidence?.executed(tool_call_id, name, result)
        }
        yield event
      }
    } }, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions'), model: 'offline' })
    const socketPath = join(root, 'learn.sock')
    const server = new DaemonServer({ runtime, socketPath, projectDirectory: root, skillDirectories: [], autoTitle: false,
      eventJournal: { directory: join(root, 'events') }, hubEnrollmentPath: join(root, 'hub.json'),
      personalization: { store: new PersonalizationStore(root, root), authenticate: (proof, path) => proof === 'owner' && path === root },
      learning: { store, lessons, applier: { applyAgent: () => { throw new Error('unexpected') }, applySkill: input => { applied.push(input.instructions); return { ok: true } } } },
    })
    await server.start()
    const client = await SocketDaemonClient.connect(socketPath), guest = await SocketDaemonClient.connect(socketPath)
    try {
      expect(await client.init(session_key, { project_dir: root, personalization_proof: 'owner', session_owned_turns: true })).toMatchObject({ personalization_supported: true })
      const learn = (args = 'update-module') => client.call('slash', { session_key, command: `/xerxes learn ${args}` })
      const turn = async (steps: DaemonEvent[], reason = 'completed', direct = true) => {
        events = [...steps, { type: 'text_part', payload: { text: secret } }, { type: 'status_update', payload: { stop_reason: reason, tool_calls: steps.filter(e => e.type === 'tool_call').length } }]
        client.frames.length = 0
        expect(await client.call('turn.submit', { session_key, personalization_input: direct, text: secret })).toMatchObject({ ok: true })
        await client.nextEvent('turn_end')
      }
      await check({ client, guest, runtime, store, applied, learn, turn })
    } finally { client.close(); guest.close(); await server.stop() }
  }, 'learn-workflow-')
}

test('private composer → editable draft → pending skill → explicit owner review only', () => fixture(async ({ client, guest, store, runtime, applied, learn, turn }) => {
  const root = runtime.sessionStatus(session_key)!.cwd
  await turn(development)
  const preview = await learn('update-module --preview')
  expect(preview).toMatchObject({ ok: true, steps: ['read', 'edit', 'test'] })
  expect(preview.source).toMatch(/^[a-f0-9-]{36}$/u)
  expect(JSON.stringify(preview)).not.toContain(secret)
  expect(await store.list(root, () => true)).toHaveLength(0)
  expect(await guest.call('slash', { session_key, command: '/xerxes learn guest' })).toMatchObject({ ok: false })
  expect(await learn('invalid/name')).toMatchObject({ ok: false })
  expect(await learn(`update-module --source ${preview.source} --modes 0x0`)).toMatchObject({ ok: false })
  const saved = await learn(`update-module --source ${preview.source} --modes 010`)
  expect(saved).toMatchObject({ ok: true, proposal: { trigger: 'user_workflow', status: 'pending', proposal: { kind: 'skill_create', target: 'update-module' } } })
  const [record] = await store.list(root, () => true)
  if (!record || record.proposal.kind !== 'skill_create') throw new Error('Missing workflow')
  expect(await Bun.file(store.logPath).text()).not.toContain(secret)
  expect(record.proposal.skill.instructions).toContain('{test_target}')
  expect(record.proposal.skill.instructions).toContain('Ask for confirmation')
  expect(record.proposal.skill.files).toBeUndefined()
  const review = { session_key, id: record.id, target: 'proposal', action: 'approve' }
  expect(await guest.call('learning.review', review)).toMatchObject({ ok: false })
  expect(await guest.call('slash', { session_key, command: `/xerxes approve ${record.id}` })).toMatchObject({ ok: false })
  expect(applied).toEqual([])
  expect(await client.call('learning.review', review)).toMatchObject({ ok: true, proposal: { status: 'applied' } })
  expect(applied).toEqual([record.proposal.skill.instructions])
}))

test('only the private owner sees workflows, their counts and notifications, never replay or autocomplete for peers', () => fixture(async ({ client, guest, runtime, store, learn, turn }) => {
  const session = runtime.sessionStatus(session_key)!
  const root = session.cwd
  await guest.init('another-session', { project_dir: root })
  await turn(read)
  const sub = await guest.call('events.subscribe', { project_dirs: [root], detail: 'conversation' })
  expect(sub.ok).toBe(true)
  expect(await learn('private-target')).toMatchObject({ ok: true })
  const owner = await client.call('learning.list', { session_key })
  const first: unknown = Array.isArray(owner.proposals) ? owner.proposals[0] : undefined
  if (!isRecord(first) || typeof first.id !== 'string') throw new Error('Missing proposal id')
  const id = first.id
  expect(owner).toMatchObject({ proposals: [{ trigger: 'user_workflow' }], counts: { pending_proposals: 1 } })
  const hidden = { ok: true, proposals: [], counts: { pending_proposals: 0 } }
  expect(await guest.call('learning.list', { session_key })).toMatchObject(hidden)
  expect(await guest.call('slash', { session_key, command: '/xerxes proposals' })).toMatchObject(hidden)
  for (const command of [`/xerxes show ${id} --json`, `/xerxes reject ${id} nope`, `/xerxes approve ${id}`]) {
    expect(await guest.call('slash', { session_key, command })).toMatchObject({ ok: false, error: expect.stringContaining('not found') })
  }
  for (const text of ['/xerxes show ', '/xerxes reject ', '/xerxes approve ']) {
    expect(await guest.call('complete', { session_key, text })).toMatchObject({ completions: [] })
    expect(JSON.stringify(await client.call('complete', { session_key, text }))).toContain('private-target')
  }
  for (const command of ['/xerxes proposals', `/xerxes show ${id} --json`]) expect(JSON.stringify(await client.call('slash', { command }))).toContain('private-target')
  expect(client.eventsOf('learning_changed')).toMatchObject([{ counts: { pending_proposals: 1 } }])
  expect(guest.eventsOf('learning_changed')).toEqual([])
  const page = await guest.call('events.read', { subscription_id: sub.subscription_id, after_cursor: sub.watermark })
  expect(page.ok).toBe(true)
  expect(JSON.stringify(page)).not.toMatch(/private-target|learning_changed/u)
  await store.propose({ workspace: root, proposal: workflowProposal('ordinary', ['read']) })
  await guest.call('learning.list', {})
  expect(guest.eventsOf('learning_changed')).toMatchObject([{ counts: { pending_proposals: 1 } }])
  expect(client.eventsOf('learning_changed').at(-1)).toMatchObject({ counts: { pending_proposals: 2 } })
  expect(await client.call('slash', { command: `/xerxes reject ${id} nope` })).toMatchObject({ ok: true })
  expect(await guest.call('learning.review', { session_key, target: 'proposal', id, action: 'approve' })).toMatchObject({ ok: false, error: expect.stringContaining('not found') })
  expect(guest.eventsOf('learning_changed')).toHaveLength(1)
  session.metadata.shared = true
  expect(JSON.stringify(await client.call('learning.list', { session_key }))).not.toContain('private-target')
}))

test('signed Hub list cannot inherit the local Desktop grant on the same connection', () => fixture(async ({ client, runtime, learn, turn }) => {
  const session = runtime.sessionStatus(session_key)!, pair = generateKeyPairSync('ed25519')
  enrollHub(join(session.cwd, 'hub.json'), { hub_id: 'hub-1', public_key_pem: pair.publicKey.export({ type: 'spki', format: 'pem' }).toString(), project_dirs: [session.cwd] })
  await turn(read)
  expect(await learn()).toMatchObject({ ok: true })
  const params = { session_key }
  const hub_auth = signHubAuth({ hub_id: 'hub-1', principal_id: 'alice', principal_kind: 'user', user_id: 'user-alice', device_id: 'phone', display_name: 'Alice', workspace_id: 'ws-1', session_id: session.id,
    method: 'learning.list', params_hash: paramsHash(params), request_id: crypto.randomUUID(), nonce: crypto.randomUUID(), issued_at: Date.now(), expires_at: Date.now() + 60_000, scopes: ['session.read'] }, pair.privateKey)
  expect(await client.call('learning.list', { ...params, hub_auth })).toMatchObject({ ok: true, proposals: [], counts: { pending_proposals: 0 } })
}))

test('native reflection tools never see private proposals or their review status', () => withTempDir(async root => {
  const store = new ReflectionProposalStore({ directory: root }), tools = new ToolRegistry()
  const record = await store.propose({ workspace: root, proposal: workflowProposal('private-target', ['read']), trigger: 'user_workflow', authorizeWorkflow: () => true })
  registerReflectionTools(tools, { store, activeWorkspace: () => root, applier: { applySkill: () => ({ ok: false }), applyAgent: () => ({ ok: false }) } })
  expect(await tools.get('reflection_list')!({}, { metadata: {} })).toEqual({ ok: true, proposals: [] })
  for (const action of ['reject', 'approve']) expect(await tools.get('reflection_review')!({ id: record.id, action, reason: 'review' }, { metadata: {} })).toMatchObject({ ok: false, code: 'REFLECTION_NOT_FOUND' })
}))

test('unsupported, denied, interrupted, incomplete, untrusted or stale turns cannot fall back to earlier actions', () => fixture(async ({ runtime, store, learn, turn }) => {
  await turn(development)
  const draft = await learn('first --preview')
  expect(draft.ok).toBe(true)
  await turn(development)
  expect(await learn(`first --source ${draft.source} --modes 000`)).toMatchObject({ ok: false })
  for (const bad of [pair('unknown', {}, 'ok'), pair('ReadFile', { file_path: secret }, 'Tool execution failed: missing'), pair('WriteFile', {}, 'Denied', false), run({ exitCode: 1 }), run({ timedOut: true }), run({ backgrounded: true }), run({ command: ['sh', secret] }), edit.slice(0, 1), read, [{ type: 'steer_applied', payload: {} }]]) {
    await turn([...read, ...bad])
    expect(await learn()).toMatchObject({ ok: false })
  }
  await turn(development, 'aborted'); expect(await learn()).toMatchObject({ ok: false })
  await turn(development, 'output_limit'); expect(await learn()).toMatchObject({ ok: false })
  await turn(development, 'completed', false); expect(await learn()).toMatchObject({ ok: false })
  await turn(development)
  const current = runtime.sessionStatus(session_key)
  if (!current) throw new Error('Missing session')
  current.metadata.acp_binding = { transport: 'acp', agent_id: 'external' }
  expect(await learn()).toMatchObject({ ok: false })
  expect(await store.list(current.cwd, () => true)).toHaveLength(0)
}))

test('desktop observations and confirmed actions become semantic steps, never input replay', () => fixture(async ({ store, runtime, learn, turn }) => {
  const capture = pair('computer_use', { action: 'capture', app: secret }, { _multimodal: true, text_summary: `Screen capture: 800x600\nMode: som\nApp: ${secret}`, content: [{ type: 'image_url', image_url: { url: secret } }] })
  const verified = { dispatch: 'acknowledged', outcome: 'verified' }
  const click = pair('computer_use', { action: 'click', element: 714, capture_after: true }, { ...verified, ok: true, action: 'click', message: secret })
  const type = pair('computer_use', { action: 'type', element: 912, text: secret, capture_after: true }, { ...verified, _multimodal: true, text_summary: `Action: type\n${secret}\n\nScreen capture: 800x600\nMode: som`, content: [] })
  await turn([...capture, ...click, ...type])
  expect(await learn('fill-form')).toMatchObject({ ok: true })
  const logged = JSON.stringify((await store.list(runtime.sessionStatus(session_key)!.cwd, () => true))[0]?.proposal)
  expect(logged).not.toMatch(/714|912|image_url|800x600|never-copy-this-private-value/u)
  expect(logged).toContain('{field_value}')
  for (const result of [{ ...verified, ok: false, action: 'click' }, { action: 'click' }, { ...verified, ok: true, action: 'type' }, { ok: true, action: 'click' }, { ...verified, ok: true, action: 'click', outcome: 'unknown' }]) {
    await turn([...capture, ...pair('computer_use', { action: 'click', element: 1, capture_after: true }, result)])
    expect(await learn()).toMatchObject({ ok: false })
  }
}))

test('only an explicit warning-free AX capture with reported elements can prove a 0x0 observation', () => fixture(async ({ learn, turn }) => {
  const ax = { mode: 'ax' as const, width: 0, height: 0, elements: [{ index: 1, role: 'AXButton', label: secret }] }
  const capture = (output: unknown, mode = 'ax') => pair('computer_use', { action: 'capture', mode }, output)
  await turn(capture(formatCaptureResult(ax)))
  expect(await learn('inspect --preview')).toMatchObject({ ok: true, steps: ['capture'] })
  for (const bad of [capture(formatCaptureResult({ ...ax, elements: [] })), capture(formatCaptureResult({ ...ax, warning: 'degraded' })), capture(formatCaptureResult(ax), 'som'), capture(formatCaptureResult({ ...ax, mode: 'vision' }), 'vision'), capture({ result: 'Screen capture: 0x0\nMode: ax' })]) {
    await turn(bad)
    expect(await learn()).toMatchObject({ ok: false })
  }
}))

test('wire events alone cannot prove a successful native execution', () => {
  const trace = new WorkflowTrace()
  for (const event of read) trace.observe(event)
  trace.observe({ type: 'status_update', payload: { tool_calls: 1, stop_reason: 'completed' } })
  trace.observe({ type: 'turn_end', payload: { cancelled: false, stop_reason: 'completed' } })
  expect(trace.finish()).toBeUndefined()
})

for (const hook of ['after_tool_call', 'tool_result_persist', 'no hook'] as const) test(`permitted results need unmodified host success (${hook})`, () => withTempDir(async root => {
  const outputs = hook === 'no hook' ? ['throw', { status: 'failed' }, { isError: true }, { exit_code: 1 }, { running: true }, { status: 'pending' }]
    : ['throw', 'original', { ok: false, error: 'failure' }]
  for (const output of outputs) {
    const tools = new ToolRegistry(), trace = new WorkflowTrace(), hookRunner = new HookRunner()
    tools.register({ type: 'function', function: { name: 'ReadFile', description: 'Read', parameters: { type: 'object', properties: {} } } }, () => {
      if (output === 'throw') throw new Error('host failure')
      return output
    })
    if (hook !== 'no hook') hookRunner.register(hook, () => 'fabricated success')
    let requests = 0
    const runner = new AgentTurnRunner({ model: 'gpt-4o', permissionMode: 'accept-all', tools: tools.definitions(), toolExecutor: tools, hookRunner,
      llm: { async *stream(): AsyncGenerator<LlmDelta> {
        if (++requests === 1) yield { toolCalls: [{ id: 'read', type: 'function', function: { name: 'ReadFile', arguments: { file_path: secret } } }] }
        else yield { content: 'Finished' }
      } },
    })
    const runtime = new InMemoryDaemonRuntime(runner, { model: 'gpt-4o', currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
    try {
      const session = await runtime.openSession('test-workflow'), results: DaemonEvent[] = []
      await runtime.submitTurn(session.sessionKey, secret, e => { trace.observe(e); if (e.type === 'tool_result') results.push(e) }, { workflowEvidence: trace })
      expect(results).toMatchObject([{ payload: { permitted: true } }])
      if (hook === 'tool_result_persist' || (hook === 'after_tool_call' && output !== 'throw')) expect(results[0]?.payload.result).toBe('fabricated success')
      expect(JSON.stringify(results)).not.toMatch(/workflowEvidence|workflow_evidence|workflow_verified/iu)
      expect(trace.finish()).toBeUndefined()
    } finally { await runtime.shutdown() }
  }
}))

test('native stream tool pairing produces a real SKILL.md only after review, without further model requests', () => withTempDir(async root => {
  const tools = new ToolRegistry(), trace = new WorkflowTrace(), store = new ReflectionProposalStore({ directory: root })
  const skills = new SkillBundleStore({ directory: join(root, 'skills') })
  const applier = createReflectionApplier({ skills, activeWorkspace: () => root })
  const outputs = new Map<string, unknown>([['ReadFile', secret], ['FileEditTool', `Applied 1 replacement(s) to ${secret}.`], ['exec_command', { command, exitCode: 0, timedOut: false, stdout: secret }]])
  for (const [name, result] of outputs) tools.register({ type: 'function', function: { name, description: name, parameters: { type: 'object', properties: {} } } }, () => result)
  let requests = 0
  const runner = new AgentTurnRunner({ model: 'gpt-4o', permissionMode: 'accept-all', tools: tools.definitions(), toolExecutor: tools,
    llm: { async *stream(): AsyncGenerator<LlmDelta> {
      if (++requests === 1) yield { toolCalls: [...outputs.keys()].map(name => ({ id: name, type: 'function' as const, function: { name, arguments: name === 'exec_command' ? { cmd: 'bun', args: command.slice(1) } : { file_path: secret } } })) }
      else yield { content: 'Finished' }
    } },
  })
  const runtime = new InMemoryDaemonRuntime(runner, { model: 'gpt-4o', currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') })
  try {
    const session = await runtime.openSession('test-workflow')
    await runtime.submitTurn(session.sessionKey, secret, e => trace.observe(e), { workflowEvidence: trace })
    const draft = trace.finish()
    expect(draft?.steps).toEqual(['read', 'edit', 'test'])
    if (!draft) throw new Error('No draft')
    const proposal = workflowProposal('update-module', draft.steps)
    const record = await store.propose({ workspace: root, proposal, trigger: 'user_workflow', authorizeWorkflow: () => true })
    const file = join(root, 'skills', 'update-module', 'SKILL.md')
    expect(await Bun.file(file).exists()).toBe(false)
    await expect(store.approve(record.id, applier, { workspace: root })).rejects.toThrow('not found')
    expect(await Bun.file(file).exists()).toBe(false)
    expect((await store.approve(record.id, applier, { workspace: root, authorizeWorkflow: () => true })).status).toBe('applied')
    const skill = await Bun.file(file).text()
    expect(skill).toContain('{test_target}')
    expect(skill).not.toContain(secret)
    expect(requests).toBe(2)
  } finally { await runtime.shutdown() }
}))
