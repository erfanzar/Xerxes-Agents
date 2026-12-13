// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, spyOn, test } from 'bun:test'

import { loadAgentDefinitions, parseAgentMarkdown, subagentCatalogForAgent } from '../src/agents/definitions.js'
import { DaemonSubagentEventBus } from '../src/daemon/subagentEvents.js'
import { createNativeSubagentHost } from '../src/daemon/subagentHost.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { SkillRegistry, parseSkillMarkdown } from '../src/extensions/skills.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import { registerClaudeAgentTools } from '../src/tools/claudeTools/agentOps.js'
import type { JsonObject } from '../src/types/toolCalls.js'
import { deferred, withTempDir } from './support/tempWorkspace.js'

const fixture = (body: string, run: (root: string, path: string) => Promise<void>) =>
  withTempDir(async root => { const dir = join(root, '.xerxes/agents/review'), path = join(dir, 'specialist.md'); await mkdir(dir, { recursive: true }); await writeFile(path, body); await run(root, path) }, 'xerxes-agent-parity-')
const stubTool = (reg: ToolRegistry, name: string, out = 'fixture') =>
  reg.register({ type: 'function', function: { name, description: name, parameters: { type: 'object', properties: {} } } }, () => out)
type HostOpts = Partial<Parameters<typeof createNativeSubagentHost>[0]>
const withHost = async (root: string, llm: LlmClient, fn: (h: ReturnType<typeof createNativeSubagentHost>) => Promise<void>, tools = new ToolRegistry(), extra: HostOpts = {}) => {
  const host = createNativeSubagentHost({ agentDefinitions: loadAgentDefinitions({ cwd: root, userDirectory: join(root, 'empty') }), cwd: root, eventBus: new DaemonSubagentEventBus(), llm, model: 'parent-model', permissionMode: 'accept-all', tools: tools.definitions(), toolExecutor: tools, ...extra })
  try { await fn(host) } finally { await host.manager.shutdown() }
}

test('Markdown discovery is recursive and nearest repository definitions win', () =>
  fixture('---\nname: specialist\ndescription: Outer specialist\n---\nOuter instructions.', async root => {
    await mkdir(join(root, '.git')); const nested = join(root, 'packages/app'), localAgents = join(nested, '.xerxes/agents'); await mkdir(localAgents, { recursive: true })
    expect(loadAgentDefinitions({ cwd: nested, userDirectory: join(root, 'empty') }).get('specialist')?.description).toBe('Outer specialist')
    await writeFile(join(localAgents, 'local.md'), '---\nname: specialist\ndescription: Nearest specialist\n---\nLocal instructions.')
    const defs = loadAgentDefinitions({ cwd: nested, userDirectory: join(root, 'empty') })
    expect(defs.get('specialist')?.systemPrompt).toBe('Local instructions.')
    expect(subagentCatalogForAgent(defs, 'default').specialist?.resolvedProfile).toBe('specialist')
    expect(subagentCatalogForAgent(defs, 'specialist').reviewer).toBeDefined()
  }))

test('Claude-style Markdown fields map to native settings and reject invalid values', () =>
  fixture('---\nname: specialist\ndescription: Review code\ntools: Read, Grep, Bash\ndisallowedTools: Bash\nmodel: inherit\nmaxTurns: 3\neffort: high\nbackground: true\npermissionMode: plan\nskills: [audit]\n---\nReview code.', async (_r, path) => {
    const bashTools = ['exec_command', 'write_stdin', 'list_terminal_sessions', 'close_terminal_session', 'check_command', 'list_commands', 'kill_command', 'pty_open', 'pty_write', 'pty_list', 'pty_close']
    expect(parseAgentMarkdown(path)).toMatchObject({ name: 'specialist', model: '', maxTurns: 3, effort: 'high', background: true, permissionMode: 'plan', skills: ['audit'], promptMode: 'replace', tools: ['ReadFile', 'GrepTool', ...bashTools], excludeTools: bashTools })
    for (const field of ['maxTurns: 0', 'effort: enormous', 'background: yes', 'permissionMode: unknown', 'tools: [42]']) {
      await writeFile(path, `---\nname: specialist\ndescription: Test\n${field}\n---\nTest.`); expect(() => parseAgentMarkdown(path)).toThrow()
    }
    await writeFile(path, '---\nname: specialist\ndescription: Test\ntools: []\n---\nTest.'); expect(parseAgentMarkdown(path).allowedTools).toEqual([])
  }))

test('native child uses its own persona, filtered tools, full preloaded skills and effective model/effort', () =>
  fixture('---\nname: specialist\ndescription: Review code\ntools: Read, Write, Skill\ndisallowedTools: Write\nmodel: file-model\neffort: high\nskills: [audit]\npermissionMode: plan\n---\nYou are the specialist persona.', async root => {
    const requests: CompletionRequest[] = [], tools = new ToolRegistry(), skillRegistry = new SkillRegistry()
    for (const n of ['ReadFile', 'WriteFile', 'SkillTool', 'exec_command']) stubTool(tools, n)
    skillRegistry.register(parseSkillMarkdown(`---\nname: audit\n---\n${'Audit detail. '.repeat(2_000)}END OF PRELOADED SKILL`, join(root, 'SKILL.md')))
    await withHost(root, { async *stream(r) { requests.push(r); yield { content: 'Reviewed.' } } }, async host => {
      const child = await host.managerPort.spawn({ creatorAgentId: 'default', promptProfile: 'specialist', message: 'Review this change', permissionMode: 'accept-all', agent: { id: 'specialist', name: 'specialist', model: 'explicit-model' } })
      expect((await host.managerPort.wait([child.id], 2_000)).completed[0]?.status).toBe('completed')
      expect([requests[0]?.model, requests[0]?.thinking?.effort, requests[0]?.tools?.map(t => t.function.name)]).toEqual(['explicit-model', 'high', ['ReadFile', 'SkillTool']])
      const prompt = JSON.stringify(requests[0]?.messages)
      expect(prompt).toContain('You are the specialist persona.'); expect(prompt).toContain('END OF PRELOADED SKILL'); expect(prompt).not.toContain('You are Xerxes, an AI coding assistant.')
      expect(host.managerPort.listHandles()[0]?.rules).toContain('permission:plan')
    }, tools, { reasoningEffort: 'low', skillRegistry })
  }))

test('agent tool exposes types, accepts description and resumes the same native child conversation', () =>
  fixture('---\nname: specialist\ndescription: Audit code\n---\nAudit carefully.', async root => {
    const requests: CompletionRequest[] = [], tools = new ToolRegistry()
    await withHost(root, { async *stream(r) { requests.push(r); yield { content: 'Reviewed.' } } }, async host => {
      registerClaudeAgentTools(tools, { manager: host.managerPort, availableAgents: [{ name: 'specialist', description: 'Audit code' }] })
      const call = (args: JsonObject, sessionId = 'owner') => tools.execute({ id: 'agent', type: 'function', function: { name: 'AgentTool', arguments: args } }, { agentId: 'default', sessionId, metadata: {} })
      expect(tools.definitions().find(t => t.function.name === 'AgentTool')?.function.description).toContain('specialist: Audit code')
      const first = JSON.parse(await call({ subagent_type: 'specialist', prompt: 'First audit', description: 'Audit code' }))
      expect(first.status).toBe('completed')
      expect(JSON.parse(await call({ resume: first.id, prompt: 'Continue the audit' })).id).toBe(first.id)
      expect(host.managerPort.listHandles()).toHaveLength(1)
      for (const s of ['First audit', 'Continue the audit']) expect(JSON.stringify(requests.at(-1)?.messages)).toContain(s)
      await expect(call({ resume: first.id, prompt: 'Foreign audit' }, 'other-owner')).rejects.toThrow()
    }, tools, { tools: [] })
  }))

test('frontmatter background returns before a child completes and inherits tools when omitted', () =>
  fixture('---\nname: specialist\ndescription: Audit code\nbackground: true\n---\nAudit carefully.', async root => {
    const gate = deferred<void>(), requests: CompletionRequest[] = [], tools = new ToolRegistry(); stubTool(tools, 'ReadFile', 'read')
    await withHost(root, { async *stream(r): AsyncGenerator<LlmDelta> { requests.push(r); await gate.promise; yield { content: 'Done.' } } }, async host => {
      registerClaudeAgentTools(tools, { manager: host.managerPort })
      const wait = spyOn(host.managerPort, 'wait'), ctx = { agentId: 'default', sessionId: 'owner', metadata: {} }
      try {
        const res = JSON.parse(await tools.execute({ id: 'agent', type: 'function', function: { name: 'AgentTool', arguments: { subagent_type: 'specialist', prompt: 'Audit this', description: 'Audit', run_in_background: false, timeout: 0.01 } } }, ctx))
        expect(res.status).not.toBe('completed'); expect(res.rules).toContain('background')
        const batch = JSON.parse(await tools.execute({ id: 'batch', type: 'function', function: { name: 'SpawnAgents', arguments: { agents: [{ subagent_type: 'specialist', prompt: 'Second audit', title: 'Second audit' }], wait: true, timeout: 0.01 } } }, ctx))
        expect(batch[0].rules).toContain('background'); expect(wait).not.toHaveBeenCalled(); gate.resolve()
        expect((await host.managerPort.wait([res.id], 2_000)).completed[0]?.status).toBe('completed')
        expect(requests[0]?.tools?.map(t => t.function.name)).toContain('ReadFile')
      } finally { gate.resolve(); wait.mockRestore() }
    }, tools)
  }))

test('maxTurns bounds output-length continuations and retains a resumable partial result', () =>
  fixture('---\nname: specialist\ndescription: Audit code\nmaxTurns: 1\ntools: []\n---\nAudit carefully.', async root => {
    const requests: CompletionRequest[] = [], tools = new ToolRegistry(); stubTool(tools, 'ReadFile', 'read')
    await withHost(root, { async *stream(r) { requests.push(r); yield { content: requests.length === 1 ? 'First audit completed.' : 'Partial audit findings.', finishReason: requests.length === 1 ? 'stop' : 'length' } } }, async host => {
      const child = await host.managerPort.spawn({ creatorAgentId: 'default', promptProfile: 'specialist', message: 'Audit this' })
      expect((await host.managerPort.wait([child.id], 2_000)).completed[0]!.status).toBe('completed')
      await host.retry(child.id, { message: 'Extend the audit' })
      const res = (await host.managerPort.wait([child.id], 2_000)).completed[0]!
      expect(requests).toHaveLength(2); expect(requests[0]?.tools ?? []).toEqual([])
      expect(res.status).toBe('error'); expect(res.error).toContain('maxTurns=1'); expect(res.lastOutput).toContain('Partial audit findings.')
      expect((await host.retry(child.id, { message: 'Continue' })).id).toBe(child.id)
      await host.managerPort.wait([child.id], 2_000); expect(requests).toHaveLength(3); expect(JSON.stringify(requests[2]?.messages)).toContain('Partial audit findings.')
    }, tools)
  }))

test('missing preloaded skills fail visibly before contacting the provider', () =>
  fixture('---\nname: specialist\ndescription: Audit code\nskills: [missing]\n---\nAudit carefully.', async root => {
    let calls = 0
    await withHost(root, { async *stream() { calls++; yield { content: 'Must not run' } } }, async host => {
      const child = await host.managerPort.spawn({ creatorAgentId: 'default', promptProfile: 'specialist', message: 'Audit this' })
      const res = (await host.managerPort.wait([child.id], 2_000)).completed[0]!
      expect(res.status).toBe('error'); expect(res.error).toContain("preloaded skill 'missing' is unavailable"); expect(calls).toBe(0)
    })
  }))

test('inherited child uses its parent provider rather than the active host provider', () =>
  fixture('---\nname: specialist\ndescription: Review code\nmodel: inherit\n---\nReview carefully.', async root => {
    const calls: string[] = []
    await withHost(root, { async *stream() { throw new Error('Wrong inherited Kimi transport'); yield { content: '' } } }, async host => {
      const child = await host.managerPort.spawn({ creatorAgentId: 'default', promptProfile: 'specialist', message: 'Review this', sourceAgentId: 'codex-parent', parentModel: 'gpt-6-astra' })
      expect((await host.managerPort.wait([child.id], 2000)).completed[0]?.status).toBe('completed'); expect(calls).toEqual(['codex/gpt-6-astra'])
    }, new ToolRegistry(), {
      model: 'kimi-for-coding', resolveSourceProvider: s => { expect(s).toBe('codex-parent'); return 'codex' }, resolveProviderRoute: () => 'a'.repeat(64),
      resolveProviderProfile: p => ({ llm: { async *stream(r) { calls.push(`${p}/${r.model}`); yield { content: 'reviewed' } } } }),
    })
  }))
