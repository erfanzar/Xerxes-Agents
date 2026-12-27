// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { BUILTIN_AGENTS } from '../src/agents/definitions.js'
import { toolListAdmits } from '../src/agents/toolPatterns.js'
import { DaemonSubagentEventBus } from '../src/daemon/subagentEvents.js'
import { createNativeSubagentHost } from '../src/daemon/subagentHost.js'
import type { DaemonSession } from '../src/daemon/runtime.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import {
  LEAN_CORE_TOOL_NAMES, buildLeanSystemPrompt, leanPromptSize, leanToolSurface, renderLeanToolCatalog,
} from '../src/runtime/leanPrompt.js'
import { registerClaudeWorkflowTools } from '../src/tools/claudeTools/workflow.js'
import { registerCoreTools } from '../src/tools/index.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'
import { Xerxes } from '../src/xerxes.js'

const LEAN_MARKER = 'You are Xerxes, an assistant for code and data work'
const CATALOG_MARKER = 'you can load, by area:'
const names = (tools: readonly { function: { name: string } }[] | undefined) => (tools ?? []).map(t => t.function.name)
const systemText = (request: CompletionRequest): string =>
  request.messages.filter(m => m.role === 'system').map(m => String(m.content)).join('\n')

/** A registry the way the daemon builds it: core tools, desktop control, and the workflow tools including ToolSearchTool. */
function fullRegistry(deferred = true): ToolRegistry {
  const reg = new ToolRegistry({ deferredToolLoading: deferred })
  registerCoreTools(reg, { workspaceRoot: '/workspace', computerUseTool: {} } as never)
  registerClaudeWorkflowTools(reg, { userPromptManager: { request: async () => ({ answer: 'yes' }) } } as never)
  return reg
}

function sessionFor(cwd: string, id: string): DaemonSession {
  return {
    activeTurnId: '', agentId: 'default', cancelRequested: false, cwd, extra: {}, id, interactionMode: 'code', sessionKey: id, lastActive: 0, messages: [],
    metadata: {}, model: 'bonsai-9b', planMode: false, status: 'working', thinkingContent: [], toolExecutions: [], totalInputTokens: 0, totalOutputTokens: 0,
    turnCount: 0, workspace: cwd,
  }
}

/** Round 1 loads a deferred tool through search, round 2 calls it, round 3 answers. */
const DATE_CALL = { name: 'DateTimeProcessor', arguments: { operation: 'now', timezone: 'UTC' } }
// The built-in agents admit list_commands but not DateTimeProcessor, so agent-filtered paths load this one.
const LIST_CALL = { name: 'list_commands', arguments: {} }
function searchThenCallLlm(target: { name: string; arguments: Record<string, unknown> } = DATE_CALL): { llm: LlmClient; requests: CompletionRequest[] } {
  const requests: CompletionRequest[] = []
  const llm: LlmClient = {
    async *stream(request): AsyncGenerator<LlmDelta> {
      requests.push(request)
      const tools = request.messages.filter(m => m.role === 'tool').length
      const call = tools === 0 ? { name: 'ToolSearchTool', arguments: { query: target.name } } : tools === 1 ? target : undefined
      if (call) { yield { toolCalls: [{ id: `call-${requests.length}`, type: 'function', function: call as never }] }; return }
      yield { content: 'done' }
    },
  }
  return { llm, requests }
}

const toolMessages = (request: CompletionRequest) => request.messages.filter(m => m.role === 'tool').map(m => ({ name: (m as { name?: string }).name, content: String(m.content), error: (m as { is_error?: boolean }).is_error === true }))

test('the lean core holds ToolSearchTool and stays within 13 tools; Xlsx reader/convert load on demand', () => {
  expect(LEAN_CORE_TOOL_NAMES).toContain('ToolSearchTool')
  expect(LEAN_CORE_TOOL_NAMES).toContain('AskUserQuestionTool')
  expect(LEAN_CORE_TOOL_NAMES.length).toBeLessThanOrEqual(13)
  const surface = leanToolSurface(fullRegistry().definitions())
  expect(surface.tools.length).toBeLessThanOrEqual(13)
  expect(names(surface.tools)).toEqual(expect.arrayContaining(['ToolSearchTool', 'AskUserQuestionTool']))
  expect(surface.loadableNames).toEqual(expect.arrayContaining(['XlsxReader', 'XlsxConvert', 'computer_use', 'DateTimeProcessor', 'WebScraper']))
  const prompt = buildLeanSystemPrompt({ cwd: '/w', model: 'm', date: 'd', toolNames: surface.coreNames, loadableToolNames: surface.loadableNames })
  expect(prompt).toContain('XlsxConvert (load it)')
  expect(prompt).toContain('load XlsxReader')
})

test('the catalog names every loadable tool in a group, desktop control included, and states the search rule', () => {
  const surface = leanToolSurface(fullRegistry().definitions())
  const prompt = buildLeanSystemPrompt({ cwd: '/w', model: 'm', date: 'd', toolNames: surface.coreNames, loadableToolNames: surface.loadableNames })
  expect(prompt).toContain('- desktop control (see the screen, click, type, use apps): computer_use')
  expect(prompt).toContain('AskUserQuestionTool')
  for (const name of surface.loadableNames) expect(prompt).toContain(name)
  expect(prompt).toContain('call ToolSearchTool with its exact name')
  expect(prompt).toContain('Never tell the user something cannot be done without searching first.')
  // An unknown tool still appears, under "other".
  expect(renderLeanToolCatalog(['zz_custom_tool'])).toContain('- other: zz_custom_tool')
  // Without ToolSearchTool there is no way to load, so no catalog.
  expect(buildLeanSystemPrompt({ cwd: '/w', model: 'm', date: 'd', toolNames: ['ReadFile'], loadableToolNames: ['computer_use'] })).not.toContain(CATALOG_MARKER)
})

test('the catalog advertises only usable tools: agent filters and protected runs drop what cannot be called', () => {
  const all = fullRegistry().definitions()
  const noDesktop = leanToolSurface(all.filter(t => t.function.name !== 'computer_use' && t.function.name !== 'AskUserQuestionTool'))
  expect(noDesktop.loadableNames).not.toContain('computer_use')
  expect(names(noDesktop.tools)).not.toContain('AskUserQuestionTool')
  const prompt = buildLeanSystemPrompt({ cwd: '/w', model: 'm', date: 'd', toolNames: noDesktop.coreNames, loadableToolNames: noDesktop.loadableNames })
  expect(prompt).not.toContain('computer_use'); expect(prompt).not.toContain('AskUserQuestionTool')
  const guarded = leanToolSurface(all, ['computer_use', 'list_commands'], { protected: true })
  expect(guarded.loadableNames).not.toContain('computer_use'); expect(guarded.loadableNames).not.toContain('list_commands')
  expect(names(guarded.tools)).not.toContain('computer_use'); expect(names(guarded.tools)).not.toContain('exec_command')
  // Loaded names outside the permitted set are never added.
  expect(names(leanToolSurface(noDesktop.tools, ['computer_use']).tools)).not.toContain('computer_use')
})

test('the catalog is byte-stable: same tool set, same bytes, whatever the order or what is loaded', () => {
  const defs = fullRegistry().definitions()
  const a = leanToolSurface(defs), b = leanToolSurface([...defs].reverse()), c = leanToolSurface(defs, ['DateTimeProcessor', 'computer_use'])
  expect(b.loadableNames).toEqual(a.loadableNames); expect(c.loadableNames).toEqual(a.loadableNames)
  expect(renderLeanToolCatalog(b.loadableNames)).toBe(renderLeanToolCatalog(a.loadableNames))
  const build = (s: typeof a) => buildLeanSystemPrompt({ cwd: '/w', model: 'm', date: 'd', toolNames: s.coreNames, loadableToolNames: s.loadableNames })
  expect(build(c)).toBe(build(a))
  // Loaded tools ride with their full registered schema, and the shrunk core keeps object identity across rebuilds.
  const loaded = c.tools.find(t => t.function.name === 'DateTimeProcessor')
  expect(loaded).toBe(defs.find(t => t.function.name === 'DateTimeProcessor'))
  expect(c.tools.slice(0, a.tools.length).every((t, i) => t === a.tools[i])).toBe(true)
})

test('lean prompt plus tools, with catalog and a full instruction block, stays within the 3,100-token budget', () => {
  const surface = leanToolSurface(fullRegistry().definitions())
  const prompt = buildLeanSystemPrompt({
    cwd: '/workspace/dev/Documents/Projects/a-fairly-long-project-name', model: 'bonsai-8b-q4', date: '2026-11-02',
    toolNames: surface.coreNames, loadableToolNames: surface.loadableNames, projectInstructions: 'y'.repeat(1500),
  })
  expect(prompt).toContain(CATALOG_MARKER)
  expect(leanPromptSize(prompt, surface.tools).estimatedTokens).toBeLessThanOrEqual(3100)
  // The small model sees a plain workbook; the full model keeps charts, totals and widths.
  const sheet = JSON.stringify(surface.tools.find(t => t.function.name === 'XlsxWriter'))
  for (const key of ['rows', 'formats']) expect(sheet).toContain(`"${key}"`)
  for (const key of ['charts', 'widths', 'totals']) expect(sheet).not.toContain(`"${key}"`)
})

for (const deferred of [true, false]) {
  test(`daemon lean turn (deferred loading ${deferred ? 'on' : 'off'}): search loads DateTimeProcessor, the next request carries its full schema, the call runs, and it stays loaded`, async () => {
    const root = await mkdtemp(join(tmpdir(), 'xerxes-lean-cap-'))
    try {
      const registry = fullRegistry(deferred)
      const { llm, requests } = searchThenCallLlm()
      const runner = new AgentTurnRunner({
        llm, model: 'bonsai-9b', toolRegistry: registry, tools: registry.definitions(), toolExecutor: registry, permissionMode: 'accept-all',
        bootstrapSystemPrompt: () => 'FULL', promptProfileForSession: () => 'lean',
      })
      const session = sessionFor(root, `lean-cap-${deferred}`)
      for await (const event of runner.run(session, 'What time is it in UTC?', new AbortController().signal)) void event
      expect(requests.length).toBe(3)
      expect(names(requests[0]!.tools)).toContain('ToolSearchTool')
      expect(names(requests[0]!.tools)).not.toContain('DateTimeProcessor')
      expect(systemText(requests[0]!)).toContain(LEAN_MARKER)
      expect(systemText(requests[0]!)).toContain('DateTimeProcessor')
      const full = registry.definitions().find(t => t.function.name === 'DateTimeProcessor')!
      expect(requests[1]!.tools?.find(t => t.function.name === 'DateTimeProcessor')).toEqual(full)
      const results = toolMessages(requests[2]!)
      expect(results.map(r => r.name)).toEqual(['ToolSearchTool', 'DateTimeProcessor'])
      expect(results[1]!.error).toBe(false)
      expect(results[1]!.content).toContain('iso')
      // The cached system prompt never changes when a tool loads.
      expect(systemText(requests[1]!)).toBe(systemText(requests[0]!))
      expect(systemText(requests[2]!)).toBe(systemText(requests[0]!))
      // The next turn in the same session still has it, without another search.
      session.messages = [...session.messages]
      const before = requests.length
      for await (const event of runner.run(session, 'And again?', new AbortController().signal)) void event
      expect(names(requests[before]!.tools)).toContain('DateTimeProcessor')
    } finally { await rm(root, { recursive: true, force: true }) }
  }, 20_000)
}

test('the non-lean daemon turn is unchanged: no lean prompt, no lean catalog, the full deferred surface', async () => {
  const root = await mkdtemp(join(tmpdir(), 'xerxes-full-cap-'))
  try {
    const registry = fullRegistry(true)
    const requests: CompletionRequest[] = []
    const llm: LlmClient = { async *stream(request) { requests.push(request); yield { content: 'done' } } }
    const runner = new AgentTurnRunner({ llm, model: 'gpt-5.5', toolRegistry: registry, tools: registry.definitions(), bootstrapSystemPrompt: () => 'FULL BOOTSTRAP', promptProfileForSession: () => 'full' })
    for await (const event of runner.run(sessionFor(root, 'full-cap'), 'hi', new AbortController().signal)) void event
    const system = systemText(requests[0]!)
    expect(system).toContain('FULL BOOTSTRAP'); expect(system).not.toContain(LEAN_MARKER); expect(system).not.toContain(CATALOG_MARKER)
    expect(system).toContain('[Additional tools]')
    expect(names(requests[0]!.tools)).toEqual(names(registry.definitionsForTranscript([])))
    // Full-length descriptions: nothing was shrunk.
    for (const t of requests[0]!.tools ?? []) expect(t).toEqual(registry.definitions().find(d => d.function.name === t.function.name)!)
  } finally { await rm(root, { recursive: true, force: true }) }
})

test('a lean subagent gets ToolSearchTool and a catalog without the tools children cannot call', async () => {
  const registry = fullRegistry(true)
  const requests: CompletionRequest[] = []
  const llm: LlmClient = { async *stream(request) { requests.push(request); yield { content: 'ready' } } }
  const host = createNativeSubagentHost({
    agentDefinitions: BUILTIN_AGENTS, cwd: process.cwd(), eventBus: new DaemonSubagentEventBus(), llm, model: 'ternary-bonsai-2-27b',
    permissionMode: 'accept-all', toolExecutor: registry, tools: registry.definitions(), promptProfileFor: () => 'lean',
  })
  try {
    const task = await host.managerPort.spawn({ message: 'Summarize the repo', promptProfile: 'creator', title: 'Lean child' })
    await host.managerPort.wait([task.id], 2_000)
    const request = requests[0]!, system = systemText(request)
    expect(names(request.tools)).toContain('ToolSearchTool')
    expect(system).toContain(CATALOG_MARKER)
    for (const blocked of ['AskUserQuestionTool', 'EnterPlanModeTool', 'SetInteractionModeTool', 'PlanTool']) {
      expect(names(request.tools)).not.toContain(blocked)
      expect(system).not.toContain(blocked)
    }
  } finally { await host.manager.shutdown() }
}, 20_000)

test('a lean subagent loads a searched tool with its full schema and runs it', async () => {
  const registry = fullRegistry(true)
  const { llm, requests } = searchThenCallLlm(LIST_CALL)
  const host = createNativeSubagentHost({
    agentDefinitions: BUILTIN_AGENTS, cwd: process.cwd(), eventBus: new DaemonSubagentEventBus(), llm, model: 'ternary-bonsai-2-27b',
    permissionMode: 'accept-all', toolExecutor: registry, tools: registry.definitions(), promptProfileFor: () => 'lean',
  })
  try {
    const task = await host.managerPort.spawn({ message: 'Explore the tools for managing commands.', promptProfile: 'creator', title: 'Lean child' })
    await host.managerPort.wait([task.id], 5_000)
    expect(requests.length).toBe(3)
    expect(names(requests[0]!.tools)).not.toContain('list_commands')
    expect(requests[1]!.tools?.find(t => t.function.name === 'list_commands')).toEqual(registry.definitions().find(t => t.function.name === 'list_commands'))
    expect(toolMessages(requests[2]!).map(r => [r.name, r.error])).toEqual([['ToolSearchTool', false], ['list_commands', false]])
  } finally { await host.manager.shutdown() }
}, 20_000)

test('a lean SDK engine registers ToolSearchTool, advertises the catalog, and loads a searched tool', async () => {
  const root = await mkdtemp(join(tmpdir(), 'xerxes-lean-sdk-'))
  try {
    const { llm, requests } = searchThenCallLlm()
    await new Xerxes({ llm, model: 'ternary-bonsai-2-27b', workspaceRoot: root, permissionMode: 'accept-all', cascade: false }).run('What time is it in UTC?')
    expect(names(requests[0]!.tools)).toContain('ToolSearchTool')
    expect(requests[0]!.tools?.length).toBeLessThanOrEqual(13)
    expect(systemText(requests[0]!)).toContain(CATALOG_MARKER)
    expect(names(requests[1]!.tools)).toContain('DateTimeProcessor')
    expect(toolMessages(requests[2]!).map(r => [r.name, r.error])).toEqual([['ToolSearchTool', false], ['DateTimeProcessor', false]])
  } finally { await rm(root, { recursive: true, force: true }) }
}, 20_000)

for (const deferred of ['1', '0']) {
  test(`one-shot lean run (deferred loading ${deferred}): ToolSearchTool is sent, and a searched tool is loaded and runs`, async () => {
    const root = await mkdtemp(join(tmpdir(), 'xerxes-lean-cli-')), home = join(root, 'home')
    const seen: Array<{ system: string; tools: Array<{ function: { name: string; description: string } }>; toolMsgs: Array<{ name?: string; content?: unknown }> }> = []
    const provider = Bun.serve({ hostname: '127.0.0.1', port: 0, async fetch(request) {
      const body = await request.json() as { tools?: Array<{ function: { name: string; description: string } }>; messages?: Array<{ role?: string; content?: unknown; name?: string }> }
      const msgs = body.messages ?? []
      const toolMsgs = msgs.filter(m => m.role === 'tool')
      seen.push({ system: String(msgs.find(m => m.role === 'system')?.content ?? ''), tools: body.tools ?? [], toolMsgs })
      const call = toolMsgs.length === 0 ? { name: 'ToolSearchTool', arguments: { query: LIST_CALL.name } } : toolMsgs.length === 1 ? LIST_CALL : undefined
      const chunk = call
        ? { choices: [{ delta: { tool_calls: [{ index: 0, id: `call-${seen.length}`, type: 'function', function: { name: call.name, arguments: JSON.stringify(call.arguments) } }] }, finish_reason: 'tool_calls' }] }
        : { choices: [{ delta: { content: 'It is now.' }, finish_reason: 'stop' }] }
      return new Response(`data: ${JSON.stringify(chunk)}\n\ndata: [DONE]\n\n`, { headers: { 'content-type': 'text/event-stream' } })
    } })
    try {
      await mkdir(join(home, 'daemon'), { recursive: true })
      await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({ project_directory: root, runtime: {
        model: 'ternary-bonsai-2-27b', provider: 'openai', base_url: `${provider.url}v1`, api_key: 'fixture-key', permission_mode: 'accept-all',
        // Pin the catalog across platforms; the fixture only searches for and runs list_commands.
        computer_use_enabled: true,
      } }))
      const child = Bun.spawn([process.execPath, join(import.meta.dir, '../src/cli.ts'), '--output-format', 'json', '--no-save', 'What time is it in UTC?'], {
        cwd: root, env: { ...process.env, XERXES_HOME: home, XERXES_COMPUTER_USE: '1', XERXES_DEFERRED_TOOL_LOADING: deferred, XERXES_EDIT_DIAGNOSTICS: '0', XERXES_PROMPT_PROFILE: 'lean' }, stdout: 'pipe', stderr: 'pipe',
      })
      const [, stderr, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
      expect({ code, stderr: code === 0 ? '' : stderr }).toEqual({ code: 0, stderr: '' })
      expect(seen.length).toBe(3)
      expect(seen[0]!.system).toContain(LEAN_MARKER)
      expect(seen[0]!.system).toContain(CATALOG_MARKER)
      expect(seen[0]!.tools.map(t => t.function.name)).toContain('ToolSearchTool')
      expect(seen[0]!.system).toContain('computer_use')
      expect(seen[0]!.tools.map(t => t.function.name)).not.toContain('list_commands')
      // Full registered description, not the lean first sentence.
      const loaded = seen[1]!.tools.find(t => t.function.name === 'list_commands')
      expect(loaded?.function.description).toContain('List background commands this session started')
      expect(loaded!.function.description).toContain('check_command')
      expect(seen[2]!.toolMsgs.map(m => m.name)).toEqual(['ToolSearchTool', 'list_commands'])
      expect(String(seen[2]!.toolMsgs[1]?.content ?? '')).not.toContain('Tool execution failed')
      expect(seen[1]!.system).toBe(seen[0]!.system)
    } finally { provider.stop(true); await rm(root, { recursive: true, force: true }) }
  }, 30_000)
}

test('every lean path sends ToolSearchTool (helper contract)', () => {
  // turnRunner, headless, subagentHost and xerxes.ts all build lean tools through leanToolSurface; this pins its contract.
  const defs: ToolDefinition[] = fullRegistry().definitions()
  expect(names(leanToolSurface(defs).tools)).toContain('ToolSearchTool')
  expect(names(leanToolSurface(defs, ['WebScraper']).tools)).toEqual([...names(leanToolSurface(defs).tools), 'WebScraper'])
})

/** The agent filter every host applies (declared tools, allowedTools, excludeTools). */
const admittedBy = (agentName: string, defs: readonly ToolDefinition[]): ToolDefinition[] => {
  const a = BUILTIN_AGENTS.get(agentName)!
  const declared = new Set(a.tools), allowed = a.allowedTools === null ? undefined : new Set(a.allowedTools), excluded = new Set(a.excludeTools)
  return defs.filter(d => !excluded.has(d.function.name) && (!allowed || toolListAdmits(allowed, d.function.name)) && (!declared.size || toolListAdmits(declared, d.function.name)))
}

test('a lean agent that may not search hides nothing: coder keeps every permitted tool, Excel included, and gets no catalog', () => {
  const coder = admittedBy('coder', fullRegistry().definitions())
  expect(names(coder)).not.toContain('ToolSearchTool')
  const surface = leanToolSurface(coder)
  expect(names(surface.tools).sort()).toEqual(names(coder).sort())
  expect(names(surface.tools)).toEqual(expect.arrayContaining(['XlsxReader', 'XlsxConvert', 'XlsxWriter', 'computer_use', 'WebScraper', 'list_commands']))
  expect(surface.loadableNames).toEqual([])
  for (const t of surface.tools) expect(t.function.description.length).toBeLessThanOrEqual(200)
  const prompt = buildLeanSystemPrompt({ cwd: '/w', model: 'm', date: 'd', toolNames: surface.coreNames, loadableToolNames: surface.loadableNames })
  expect(prompt).not.toContain(CATALOG_MARKER)
  expect(prompt).toContain('convert .xlsx to CSV and back with XlsxConvert.')
  // No registered ToolSearchTool at all (ACP's eager registry): same rule, nothing hidden.
  const acpLike = fullRegistry(false).definitions().filter(d => d.function.name !== 'ToolSearchTool')
  expect(names(leanToolSurface(acpLike).tools)).toEqual(expect.arrayContaining(['XlsxReader', 'XlsxConvert']))
})

test('a lean coder child can reach and call a permitted tool outside the old lean core', async () => {
  const registry = fullRegistry(true)
  const requests: CompletionRequest[] = []
  const llm: LlmClient = {
    async *stream(request): AsyncGenerator<LlmDelta> {
      requests.push(request)
      if (!request.messages.some(m => m.role === 'tool')) { yield { toolCalls: [{ id: 'c1', type: 'function', function: { name: 'list_commands', arguments: {} } }] }; return }
      yield { content: 'done' }
    },
  }
  const host = createNativeSubagentHost({
    agentDefinitions: BUILTIN_AGENTS, cwd: process.cwd(), eventBus: new DaemonSubagentEventBus(), llm, model: 'ternary-bonsai-2-27b',
    permissionMode: 'accept-all', toolExecutor: registry, tools: registry.definitions(), promptProfileFor: () => 'lean',
  })
  try {
    const task = await host.managerPort.spawn({ message: 'List background commands.', promptProfile: 'coder', title: 'Lean coder' })
    await host.managerPort.wait([task.id], 5_000)
    expect(names(requests[0]!.tools)).not.toContain('ToolSearchTool')
    expect(names(requests[0]!.tools)).toEqual(expect.arrayContaining(['list_commands', 'XlsxReader', 'XlsxConvert']))
    expect(systemText(requests[0]!)).not.toContain(CATALOG_MARKER)
    expect(toolMessages(requests[1]!).map(r => [r.name, r.error])).toEqual([['list_commands', false]])
  } finally { await host.manager.shutdown() }
}, 20_000)

test('agents that may search keep the 12-tool core plus catalog (default, creator)', () => {
  const all = fullRegistry().definitions()
  for (const agent of ['default', 'creator']) {
    const surface = leanToolSurface(admittedBy(agent, all))
    expect(names(surface.tools)).toContain('ToolSearchTool')
    expect(surface.tools.length).toBeLessThanOrEqual(13)
    expect(surface.loadableNames.length).toBeGreaterThan(0)
    expect(buildLeanSystemPrompt({ cwd: '/w', model: 'm', date: 'd', toolNames: surface.coreNames, loadableToolNames: surface.loadableNames })).toContain(CATALOG_MARKER)
  }
  expect(leanToolSurface(admittedBy('default', all)).tools).toHaveLength(12)
})
