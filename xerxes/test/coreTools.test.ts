// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { symlink } from 'node:fs/promises'
import { join } from 'node:path'

import { ConfigurationError, FunctionExecutionError } from '../src/core/errors.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { SkillRegistry } from '../src/extensions/skills.js'
import { AgentMemory } from '../src/memory/agentMemory.js'
import { ContextualMemory } from '../src/memory/contextualMemory.js'
import { LongTermMemory } from '../src/memory/longTermMemory.js'
import { SimpleStorage } from '../src/memory/storage.js'
import { UserPromptManager } from '../src/operators/userPrompt.js'
import {
  BrowserSession, ComputerUseSession, HomeAssistantClient, OutboundMessageRegistry, SearchHistoryTool,
  StaticAsker, WorkspacePathError, WorkspacePathResolver, extraToolOptions, parseExtraTools, registerCoreTools,
} from '../src/tools/index.js'
import type { JsonObject, ToolCall } from '../src/types/toolCalls.js'
import { withTempDir } from './support/tempWorkspace.js'

const call = (name: string, args: JsonObject): ToolCall => ({ id: crypto.randomUUID(), type: 'function', function: { name, arguments: args } })
const toolNames = (reg: ToolRegistry) => new Set(reg.definitions().map(d => d.function.name))

test('workspace resolver rejects lexical and symlink escapes', () => withTempDir(workspace => withTempDir(async outside => {
  await Bun.write(join(outside, 'secret.txt'), 'outside')
  await symlink(outside, join(workspace, 'escape'))
  const paths = new WorkspacePathResolver(workspace)
  await expect(paths.resolve('../outside.txt')).rejects.toBeInstanceOf(WorkspacePathError)
  await expect(paths.resolve('escape/secret.txt')).rejects.toBeInstanceOf(WorkspacePathError)
  await expect(paths.resolve(join(outside, 'secret.txt'))).rejects.toBeInstanceOf(WorkspacePathError)
}, 'xerxes-bun-outside-'), 'xerxes-bun-tools-'))

test('registered file tools read, write, edit, list, glob, and grep only within their workspace', () => withTempDir(async workspace => {
  const registry = new ToolRegistry(), context = { metadata: {} }
  registerCoreTools(registry, { includeProcessTools: false, workspaceRoot: workspace })
  expect(await registry.execute(call('WriteFile', { file_path: 'notes/todo.txt', content: 'alpha\nbeta\n' }), context)).toContain('created')
  expect(await registry.execute(call('ReadFile', { file_path: 'notes/todo.txt', limit: 1 }), context))
    .toBe('alpha\n\n\n[ReadFile] Showing lines 1-1 of 2. Continue with offset=1, limit=1. Use limit=-1 only when the whole file is intentionally required.')
  expect(await registry.execute(call('AppendFile', { file_path: 'notes/todo.txt', lines: 'tail' }), context)).toContain('Appended 4 characters')
  expect(await registry.execute(call('FileEditTool', { file_path: 'notes/todo.txt', old_string: 'beta', new_string: 'gamma' }), context)).toContain('Applied 1 replacement')
  expect(await registry.execute(call('ReadFile', { file_path: 'notes/todo.txt', limit: -1 }), context)).toBe('alpha\ngamma\ntail\n')
  const listing = JSON.parse(await registry.execute(call('ListDir', { directory_path: '.', recursive: true }), context)) as string[]
  expect(listing).toContain('notes/'); expect(listing).toContain('notes/todo.txt')
  expect(JSON.parse(await registry.execute(call('GlobTool', { pattern: '**/*.txt' }), context))).toEqual(['notes/todo.txt'])
  expect(await registry.execute(call('GrepTool', { pattern: 'gamma', glob: '**/*.txt', output_mode: 'content' }), context)).toBe('notes/todo.txt:2:gamma')
  await expect(registry.execute(call('WriteFile', { file_path: 'notes/todo.txt', content: 'replacement' }), context)).rejects.toBeInstanceOf(FunctionExecutionError)
  await expect(registry.execute(call('ReadFile', { file_path: '../outside.txt' }), context)).rejects.toBeInstanceOf(FunctionExecutionError)
}, 'xerxes-bun-tools-'))

test.skipIf(process.platform === 'win32')('exec_command uses direct argv and returns bounded structured output', () => withTempDir(async workspace => {
  const registry = new ToolRegistry(), context = { metadata: {}, sessionId: 'test-session' }, executable = Bun.which('printf') ?? 'printf'
  registerCoreTools(registry, { workspaceRoot: workspace })
  const result = JSON.parse(await registry.execute(call('exec_command', { cmd: executable, args: ['hello'], workdir: '.' }), context)) as { command: string[]; cwd: string; exitCode: number; stdout: string; timedOut: boolean }
  expect(result.command).toEqual([executable, 'hello']); expect(result.cwd).toBe('.'); expect(result.exitCode).toBe(0)
  expect(result.stdout).toBe('hello'); expect(result.timedOut).toBeFalse()
  await expect(registry.execute(call('exec_command', { cmd: 'printf hello' }), context)).rejects.toBeInstanceOf(FunctionExecutionError)
}, 'xerxes-bun-tools-'))

test('core registration leaves the extra math, text and system tools off unless asked for', () => {
  const plain = new ToolRegistry(); registerCoreTools(plain, { includeProcessTools: false })
  const defaults = toolNames(plain)
  for (const name of ['CSVProcessor', 'XlsxReader', 'DuckDuckGoSearch']) expect(defaults).toContain(name)
  for (const name of ['Calculator', 'StatisticalAnalyzer', 'TextEmbedder', 'TextSummarizer', 'SystemInfo', 'EnvironmentManager']) expect(defaults).not.toContain(name)
  const offline = new ToolRegistry(); registerCoreTools(offline, { includeProcessTools: false, includeWebTools: false })
  const offlineNames = toolNames(offline)
  expect(offlineNames).not.toContain('DuckDuckGoSearch'); expect(offlineNames).not.toContain('WebScraper')
  for (const name of ['WebScraper', 'RSSReader', 'URLAnalyzer', 'DuckDuckGoSearch']) {
    expect(plain.capabilities(name)).toMatchObject({ concurrencySafe: true, destructive: false, readOnly: true, openWorld: true })
  }
  expect(plain.capabilities('APIClient')).toMatchObject({ concurrencySafe: false, readOnly: false })
  const registry = new ToolRegistry()
  registerCoreTools(registry, { includeProcessTools: false, ...extraToolOptions(parseExtraTools({ extra_tools: ['math', 'text', 'system'] }, {})) })
  const names = toolNames(registry)
  for (const name of ['JSONProcessor', 'CSVProcessor', 'TextProcessor', 'TextEmbedder', 'TextSimilarity', 'Calculator', 'StatisticalAnalyzer', 'SystemInfo', 'EnvironmentManager']) expect(names).toContain(name)
  expect(names).not.toContain('exec_command')
})

test('core registration accepts explicitly host-bound Claude-compatible adapters', () => {
  const registry = new ToolRegistry()
  registerCoreTools(registry, { includeProcessTools: false, claudeCompatibilityTools: { workflow: { workspaceRoot: process.cwd() } } })
  const names = toolNames(registry)
  expect(names).toContain('TodoWriteTool'); expect(names).toContain('EnterWorktreeTool')
  for (const name of ['PlanTool', 'AskUserQuestionTool', 'SkillTool']) expect(names).not.toContain(name)
})

test('workflow tools appear once their host ports are attached', () => {
  const registry = new ToolRegistry()
  registerCoreTools(registry, {
    includeProcessTools: false,
    claudeCompatibilityTools: { workflow: { planGenerator: { generate: async () => [] }, skillRegistry: new SkillRegistry(), userPromptManager: new UserPromptManager(), workspaceRoot: process.cwd() } },
  })
  const names = toolNames(registry)
  expect(names).toContain('PlanTool'); expect(names).toContain('SkillTool'); expect(names).toContain('AskUserQuestionTool')
})

test('core registration exposes every supplied host-bound port without enabling it by accident', () => withTempDir(async workspace => {
  const registry = new ToolRegistry(), outbound = new OutboundMessageRegistry()
  outbound.register('test', () => ({ ok: true }))
  const memory = new AgentMemory({ globalDirectory: join(workspace, 'global-memory'), projectDirectory: join(workspace, 'project-memory') })
  registerCoreTools(registry, {
    workspaceRoot: workspace, agentMemoryTools: { memory }, agentMetaTools: {}, includeCodingTools: true,
    browserTools: { session: new BrowserSession() }, clarifyTool: { asker: new StaticAsker({ answer: 'yes' }) },
    computerUseTool: { session: new ComputerUseSession() }, historyTool: new SearchHistoryTool({ index: { search: () => [] } }),
    homeAssistantTools: { client: new HomeAssistantClient({ baseUrl: 'http://localhost:8123/', token: 'test-token' }) },
    memoryTools: { context: { memory: new ContextualMemory({ longTerm: new LongTermMemory({ storage: new SimpleStorage() }) }) } },
    sendMessageTool: { registry: outbound }, workspaceMemoryTools: { workspaceRoot: workspace },
  })
  const names = toolNames(registry)
  for (const name of ['agent_memory_status', 'mixture_of_agents', 'session_search', 'skills_list', 'skill_view', 'browser_navigate', 'clarify', 'computer_use', 'search_history', 'ha_get_state', 'save_memory', 'send_message', 'skill_manage', 'memory_add', 'read_file']) {
    expect(names).toContain(name)
  }
}, 'xerxes-bun-tools-'))

test('core registration rejects ambiguous skill_manage registrations', () => {
  expect(() => registerCoreTools(new ToolRegistry(), { agentMetaTools: {}, skillManageTools: { authoredDirectory: '/tmp/xerxes-skills' } })).toThrow(ConfigurationError)
})

test('extra tool groups come from runtime.extra_tools or XERXES_EXTRA_TOOLS, and an unknown group is refused', () => {
  expect([...parseExtraTools({}, {})]).toEqual([])
  expect([...parseExtraTools({ extra_tools: ['Math', 'memory'] }, {})]).toEqual(['math', 'memory'])
  expect([...parseExtraTools({ extra_tools: ['math'] }, { XERXES_EXTRA_TOOLS: 'text, system' })]).toEqual(['text', 'system'])
  expect(() => parseExtraTools({ extra_tools: ['maths'] }, {})).toThrow('must be a list of: math, text, system, memory')
  expect(() => parseExtraTools({ extra_tools: 'math' }, {})).not.toThrow()
  expect(() => parseExtraTools({ extra_tools: 3 }, {})).toThrow('extra_tools')
})
