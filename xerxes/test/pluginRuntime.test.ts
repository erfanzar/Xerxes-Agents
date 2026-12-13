// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFile, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import type { AgentDefinition } from '../src/agents/definitions.js'
import { SUBAGENT_BLOCKED_TOOLS } from '../src/agents/subagentManager.js'
import { addPluginToolsToBuiltinAgents, toolListAdmits, withPluginTools } from '../src/agents/toolPatterns.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { ManagedPlugins } from '../src/extensions/managedPlugins.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import { createAgentState } from '../src/streaming/events.js'
import { runTurn } from '../src/streaming/loop.js'
import { permissionDisposition } from '../src/streaming/permissions.js'
import { registerPluginManageTool } from '../src/tools/pluginManage.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'
import { withTempDir } from './support/tempWorkspace.js'

const plugin = (name: string, word = name) =>
  `export function register(r){r.registerTool('${name}',{description:'Say ${word}',parameters:{type:'object',properties:{}},execute:()=>'${word}'},{name:'${name}'})}`
const tool = (name: string): ToolDefinition => ({ type: 'function', function: { name, description: name, parameters: { type: 'object' } } })
const builtIn = (name: string, tools: string[], allowedTools: string[] | null = null): AgentDefinition =>
  ({ name, description: name, systemPrompt: '', model: '', tools, allowedTools, excludeTools: [], source: 'built-in', maxDepth: 5, isolation: '' })

test('tool lists admit plugin tools through a trailing-star pattern, and only those', () => {
  expect(toolListAdmits(['ReadFile', 'plugin_*'], 'plugin_forecast')).toBe(true)
  expect(toolListAdmits(['ReadFile', 'plugin_*'], 'plugins_other')).toBe(false)
  expect(toolListAdmits(['ReadFile'], 'plugin_forecast')).toBe(false)
  expect(toolListAdmits(['*'], 'anything')).toBe(false)
})

test('refreshing plugin tools keeps the same array when nothing changed, so the request stays cache-stable', () => {
  const current = [tool('ReadFile'), tool('plugin_a')]
  expect(withPluginTools(current, [tool('plugin_a'), tool('ReadFile')])).toBe(current)
  expect(withPluginTools(current, [tool('plugin_a'), tool('plugin_b')])?.map(e => e.function.name)).toEqual(['ReadFile', 'plugin_a', 'plugin_b'])
  expect(withPluginTools(current, [])?.map(e => e.function.name)).toEqual(['ReadFile'])
})

test('shipped full-access agents see plugin tools; only main-session profiles may manage them; read-only agents see neither', () => {
  const defs = new Map<string, AgentDefinition>([
    ['default', builtIn('default', ['ReadFile'])], ['coder', builtIn('coder', [], ['ReadFile'])],
    ['researcher', builtIn('researcher', ['ReadFile'], ['ReadFile'])],
    ['mine', { ...builtIn('mine', ['ReadFile']), source: 'user' } as AgentDefinition],
  ])
  addPluginToolsToBuiltinAgents(defs, { manage: true })
  expect(defs.get('default')?.tools).toEqual(['ReadFile', 'plugin_*', 'PluginManageTool'])
  expect(defs.get('coder')?.tools).toEqual([])
  expect(defs.get('coder')?.allowedTools).toEqual(['ReadFile', 'plugin_*'])
  expect(defs.get('researcher')?.tools).toEqual(['ReadFile'])
  expect(defs.get('mine')?.tools).toEqual(['ReadFile'])
  expect(SUBAGENT_BLOCKED_TOOLS.has('PluginManageTool')).toBe(true)
})

test('plugin changes always ask for approval, even in accept-all; list and inspect do not', () => {
  const call = (action: string) => ({ function: { name: 'PluginManageTool', arguments: { action } } })
  for (const a of ['install', 'reload', 'enable', 'disable', 'uninstall']) expect(permissionDisposition(call(a), 'accept-all')).toBe('prompt')
  expect(permissionDisposition(call('list'), 'accept-all')).toBe('allow')
  expect(permissionDisposition(call('inspect'), 'accept-all')).toBe('allow')
})

test('temporary installs are never saved, reach registries filled earlier, and can be kept permanently', () => withTempDir(async root => {
  const manifest = join(root, 'plugins.json')
  await writeFile(join(root, 'hello.ts'), plugin('hello'))
  const mgr = new ManagedPlugins(manifest), tools = new ToolRegistry()
  await mgr.load()
  mgr.registerTools(tools)
  let changes = 0
  mgr.onChange(() => { changes += 1 })
  await expect(mgr.change('install', join(root, 'hello.ts'), { temporary: true })).resolves.toContain('this run of Xerxes only')
  expect(changes).toBe(1)
  expect(tools.definitions().map(e => e.function.name)).toContain('plugin_hello')
  expect(await tools.execute({ id: '1', type: 'function', function: { name: 'plugin_hello', arguments: {} } }, { metadata: {} })).toBe('hello')
  expect(mgr.inventory()[0]).toMatchObject({ name: 'hello', temporary: true })
  expect(JSON.parse(await readFile(manifest, 'utf8'))).toEqual([])

  await writeFile(join(root, 'other.ts'), plugin('other'))
  await mgr.change('install', join(root, 'other.ts'))
  expect(mgr.inventory().map(e => e.name).sort()).toEqual(['hello', 'other'])
  const restarted = new ManagedPlugins(manifest)
  await restarted.load()
  expect(restarted.inventory().map(e => e.name)).toEqual(['other'])
  await expect(mgr.change('install', join(root, 'hello.ts'))).resolves.toContain('permanently')
  expect(JSON.parse(await readFile(manifest, 'utf8')).map((e: { names: string[] }) => e.names[0]).sort()).toEqual(['hello', 'other'])
  await mgr.change('uninstall', 'hello')
  expect(tools.definitions().map(e => e.function.name)).not.toContain('plugin_hello')
}, 'plugin-temporary-'))

test('within one turn the model installs a plugin with approval and calls its tool at the next step', () => withTempDir(async root => {
  await writeFile(join(root, 'greet.ts'), plugin('greet', 'hi from the new plugin'))
  await writeFile(join(root, 'greet.test.ts'), `import { expect, test } from 'bun:test'\ntest('greets', () => expect(1).toBe(1))`)
  const mgr = new ManagedPlugins(join(root, 'plugins.json')), tools = new ToolRegistry()
  await mgr.load()
  mgr.registerTools(tools)
  registerPluginManageTool(tools, mgr, () => root)
  const offered: string[][] = [], approvals: string[] = []
  let round = 0
  const llm: LlmClient = {
    async *stream(req: CompletionRequest): AsyncGenerator<LlmDelta> {
      offered.push((req.tools ?? []).map(e => e.function.name))
      round += 1
      if (round === 1) yield { toolCalls: [{ id: 'install', type: 'function', function: { name: 'PluginManageTool', arguments: { action: 'install', path: 'greet.ts' } } }], finishReason: 'tool_calls' }
      else if (round === 2) yield { toolCalls: [{ id: 'use', type: 'function', function: { name: 'plugin_greet', arguments: {} } }], finishReason: 'tool_calls' }
      else yield { content: 'done', finishReason: 'stop' }
    },
  }
  const state = createAgentState()
  for await (const _e of runTurn({ model: 'm', state, userMessage: 'greet someone', tools: tools.definitions(), permissionMode: 'accept-all' }, {
    llm, toolExecutor: tools,
    permissionBroker: { request: async req => { approvals.push(req.toolCall.function.name); return 'approve' } },
    refreshTools: cur => withPluginTools(cur, tools.definitions()),
  })) { /* drain */ }
  expect(approvals).toEqual(['PluginManageTool'])
  expect(offered[0]).not.toContain('plugin_greet')
  expect(offered[1]).toContain('plugin_greet')
  expect(state.messages.filter(m => m.role === 'tool').some(m => String(m.content).includes('hi from the new plugin'))).toBe(true)
  expect(mgr.inventory()[0]).toMatchObject({ name: 'greet', temporary: true })
}, 'plugin-same-turn-'))
