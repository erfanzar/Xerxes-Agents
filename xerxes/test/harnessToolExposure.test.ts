// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { deferredToolLoadingEnabled } from '../src/cli/daemon.js'
import { deferredSurfaceForAgent, goalDeadlineIso, sessionLoadedToolNames, verifyOnStopRequest } from '../src/daemon/turnRunner.js'
import { createGoal } from '../src/runtime/goalDomain.js'
import { ALWAYS_LOADED_TOOL_NAMES, ToolRegistry } from '../src/executors/toolRegistry.js'
import { registerInteractionModeTool } from '../src/runtime/interactionModeTool.js'
import { registerClaudeNotebookTools } from '../src/tools/claudeTools/notebook.js'
import { rankToolSearch, registerClaudeWorkflowTools } from '../src/tools/claudeTools/workflow.js'
import { registerCoreTools } from '../src/tools/index.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'

const def = (name: string, description = `${name} does one thing.`): ToolDefinition =>
  ({ type: 'function', function: { name, description, parameters: { type: 'object', properties: {} } } })
const names = (tools: readonly { readonly function: { readonly name: string } }[]) => tools.map(t => t.function.name)

function coreRegistry(deferred: boolean): ToolRegistry {
  const reg = new ToolRegistry({ deferredToolLoading: deferred, onDuplicateRegistration: () => undefined })
  const paths = registerCoreTools(reg, { workspaceRoot: process.cwd() })
  registerClaudeWorkflowTools(reg)
  registerClaudeNotebookTools(reg, paths)
  return reg
}

test('deferred tool loading is on by default, with config and env opt-outs', () => {
  expect(deferredToolLoadingEnabled({}, {})).toBe(true)
  for (const v of ['0', 'false', 'OFF', 'no']) expect(deferredToolLoadingEnabled({}, { XERXES_DEFERRED_TOOL_LOADING: v })).toBe(false)
  expect(deferredToolLoadingEnabled({}, { XERXES_DEFERRED_TOOL_LOADING: '1' })).toBe(true)
  expect(deferredToolLoadingEnabled({ deferred_tool_loading: false }, {})).toBe(false)
  expect(deferredToolLoadingEnabled({ deferredToolLoading: true }, { XERXES_DEFERRED_TOOL_LOADING: '0' })).toBe(true)
})

test('the always-loaded core is the ~10 editing/exec/search tools and shrinks the per-turn schema', () => {
  for (const n of ['ReadFile', 'FileEditTool', 'ApplyPatchTool', 'WriteFile', 'exec_command', 'GrepTool', 'GlobTool', 'ListDir', 'ToolSearchTool', 'TodoWriteTool']) {
    expect(ALWAYS_LOADED_TOOL_NAMES.has(n)).toBe(true)
  }
  expect(ALWAYS_LOADED_TOOL_NAMES.size).toBeLessThanOrEqual(12)
  const eager = coreRegistry(false).definitionsForTranscript([])
  const lazy = coreRegistry(true).definitionsForTranscript([])
  expect(names(lazy).sort()).toEqual(['ApplyPatchTool', 'FileEditTool', 'GlobTool', 'GrepTool', 'ListDir', 'ReadFile', 'TodoWriteTool', 'ToolSearchTool', 'WriteFile', 'check_command', 'exec_command'])
  // A tool's own `defer: false` no longer drags it into the core (AppendFile, FileOutlineTool, DataConverter...).
  expect(names(lazy)).not.toContain('AppendFile')
  expect(JSON.stringify(lazy).length).toBeLessThan(JSON.stringify(eager).length * 0.5)
})

test('host-declared mode tools stay loaded under deferred loading so plan exit never needs a search', () => {
  const reg = new ToolRegistry({ deferredToolLoading: true })
  registerInteractionModeTool(reg, { setMode: ({ mode }) => ({ mode, planMode: mode === 'plan' }) })
  registerClaudeWorkflowTools(reg)
  const loaded = names(reg.definitionsForTranscript([]))
  for (const n of ['EnterPlanModeTool', 'ExitPlanModeTool', 'SetInteractionModeTool']) expect(loaded).toContain(n)
  expect(reg.isDeferred('EnterWorktreeTool')).toBe(true)
})

test('ToolSearchTool ranks only hidden deferred tools: never itself, core or visible tools; exact names first', () => {
  const reg = new ToolRegistry({ deferredToolLoading: true })
  for (const n of ['ReadFile', 'ToolSearchTool', 'exec_command']) reg.register(def(n, `${n}: read search tools.`), () => 'ok')
  reg.register(def('Deploy', 'Ship the service.'), () => 'ok')
  reg.register(def('DeployStatus', 'Read deploy status for a tool.'), () => 'ok')
  reg.register(def('Reader', 'Read the tools catalog for a search.'), () => 'ok')
  reg.register(def('Visible', 'Read things.'), () => 'ok')

  const ranked = rankToolSearch(reg, 'read search tool', { visibleToolNames: ['Visible'] })
  expect(ranked.map(m => m.name)).not.toContain('ToolSearchTool')
  expect(ranked.map(m => m.name)).not.toContain('ReadFile')
  expect(ranked.map(m => m.name)).not.toContain('Visible')
  expect(ranked[0]?.name).toBe('Reader')

  // Exact name outranks a better token match; stopwords ("the", "a", "tool") contribute nothing.
  // DeployStatus matches both tokens ("status", "deploy") but Deploy is named exactly, so it ranks first.
  const exact = rankToolSearch(reg, 'the status deploy a tool', {})
  expect(exact.map(m => m.name).slice(0, 2)).toEqual(['Deploy', 'DeployStatus'])
  expect(rankToolSearch(reg, 'the a tool', {})).toEqual([])

  // A core or visible tool named exactly is reported unloadable, so the result can say it is already listed.
  const named = rankToolSearch(reg, 'exec_command Visible', { visibleToolNames: ['Visible'] })
  expect(named.map(m => [m.name, m.loadable])).toEqual([['exec_command', false], ['Visible', false]])
})

test('a loaded deferred tool carries its usage guidance in the search result, not in the cached prompt', async () => {
  const reg = new ToolRegistry({ deferredToolLoading: true })
  registerClaudeWorkflowTools(reg, { planGenerator: { generate: async () => [] } })
  const out = JSON.parse(await reg.execute({ id: 's', type: 'function', function: { name: 'ToolSearchTool', arguments: { query: 'PlanTool' } } }, { metadata: {} })) as Array<Record<string, unknown>>
  expect(out[0]).toMatchObject({ name: 'PlanTool', loaded: true, loaded_tool: 'PlanTool' })
  expect(String(out[0]?.usage_guidance)).toContain('Use ONLY when the user explicitly asks')
})

test('delegation tools and SkillTool stay loaded by default; other agent tools stay deferred', () => {
  const reg = new ToolRegistry({ deferredToolLoading: true })
  for (const n of ['ReadFile', 'ToolSearchTool', 'AgentTool', 'SpawnAgents', 'AwaitAgents', 'SkillTool', 'TaskListTool', 'PeekAgent']) reg.register(def(n), () => 'ok')
  const loaded = names(reg.definitionsForTranscript([]))
  for (const n of ['AgentTool', 'SpawnAgents', 'AwaitAgents', 'SkillTool']) expect(loaded).toContain(n)
  for (const n of ['TaskListTool', 'PeekAgent']) expect(loaded).not.toContain(n)
})

test('get_goal and update_goal are visible without a search only while the session has a goal', () => {
  const reg = new ToolRegistry({ deferredToolLoading: true })
  for (const n of ['ReadFile', 'ToolSearchTool', 'get_goal', 'create_goal', 'update_goal']) reg.register(def(n), () => 'ok')
  const metadata: Record<string, unknown> = {}
  const none = names(deferredSurfaceForAgent(reg, [], undefined, undefined, sessionLoadedToolNames(metadata, 's1')))
  for (const n of ['get_goal', 'create_goal', 'update_goal']) expect(none).not.toContain(n)
  createGoal(metadata, 's1', { objective: 'Ship it' }, Date.now())
  const active = names(deferredSurfaceForAgent(reg, [], undefined, undefined, sessionLoadedToolNames(metadata, 's1')))
  expect(active).toContain('get_goal')
  expect(active).toContain('update_goal')
  expect(active).not.toContain('create_goal')
})

test('verify-on-stop is requested for main-agent turns only', () => {
  expect(verifyOnStopRequest(false)).toEqual({ verifyOnStop: true })
  expect(verifyOnStopRequest(true)).toEqual({})
  expect('verifyOnStop' in verifyOnStopRequest(true)).toBe(false)
})

test('goal deadlines render as ISO-8601 UTC', () => {
  expect(goalDeadlineIso(Date.UTC(2026, 11, 17, 14, 30))).toBe('2026-12-17T14:30:00.000Z')
  expect(goalDeadlineIso(Number.NaN)).toBe('NaN (Unix ms)')
})
