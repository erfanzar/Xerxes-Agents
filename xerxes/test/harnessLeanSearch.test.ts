// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdtemp, rm } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import type { DaemonSession } from '../src/daemon/runtime.js'
import { AgentTurnRunner } from '../src/daemon/turnRunner.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import { buildLeanSystemPrompt, leanToolSurface, renderLeanToolCatalog } from '../src/runtime/leanPrompt.js'
import { leanNothingMatchedNote } from '../src/runtime/leanToolGroups.js'
import { noProgressNudge } from '../src/streaming/noProgress.js'
import { settleToolSearch } from '../src/streaming/toolSearchResult.js'
import { rankToolSearch, registerClaudeWorkflowTools } from '../src/tools/claudeTools/workflow.js'
import { registerCoreTools } from '../src/tools/index.js'

const names = (tools: readonly { function: { name: string } }[] | undefined) => (tools ?? []).map(t => t.function.name)

function fullRegistry(): ToolRegistry {
  const reg = new ToolRegistry({ deferredToolLoading: true })
  registerCoreTools(reg, { workspaceRoot: '/workspace', computerUseTool: {}, agentMemoryTools: { memory: {}, resolveSelfMemory: () => ({}) } } as never)
  registerClaudeWorkflowTools(reg, { userPromptManager: { request: async () => ({ answer: 'yes' }) } } as never)
  return reg
}

const leanSearch = (reg: ToolRegistry, query: string) => {
  const surface = leanToolSurface(reg.definitions())
  return rankToolSearch(reg, query, { visibleToolNames: names(surface.tools), loadHidden: true })
}

test('lean capability words find the right tools: background commands, web search, remember this', () => {
  const reg = fullRegistry()
  expect(leanSearch(reg, 'background commands')[0]?.name).toBe('list_commands')
  const web = leanSearch(reg, 'web search').slice(0, 2).map(m => m.name)
  expect(web).toEqual(expect.arrayContaining(['DuckDuckGoSearch', 'WebScraper']))
  expect(leanSearch(reg, 'remember this').map(m => m.name).some(n => n.startsWith('agent_memory_'))).toBe(true)
  expect(leanSearch(reg, 'list_commands')[0]?.name).toBe('list_commands')
})

test('non-lean ranking is unchanged: scores equal the original name/description formula', () => {
  const reg = fullRegistry()
  const stop = new Set(['a', 'an', 'and', 'any', 'are', 'as', 'at', 'be', 'by', 'can', 'do', 'for', 'from', 'i', 'in', 'into', 'is', 'it', 'me',
    'my', 'need', 'of', 'on', 'or', 'some', 'that', 'the', 'this', 'to', 'tool', 'tools', 'use', 'want', 'with', 'you'])
  for (const query of ['background commands', 'web search', 'remember this', 'desktop control', 'tools by area', 'list_commands', 'files']) {
    const raw = query.trim().split(/[\s,]+/).filter(Boolean), exact = new Set(raw.map(t => t.toLowerCase()))
    const terms = [...exact].filter(t => !stop.has(t))
    const expected = reg.definitions().filter(d => d.function.name !== 'ToolSearchTool' && reg.isDeferred(d.function.name)).map(d => {
      const lower = d.function.name.toLowerCase(), hay = `${lower} ${d.function.description}`.toLowerCase()
      const score = (exact.has(lower) ? 1_000 : 0) + terms.reduce((t, term) => t + (lower.includes(term) ? 3 : hay.includes(term) ? 1 : 0), 0)
      return { name: d.function.name, score }
    }).filter(m => m.score > 0).sort((a, b) => b.score - a.score || a.name.localeCompare(b.name))
    expect(rankToolSearch(reg, query, { visibleToolNames: [] }).filter(m => m.loadable).map(m => ({ name: m.name, score: m.score }))).toEqual(expected)
  }
  // Lean adds the area words: "screen" is only in the desktop-control area label.
  expect(rankToolSearch(reg, 'see the screen', { visibleToolNames: [], loadHidden: true }).map(m => m.name)).toContain('computer_use')
})

test('a vague lean search ("tools by area") lists the loadable tools by area with exact names, deterministically', async () => {
  const reg = fullRegistry()
  const surface = leanToolSurface(reg.definitions())
  const visible = names(surface.tools)
  const run = async () => {
    const raw = await reg.execute({ id: 'x', type: 'function', function: { name: 'ToolSearchTool', arguments: { query: 'tools by area' } } }, { metadata: {}, visibleToolNames: visible, loadHidden: true })
    return settleToolSearch(raw, { visible, loadedEarlier: new Set(), scope: { callable: new Set(names(reg.definitions())), mode: 'code', loadable: surface.loadableNames } })
  }
  const a = await run(), b = await run()
  expect(a.content).toBe(b.content)
  expect(a.loadedNew).toBe(false)
  expect(a.content).not.toContain('Nothing else matches')
  expect(a.content).toContain('Your tool list is not everything you can use')
  expect(a.content).toContain('- desktop control (see the screen, click, type, use apps): computer_use')
  expect(a.content).toContain('list_commands')
  expect(a.content).toContain('ToolSearchTool {\\"query\\":\\"list_commands\\"} loads list_commands')
  // The same names in any order give the same note.
  expect(leanNothingMatchedNote([...surface.loadableNames].reverse(), visible)).toBe(leanNothingMatchedNote(surface.loadableNames, visible))
})

test('without a lean scope the empty-result note is the original text', () => {
  const out = settleToolSearch('[]', { visible: ['ReadFile', 'ToolSearchTool'], loadedEarlier: new Set(), scope: { callable: new Set(['ReadFile']), mode: 'code' } })
  expect(JSON.parse(out.content)[0].note).toBe('No new tools were loaded. Nothing else matches. Your tools are: ReadFile, ToolSearchTool.')
})

test('the catalog rule carries one concrete, accurate search example', () => {
  const surface = leanToolSurface(fullRegistry().definitions())
  const catalog = renderLeanToolCatalog(surface.loadableNames)
  expect(catalog).toContain('Example: ToolSearchTool {"query":"list_commands"}. It stays')
  expect(surface.loadableNames).toContain('list_commands')
  // Without list_commands the example names a tool that is actually loadable.
  expect(renderLeanToolCatalog(['WebScraper', 'computer_use'])).toContain('Example: ToolSearchTool {"query":"WebScraper"}.')
})

test('the lean search nudge never claims every tool is already listed; the non-lean nudge is unchanged', () => {
  const signal = { action: 'nudge' as const, kind: 'search' as const, rounds: 2 }
  const lean = noProgressNudge(signal, ['ReadFile', 'ToolSearchTool'], ['list_commands', 'WebScraper'])
  expect(lean).not.toContain('Every tool you can use is already in your tool list')
  expect(lean).toContain('ToolSearchTool {"query":"list_commands"} loads list_commands')
  expect(noProgressNudge(signal, ['ReadFile', 'ToolSearchTool'])).toContain('Every tool you can use is already in your tool list: ReadFile.')
})

function sessionFor(cwd: string, id: string): DaemonSession {
  return {
    activeTurnId: '', agentId: 'default', cancelRequested: false, cwd, extra: {}, id, interactionMode: 'code', sessionKey: id, lastActive: 0, messages: [],
    metadata: {}, model: 'bonsai-9b', planMode: false, status: 'working', thinkingContent: [], toolExecutions: [], totalInputTokens: 0, totalOutputTokens: 0,
    turnCount: 0, workspace: cwd,
  }
}

test('daemon lean turn: a vague search gets the area list, then an exact-name search loads and runs list_commands', async () => {
  const root = await mkdtemp(join(tmpdir(), 'xerxes-lean-search-'))
  try {
    const registry = fullRegistry()
    const requests: CompletionRequest[] = []
    const llm: LlmClient = {
      async *stream(request): AsyncGenerator<LlmDelta> {
        requests.push(request)
        const n = request.messages.filter(m => m.role === 'tool').length
        const call = n === 0 ? { name: 'ToolSearchTool', arguments: { query: 'tools by area' } }
          : n === 1 ? { name: 'ToolSearchTool', arguments: { query: 'list_commands' } }
            : n === 2 ? { name: 'list_commands', arguments: {} } : undefined
        if (call) { yield { toolCalls: [{ id: `c${n}`, type: 'function', function: call }] }; return }
        yield { content: 'done' }
      },
    }
    const runner = new AgentTurnRunner({
      llm, model: 'bonsai-9b', toolRegistry: registry, tools: registry.definitions(), toolExecutor: registry, permissionMode: 'accept-all',
      bootstrapSystemPrompt: () => 'FULL', promptProfileForSession: () => 'lean',
    })
    for await (const event of runner.run(sessionFor(root, 'lean-search'), 'Explore the tools for managing commands.', new AbortController().signal)) void event
    expect(requests.length).toBe(4)
    const tools = requests[3]!.messages.filter(m => m.role === 'tool').map(m => String(m.content))
    expect(tools[0]).toContain('Your tool list is not everything you can use')
    expect(tools[0]).toContain('list_commands')
    expect(names(requests[2]!.tools)).toContain('list_commands')
    expect(tools[2]).not.toContain('Tool execution failed')
  } finally { await rm(root, { recursive: true, force: true }) }
}, 20_000)

test('default lean prompt plus tools, with the example, stays within the 3,100-token budget', async () => {
  const { leanPromptSize } = await import('../src/runtime/leanPrompt.js')
  const reg = new ToolRegistry({ deferredToolLoading: true })
  registerCoreTools(reg, { workspaceRoot: '/workspace', computerUseTool: {} } as never)
  registerClaudeWorkflowTools(reg, { userPromptManager: { request: async () => ({ answer: '' }) } } as never)
  const surface = leanToolSurface(reg.definitions())
  const prompt = buildLeanSystemPrompt({
    cwd: '/workspace/dev/Documents/Projects/a-fairly-long-project-name', model: 'bonsai-8b-q4', date: '2026-11-02',
    toolNames: surface.coreNames, loadableToolNames: surface.loadableNames, projectInstructions: 'y'.repeat(1500),
  })
  expect(leanPromptSize(prompt, surface.tools).estimatedTokens).toBeLessThanOrEqual(3100)
})
