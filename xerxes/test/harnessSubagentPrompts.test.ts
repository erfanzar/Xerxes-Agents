// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'

import type { AgentDefinition } from '../src/agents/definitions.js'
import { SUBAGENT_BLOCKED_TOOLS, SUBAGENT_CALLER_PROMPT, SubAgentManager, filterSubagentTools, type SubagentTaskRunRequest } from '../src/agents/subagentManager.js'
import { embeddedJsonObject, parseReflectionProposal } from '../src/runtime/reflection.js'

const evidence = '[ERROR] bun test failed: missing fixture'
const proposal = {
  kind: 'skill_create', target: 'fixture-check', rationale: 'The [ERROR] step shows fixtures were missing.', evidence: [evidence],
  skill: { description: 'Check fixtures before running tests.', instructions: 'List fixtures first.' },
}
const json = JSON.stringify(proposal)

test('reflection accepts bare JSON, one ```json fence, or one object inside prose', () => {
  const expected = { type: 'proposal', proposal } as unknown as ReturnType<typeof parseReflectionProposal>
  expect(parseReflectionProposal(json)).toEqual(expected)
  expect(parseReflectionProposal('```json\n' + json + '\n```')).toEqual(expected)
  expect(parseReflectionProposal('```\n' + JSON.stringify(proposal, null, 2) + '\n```')).toEqual(expected)
  expect(parseReflectionProposal(`Here is my proposal:\n${json}\nThanks.`)).toEqual(expected)
  expect(parseReflectionProposal('```\nnone\n```')).toEqual({ type: 'none' })
  expect(parseReflectionProposal('Nothing worth keeping: {"kind":"none"}')).toEqual({ type: 'none' })
})

test('reflection still rejects ambiguous or invalid wrapped output', () => {
  for (const text of [
    `${json}\n${json}`, `First ${json} then ${json}`, '```json\n' + json + '\n```\n```json\n' + json + '\n```',
    `Options: [${json}]`, `[${json},${json}]`, 'prose with no object', 'broken {"kind": ',
    `Proposal: ${JSON.stringify({ ...proposal, extra: 'x' })}`, `Proposal: ${JSON.stringify({ ...proposal, kind: 'shell_execute' })}`,
  ]) expect(parseReflectionProposal(text).type).toBe('invalid')
  // String-aware scanning: braces inside string values do not split the object.
  const tricky = { ...proposal, skill: { ...proposal.skill, instructions: 'Use } and { and "quoted \\" braces" freely.' } }
  expect(embeddedJsonObject(`See: ${JSON.stringify(tricky)} end`)).toEqual(tricky)
})

const def = (systemPrompt: string): AgentDefinition => ({
  name: 'helper', description: 'd', systemPrompt, model: '', tools: [], allowedTools: null, excludeTools: [], source: 'test', maxDepth: 3, isolation: '',
})

async function childSystemPrompt(options: { systemPrompt?: string; agentDefinition?: AgentDefinition }): Promise<string> {
  const calls: SubagentTaskRunRequest[] = []
  const mgr = new SubAgentManager({ runner: async req => { calls.push(req); return { content: 'ok' } } })
  try {
    const task = await mgr.spawn({ prompt: 'do it', ...options })
    expect((await mgr.wait(task.id, 1_000))?.status).toBe('completed')
    return calls[0]?.systemPrompt ?? ''
  } finally { await mgr.close() }
}

test('every child gets the caller framing, with or without a definition or base prompt', async () => {
  expect(await childSystemPrompt({})).toBe(SUBAGENT_CALLER_PROMPT)
  expect(await childSystemPrompt({ systemPrompt: '' })).toBe(SUBAGENT_CALLER_PROMPT)
  expect(await childSystemPrompt({ systemPrompt: 'base system' })).toBe(`${SUBAGENT_CALLER_PROMPT}\n\nbase system`)
  expect(await childSystemPrompt({ agentDefinition: def(''), systemPrompt: 'base' })).toBe(`${SUBAGENT_CALLER_PROMPT}\n\nbase`)
  expect(await childSystemPrompt({ agentDefinition: def('Role text.'), systemPrompt: 'base' })).toBe(`${SUBAGENT_CALLER_PROMPT}\n\nRole text.\n\nbase`)
})

test('children never get a user-question tool, even when delegation is allowed', () => {
  for (const n of ['AskUserQuestionTool', 'ask_user', 'clarify']) expect(SUBAGENT_BLOCKED_TOOLS.has(n)).toBeTrue()
  const toolSchemas = ['ReadFile', 'AskUserQuestionTool', 'ask_user', 'clarify'].map(name => ({ name }))
  const names = (config: Record<string, unknown>, isSubagent: boolean) =>
    filterSubagentTools({ toolSchemas, config, isSubagent, toolExecutor: () => 'ok' }).toolSchemas.map(s => s.name)
  expect(names({}, true)).toEqual(['ReadFile'])
  expect(names({ _allowSubagentDelegation: true }, true)).toEqual(['ReadFile'])
  const filtered = filterSubagentTools({ toolSchemas, config: { _allowSubagentDelegation: true }, isSubagent: true, toolExecutor: () => 'ok' })
  expect(filtered.execute?.('AskUserQuestionTool', { question: 'q' })).toContain('not allowed')
  // The main agent (not a subagent) keeps the tool.
  expect(names({}, false)).toContain('AskUserQuestionTool')
})

test('planner preset agrees with the caller framing: as a subagent it reports open questions instead of asking', () => {
  const yaml = readFileSync(join(import.meta.dir, '../src/agents/default/planner.yaml'), 'utf8')
  expect(yaml).toContain('When you run as a subagent, never ask the user directly')
  expect(yaml).toContain('let the parent agent decide')
  expect(SUBAGENT_CALLER_PROMPT).toContain('Do not directly ask the end user questions')
})
