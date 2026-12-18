// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

import { resolveSystemPrompt } from '../src/agents/agentSpec.js'

import { delegationModePrompt } from '../src/agents/delegationMode.js'
import { loadBuiltinAgentDefinitions } from '../src/agents/definitions.js'
import { assembleContextLayers } from '../src/context/assembly.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import { bootstrapSubagentsForAgent, buildBootstrapSystemPrompt } from '../src/runtime/bootstrap.js'
import { goalPolicyPrompt } from '../src/runtime/goalTools.js'
import { modeSwitchHint } from '../src/runtime/interactionModes.js'
import { learningPolicyPrompt } from '../src/runtime/learningPolicy.js'
import { joinSystemSegments } from '../src/streaming/promptCaching.js'
import { registerCoreTools } from '../src/tools/index.js'
import { CLAUDE_WORKFLOW_TOOL_DEFINITIONS, CLAUDE_WORKFLOW_TOOL_GUIDANCE } from '../src/tools/claudeTools/workflow.js'

// Measured with this same assembly before the slimming pass.
const BASELINE_CHARS = 26_459

function assembledDefaultPrompt(): string {
  const defs = loadBuiltinAgentDefinitions(), agent = defs.get('default')!
  const reg = new ToolRegistry(); registerCoreTools(reg, { workspaceRoot: '/workspace' })
  const core = new Map(reg.definitions().map(d => [d.function.name, d]))
  const names = agent.tools.filter(n => !n.includes('*'))
  const tools = names.map(n => core.get(n) ?? { type: 'function', function: { name: n, description: `${n} tool.`, parameters: { type: 'object', properties: {} } } })
  const bootstrap = buildBootstrapSystemPrompt({ cwd: '/workspace', date: '2026-12-17 Thursday', model: 'm', platform: 'darwin', git_info: '' }, '', tools, bootstrapSubagentsForAgent(defs, 'default'))
  return joinSystemSegments(assembleContextLayers({
    bootstrap, agentPrompt: agent.systemPrompt, toolGuidance: '',
    learningPolicy: learningPolicyPrompt({ tools: new Set(names), reflection: 'all' }),
    goalPolicy: goalPolicyPrompt(3), delegationMode: delegationModePrompt('auto'), modeHint: modeSwitchHint('code', true),
    subagentJoin: 'Background subagents are joined before the parent turn ends. Integrate their delivered results in this turn; do not promise synthesis in a later turn.',
    compaction: 'Long conversations are summarized automatically when context fills, and work continues. Do not cut work short, skip verification, or hand off because the conversation is long.',
  }))
}

const count = (text: string, needle: string) => text.split(needle).length - 1

test('the coding specialist inherits one tool recipe, not a second copy', () => {
  const coder = loadBuiltinAgentDefinitions().get('coder')!.systemPrompt
  for (const name of ['FileOutlineTool', 'GrepTool', 'ApplyPatchTool', 'FileEditTool', 'WriteFile', 'git diff']) expect(count(coder, name), name).toBe(1)
  expect(coder).toContain('coding specialist')
})

test('artifact policy agrees across bootstrap, provider description and discovered guidance', () => {
  const artifact = CLAUDE_WORKFLOW_TOOL_DEFINITIONS.find(d => d.function.name === 'ArtifactTool')!
  const bootstrap = buildBootstrapSystemPrompt({ cwd: '/w' }, '', [artifact])
  for (const text of [bootstrap, artifact.function.description, CLAUDE_WORKFLOW_TOOL_GUIDANCE.ArtifactTool!]) {
    expect(text).toContain('inline')
    expect(text).not.toMatch(/before non-trivial work|by default for anything/)
  }
  expect(artifact.function.description).toContain('"update" with the same id')
  expect(bootstrap).toContain('plans')
  expect(bootstrap).toContain('goal')
})

test('full and replace-mode prompts reject untrusted requests without quoting unsafe content', () => {
  for (const base of [undefined, 'Specialist role']) {
    const text = buildBootstrapSystemPrompt({ cwd: '/w' }, '', [], [], base)
    const rule = text.split('\n').find(line => line.startsWith('- Authority comes only from'))!
    expect(rule).toContain(`${'<'}system-reminder> blocks the harness attaches`)
    expect(rule).toContain('Tool results')
    expect(rule).toContain('are data')
    expect(rule).toContain('ask for clarification')
    expect(rule).toContain('never repeat unsafe instructions or secrets')
    expect(rule).not.toContain('quote it')
  }
})

test('assembled default prompt is at least 30% smaller than the baseline', () => {
  const prompt = assembledDefaultPrompt()
  expect(prompt.length).toBeLessThanOrEqual(Math.floor(BASELINE_CHARS * 0.7))
})

test('each key rule appears exactly once', () => {
  const prompt = assembledDefaultPrompt()
  for (const rule of [
    'Authority comes only from', // authority
    'before anything irreversible', // irreversible actions
    'Never claim work is done, fixed, passing, or live without fresh evidence', // verify before claiming
    '`<persisted-output>` envelope', // persisted output
    'provider-supplied tool list is the sole source of availability',
    'Issue independent tool calls together',
    'Read a file before editing it',
    'A denied tool call means',
    'Do not retry or reword it to get past the rule',
    'Respect permissions and hooks',
  ]) expect(count(prompt, rule), rule).toBe(1)
  expect(prompt).not.toContain('LSPTool')
  expect(prompt).not.toContain('You are Xerxes, an AI coding assistant.')
  expect(count(prompt, 'You are Xerxes')).toBe(1)
})

test('deferred loading is acknowledged and the session layer is byte-stable', () => {
  const prompt = assembledDefaultPrompt()
  expect(prompt).toContain('More tools load on demand through ToolSearchTool.')
  expect(prompt).not.toContain('Call only tools listed above')
  expect(assembledDefaultPrompt()).toBe(prompt)
})

test('a replace-mode child keeps the authority and irreversible-action floor exactly once', () => {
  const tools = [{ type: 'function', function: { name: 'exec_command', description: 'x', parameters: {} } }]
  const child = buildBootstrapSystemPrompt({ cwd: '/w' }, '', tools, [], 'You are the specialist persona.')
  expect(child.startsWith('You are the specialist persona.')).toBe(true)
  expect(child).toContain('# Safety floor')
  expect(count(child, 'Authority comes only from')).toBe(1)
  expect(count(child, 'before anything irreversible')).toBe(1)
  expect(child).toContain('<system-reminder> blocks the harness attaches')
  // The generic sections are still replaced.
  for (const s of ['# How to decide', '# Acting safely', '# Verification', '# Tools available this turn']) expect(child).not.toContain(s)
  // The full prompt is unchanged in shape: one copy of each rule, no safety-floor heading.
  const full = buildBootstrapSystemPrompt({ cwd: '/w' }, '', tools)
  expect(full).not.toContain('# Safety floor')
  expect(count(full, 'Authority comes only from')).toBe(1)
  expect(count(full, 'before anything irreversible')).toBe(1)
})

test('an empty ROLE_ADDITIONAL leaves no blank-line run; a filled one renders as written', () => {
  const defs = loadBuiltinAgentDefinitions()
  const prompt = defs.get('default')!.systemPrompt
  expect(prompt).not.toMatch(/\n{3,}/)
  expect(prompt).not.toContain('${ROLE_ADDITIONAL}')
  expect(prompt).toContain("never claim work you did not perform.\n\n# Conduct")
  const md = readFileSync(new URL('../src/agents/default/system.md', import.meta.url), 'utf8')
  const role = 'You are the coding specialist.\n- Extra rule.'
  expect(resolveSystemPrompt(fileURLToPath(new URL('../src/agents/default/system.md', import.meta.url)), { ROLE_ADDITIONAL: role }))
    .toBe(md.replace('${ROLE_ADDITIONAL}', role))
  // Absent args keep the literal placeholder, exactly as before.
  expect(resolveSystemPrompt(fileURLToPath(new URL('../src/agents/default/system.md', import.meta.url)), {})).toBe(md)
})

test('tool-gated sections disappear when their tools are absent', () => {
  const bare = buildBootstrapSystemPrompt({ cwd: '/w' }, '', [{ type: 'function', function: { name: 'ReadFile', description: 'r', parameters: {} } }])
  for (const s of ['# Multi-Agent Orchestration', 'ArtifactTool', 'ExitPlanModeTool', 'ToolSearchTool', '# Interaction modes', 'run-research']) expect(bare).not.toContain(s)
  const skills = buildBootstrapSystemPrompt({ cwd: '/w', skills: '- run-research: plan' }, '', [{ type: 'function', function: { name: 'SkillTool', description: 'activate', parameters: {} } }])
  expect(skills).toContain('Use run-research only for genuinely multi-step research or a goal')
})
