// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { loadBuiltinAgentDefinitions } from '../src/agents/definitions.js'
import { ValidationError } from '../src/core/errors.js'
import {
  LEAN_CORE_TOOL_NAMES, automaticPromptProfile, buildLeanSystemPrompt,
  leanProjectInstructions, leanPromptSize, parsePromptProfileConfig, selectLeanTools,
} from '../src/runtime/leanPrompt.js'
import { CLAUDE_WORKFLOW_TOOL_DEFINITIONS } from '../src/tools/claudeTools/workflow.js'
import { CSV_PROCESSOR_DEFINITION } from '../src/tools/dataTools.js'
import {
  FILE_EDIT_TOOL_DEFINITION, GLOB_TOOL_DEFINITION, GREP_TOOL_DEFINITION,
  LIST_DIR_DEFINITION, READ_FILE_DEFINITION, WRITE_FILE_DEFINITION,
} from '../src/tools/fileTools.js'
import { CHECK_COMMAND_DEFINITION, EXEC_COMMAND_DEFINITION } from '../src/tools/processTools.js'
import { XLSX_CONVERT_DEFINITION, XLSX_READER_DEFINITION, XLSX_WRITER_DEFINITION } from '../src/tools/xlsxTools.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'

const askUser = CLAUDE_WORKFLOW_TOOL_DEFINITIONS.find(t => t.function.name === 'AskUserQuestionTool')
if (askUser === undefined) throw new Error('AskUserQuestionTool definition is missing')

const REAL_DEFINITIONS: readonly ToolDefinition[] = [
  READ_FILE_DEFINITION, WRITE_FILE_DEFINITION, LIST_DIR_DEFINITION, GLOB_TOOL_DEFINITION, GREP_TOOL_DEFINITION,
  FILE_EDIT_TOOL_DEFINITION, EXEC_COMMAND_DEFINITION, CHECK_COMMAND_DEFINITION, CSV_PROCESSOR_DEFINITION,
  XLSX_WRITER_DEFINITION, XLSX_READER_DEFINITION, XLSX_CONVERT_DEFINITION, askUser, CLAUDE_WORKFLOW_TOOL_DEFINITIONS[0]!,
]

const advisor = (): ToolDefinition => ({
  type: 'function',
  function: {
    name: 'AskAdvisor', description: 'Ask a stronger model for advice. Use only when stuck.',
    parameters: { type: 'object', properties: { question: { type: 'string', description: 'The problem.' } }, required: ['question'] },
  },
})

test('parsePromptProfileConfig: profile wins, then env, then runtime, default full', () => {
  expect(parsePromptProfileConfig({}, {})).toBe('full')
  expect(parsePromptProfileConfig({ prompt_profile: 'lean' }, {})).toBe('lean')
  expect(parsePromptProfileConfig({ prompt_profile: 'lean' }, { XERXES_PROMPT_PROFILE: 'full' })).toBe('full')
  expect(parsePromptProfileConfig({}, { XERXES_PROMPT_PROFILE: ' LEAN ' })).toBe('lean')
  expect(parsePromptProfileConfig({ prompt_profile: 'full' }, { XERXES_PROMPT_PROFILE: 'full' }, 'lean')).toBe('lean')
  expect(parsePromptProfileConfig({ prompt_profile: null }, {})).toBe('full')
})

test('parsePromptProfileConfig rejects unknown values instead of defaulting', () => {
  expect(() => parsePromptProfileConfig({ prompt_profile: 'tiny' }, {})).toThrow(ValidationError)
  expect(() => parsePromptProfileConfig({}, { XERXES_PROMPT_PROFILE: 'tiny' })).toThrow('XERXES_PROMPT_PROFILE')
  expect(() => parsePromptProfileConfig({ prompt_profile: 3 }, {})).toThrow('prompt_profile')
})

test('selectLeanTools keeps only the core set and shortens descriptions without touching structure', () => {
  const selected = selectLeanTools([...REAL_DEFINITIONS, advisor()])
  const names = selected.map(t => t.function.name)
  for (const n of ['ReadFile', 'exec_command', 'check_command', 'XlsxWriter', 'AskAdvisor']) expect(names).toContain(n)
  expect(names).not.toContain('TodoWriteTool')
  for (const tool of selected) {
    expect(tool.function.description.length).toBeLessThanOrEqual(200)
    const orig = REAL_DEFINITIONS.find(c => c.function.name === tool.function.name)
    if (orig === undefined) continue
    const params = tool.function.parameters as { required?: string[]; properties: Record<string, { type?: unknown; description?: string }> }
    const origParams = orig.function.parameters as typeof params
    expect(params.required).toEqual(origParams.required)
    for (const [k, prop] of Object.entries(params.properties)) {
      expect(prop.type).toEqual(origParams.properties[k]?.type)
      expect((prop.description ?? '').length).toBeLessThanOrEqual(80)
    }
  }
  expect(selected.find(t => t.function.name === 'exec_command')?.function.description.startsWith('Run one executable directly from an argv list.')).toBe(true)
})

test('selectLeanTools omits AskAdvisor when it is not registered and honours extra and protected', () => {
  expect(selectLeanTools(REAL_DEFINITIONS).map(t => t.function.name)).not.toContain('AskAdvisor')
  expect(selectLeanTools(REAL_DEFINITIONS, { extra: ['TodoWriteTool'] }).map(t => t.function.name)).toContain('TodoWriteTool')
  const guarded = selectLeanTools(REAL_DEFINITIONS, { protected: true, extra: ['exec_command'] }).map(t => t.function.name)
  expect(guarded).not.toContain('exec_command')
  expect(guarded).toContain('ReadFile')
})

test('buildLeanSystemPrompt states the rules, adapts to tools, and clips project instructions', () => {
  const base = { cwd: '/work/proj', model: 'bonsai-8b', date: '2026-11-02' }
  const withAdv = buildLeanSystemPrompt({ ...base, toolNames: ['ReadFile', 'AskAdvisor', 'XlsxWriter'] })
  for (const s of ['/work/proj', 'bonsai-8b', 'Read a file before you edit it', 'read-only', 'Never say you checked', 'Keep names, labels and IDs as the input spells them', 'AskAdvisor', 'XlsxWriter']) {
    expect(withAdv).toContain(s)
  }
  const withConv = buildLeanSystemPrompt({ ...base, toolNames: ['XlsxWriter', 'XlsxConvert'] })
  expect(withConv).toContain('convert .xlsx to CSV and back with XlsxConvert')
  expect(withConv.match(/XlsxWriter/g)).toHaveLength(1)
  const without = buildLeanSystemPrompt({ ...base, toolNames: ['ReadFile'] })
  expect(without).not.toContain('AskAdvisor')
  expect(without).not.toContain('exec_command')
  expect(buildLeanSystemPrompt({ ...base, toolNames: [], projectInstructions: 'x'.repeat(5000) }).length).toBeLessThan(without.length + 1700)
})

test('lean prompt plus real tool schemas, with a full instruction block, stays within 3,100 tokens', () => {
  const tools = selectLeanTools([...REAL_DEFINITIONS, advisor()])
  const prompt = buildLeanSystemPrompt({
    cwd: '/workspace/dev/Documents/Projects/a-fairly-long-project-name', model: 'bonsai-8b-q4', date: '2026-11-02',
    toolNames: tools.map(t => t.function.name), projectInstructions: 'y'.repeat(1500),
  })
  const size = leanPromptSize(prompt, tools)
  expect(size.estimatedTokens).toBeLessThanOrEqual(3100)
  expect(tools.map(t => t.function.name)).not.toContain('ListDir')
  expect(size.chars).toBe(prompt.length + JSON.stringify(tools).length)
  expect(size.estimatedTokens - Math.ceil(prompt.length / 4)).toBeLessThan(leanPromptSize('', REAL_DEFINITIONS).estimatedTokens)
})

test('work in a plain folder is told where finished files go; a code project is not', () => {
  const base = { cwd: '/work/proj', model: 'bonsai-8b', date: '2026-11-02', toolNames: ['ReadFile', 'WriteFile'] }
  expect(buildLeanSystemPrompt({ ...base, documentFolder: true })).toContain('Save finished files straight in the working directory')
  expect(buildLeanSystemPrompt({ ...base, documentFolder: false })).not.toContain('finished files')
  const tools = selectLeanTools([...REAL_DEFINITIONS, advisor()])
  expect(leanPromptSize(buildLeanSystemPrompt({ ...base, documentFolder: true, toolNames: tools.map(t => t.function.name), projectInstructions: 'y'.repeat(1500) }), tools).estimatedTokens).toBeLessThanOrEqual(3200)
})

test('the coder agent local workers run as can use the Excel tools', () => {
  const coder = loadBuiltinAgentDefinitions().get('coder')
  if (coder === undefined) throw new Error('coder agent profile is missing')
  for (const n of ['XlsxReader', 'XlsxWriter', 'XlsxConvert']) {
    expect(coder.allowedTools).toContain(n)
    expect(coder.excludeTools).not.toContain(n)
  }
})

test('the default agent profile admits every lean core tool, so lean mode is not cut down by the profile', () => {
  const agent = loadBuiltinAgentDefinitions().get('default')
  if (agent === undefined) throw new Error('default agent profile is missing')
  const declared = new Set(agent.tools), excluded = new Set(agent.excludeTools)
  expect(LEAN_CORE_TOOL_NAMES.filter(n => !declared.has(n) || excluded.has(n))).toEqual([])
})

test('with nothing configured, a Bonsai model or a known window of 32K or less picks lean', () => {
  for (const [opts, expected] of [
    [{ model: 'ternary-bonsai-2-27b', contextLimit: 262_144 }, 'lean'], [{ model: 'prism-ml/ternary-bonsai-2-27b' }, 'lean'],
    [{ model: 'gpt-5.5', contextLimit: 262_144 }, 'full'], [{ contextLimit: 16_384 }, 'lean'],
    [{ contextLimit: 32_768 }, 'lean'], [{ contextLimit: 131_072 }, 'full'], [{}, 'full'],
  ] as const) expect(automaticPromptProfile(opts)).toBe(expected)
  expect(parsePromptProfileConfig({}, {}, 'full', { contextLimit: 16_384 })).toBe('full')
  expect(parsePromptProfileConfig({ prompt_profile: 'full' }, {}, undefined, { contextLimit: 16_384 })).toBe('full')
  expect(parsePromptProfileConfig({}, { XERXES_PROMPT_PROFILE: 'full' }, undefined, { contextLimit: 16_384 })).toBe('full')
  expect(parsePromptProfileConfig({}, {}, undefined, { contextLimit: 16_384 })).toBe('lean')
  expect(parsePromptProfileConfig({}, {})).toBe('full')
})

test('project instructions: one file as written, several labelled, a long block cut with the files to read', () => {
  expect(leanProjectInstructions([])).toBeUndefined()
  const agents = { name: 'AGENTS.md' as const, path: '/work/AGENTS.md', content: 'Use bun, not npm.\n' }
  const claude = { name: 'CLAUDE.md' as const, path: '/work/CLAUDE.md', content: 'Write tests first.' }
  expect(leanProjectInstructions([agents])).toBe('Use bun, not npm.')
  expect(leanProjectInstructions([agents, claude])).toBe('[AGENTS.md]\nUse bun, not npm.\n\n[CLAUDE.md]\nWrite tests first.')
  const long = leanProjectInstructions([{ ...agents, content: 'word '.repeat(1000) }, claude])
  expect(long?.length).toBeLessThanOrEqual(1500)
  expect(long).toContain('Read /work/AGENTS.md, /work/CLAUDE.md for the rest.')
  expect(leanProjectInstructions([{ ...agents, content: 'Use\u200b bun.' }])).not.toContain('\u200b')
})
