// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { AGENT_MEMORY_TOOL_DEFINITIONS } from '../src/tools/agentMemoryTools.js'
import { NOTEBOOK_EDIT_TOOL_DEFINITION } from '../src/tools/claudeTools/notebook.js'
import { CLAUDE_AGENT_TOOL_DEFINITIONS } from '../src/tools/claudeTools/agentOps.js'
import { LSP_TOOL_DEFINITION } from '../src/tools/claudeTools/search.js'
import { DATA_TOOL_DEFINITIONS } from '../src/tools/dataTools.js'
import { MATH_TOOL_DEFINITIONS } from '../src/tools/mathTools.js'
import { AI_TOOL_DEFINITIONS } from '../src/tools/aiTools.js'
import { APPEND_FILE_DEFINITION, LIST_DIR_DEFINITION } from '../src/tools/fileTools.js'
import { XLSX_READER_DEFINITION } from '../src/tools/xlsxTools.js'
import { DUCKDUCKGO_SEARCH_DEFINITION } from '../src/tools/duckduckgoEngine.js'
import { GOOGLE_SEARCH_DEFINITION } from '../src/tools/googleSearch.js'
import { TEXT_TO_SPEECH_DEFINITION, TRANSCRIBE_AUDIO_DEFINITION, VISION_ANALYZE_DEFINITION } from '../src/tools/mediaTools.js'
import { MEMORY_TOOL_DEFINITIONS } from '../src/tools/memoryTools.js'
import { EXEC_COMMAND_DEFINITION, LIST_COMMANDS_DEFINITION } from '../src/tools/processTools.js'
import { SYSTEM_TOOL_DEFINITIONS } from '../src/tools/systemTools.js'
import type { JsonObject, ToolDefinition } from '../src/types/toolCalls.js'
import { WEB_TOOL_DEFINITIONS } from '../src/tools/webTools.js'

const DEFINITIONS: readonly ToolDefinition[] = [
  ...SYSTEM_TOOL_DEFINITIONS,
  ...MATH_TOOL_DEFINITIONS,
  ...AI_TOOL_DEFINITIONS,
  ...DATA_TOOL_DEFINITIONS,
  ...WEB_TOOL_DEFINITIONS,
  ...MEMORY_TOOL_DEFINITIONS,
  ...AGENT_MEMORY_TOOL_DEFINITIONS,
  EXEC_COMMAND_DEFINITION,
  LSP_TOOL_DEFINITION,
  NOTEBOOK_EDIT_TOOL_DEFINITION,
  DUCKDUCKGO_SEARCH_DEFINITION,
  GOOGLE_SEARCH_DEFINITION,
  VISION_ANALYZE_DEFINITION,
  TEXT_TO_SPEECH_DEFINITION,
  TRANSCRIBE_AUDIO_DEFINITION,
  APPEND_FILE_DEFINITION,
  LIST_DIR_DEFINITION,
  LIST_COMMANDS_DEFINITION,
  XLSX_READER_DEFINITION,
  ...CLAUDE_AGENT_TOOL_DEFINITIONS.filter(definition =>
    ['TaskStopTool', 'TaskUpdateTool', 'CheckAgentMessages', 'ResetAgent'].includes(definition.function.name)),
]

function describes(name: string): string {
  const found = DEFINITIONS.find(definition => definition.function.name === name)
  if (found === undefined) throw new Error('no definition named ' + name)
  return found.function.description
}

// A one-clause description is the failure this lane exists to prevent: the doctrine that
// stops a tool being misused is only paid for when the tool is loaded, so it belongs here
// and not in the shared system prompt.
test('every tool description carries more than a single restated clause', () => {
  for (const definition of DEFINITIONS) {
    expect(definition.function.description.length).toBeGreaterThan(240)
  }
})

// The web tools take `timeout` in seconds while every other bounded tool in the runtime
// takes milliseconds; the schema exposes a bare integer, so only the description can say so.
test('web tool descriptions state the timeout unit the schema cannot', () => {
  for (const definition of WEB_TOOL_DEFINITIONS) {
    expect(definition.function.description).toContain('SECONDS')
    expect(properties(definition).timeout).toMatchObject({ maximum: 300, minimum: 1 })
  }
})

// A description that quotes a default drifts silently when the constant moves.
test('exec_command quotes the same limits its schema declares', () => {
  const schema = properties(EXEC_COMMAND_DEFINITION)
  const description = EXEC_COMMAND_DEFINITION.function.description
  expect(description).toContain(String(numberField(schema.timeout_ms, 'default')))
  expect(description).toContain(String(numberField(schema.max_output_chars, 'default')))
})

test('the highest-cost footgun of each tool is named in its own description', () => {
  // Silent misuse rather than an error is what needs pre-empting, tool by tool.
  expect(describes('exec_command')).toContain('no shell')
  expect(describes('exec_command')).toContain('exitCode is a normal successful call')
  expect(describes('EnvironmentManager')).toContain('identical to a genuinely unset variable')
  expect(describes('DateTimeProcessor')).toContain('day/month/year')
  expect(describes('CSVProcessor')).toContain('every cell comes back as a string')
  expect(describes('TextProcessor')).toContain('never opens a file')
  expect(describes('JSONProcessor')).toContain('does NOT read a file')
  expect(describes('DataConverter')).toContain('not byte-safe')
  expect(describes('WebScraper')).toContain('no JavaScript ever runs')
  expect(describes('APIClient')).toContain('only for GET and HEAD')
  expect(describes('RSSReader')).toContain('no autodiscovery')
  expect(describes('URLAnalyzer')).toContain('NO network request')
  expect(describes('delete_memory')).toContain('wipes it')
  expect(describes('search_memory')).toContain('not semantic search')
  expect(describes('agent_memory_write')).toContain('never a patch')
  expect(describes('agent_memory_learn')).toContain('currently ignored')
  expect(describes('LSPTool')).toContain('zero-based')
  expect(describes('NotebookEditTool')).toContain('converts that cell to code')
  expect(describes('DuckDuckGoSearch')).toContain('NOT general web search')
  expect(describes('GoogleSearch')).toContain('not a thrown error')
  expect(describes('vision_analyze')).toContain('both or neither is refused')
  expect(describes('text_to_speech')).toContain('writes no file')
  expect(describes('transcribe_audio')).toContain('no path argument')
  expect(describes('AppendFile')).toContain('AFTER `lines`, never before')
  expect(describes('ListDir')).toContain('one level only')
  expect(describes('list_commands')).toContain('does not mean it is still running')
  expect(describes('XlsxReader')).toContain('check `truncated`')
  expect(describes('TaskStopTool')).toContain('Read the output you still need')
  expect(describes('TaskUpdateTool')).toContain('does not interrupt the current step')
  expect(describes('CheckAgentMessages')).toContain('DRAINS the mailbox')
  expect(describes('ResetAgent')).toContain('re-sends its last input')
  expect(describes('StatisticalAnalyzer')).toContain('split in HALF')
  expect(describes('MathematicalFunctions')).toContain('RADIANS')
  expect(describes('Calculator')).toContain('does not round')
  expect(describes('NumberTheory')).toContain('sequence length')
  expect(describes('UnitConverter')).toContain('cross-category')
  expect(describes('TextEmbedder')).toContain('THIS call')
  expect(describes('TextSimilarity')).toContain('not meaning')
  expect(describes('TextClassifier')).toContain('REQUIRES `categories`')
  expect(describes('TextSummarizer')).toContain('cannot paraphrase')
  expect(describes('EntityExtractor')).toContain('false positives')
})

function properties(definition: ToolDefinition): JsonObject {
  const schema = definition.function.parameters as JsonObject
  const found = schema.properties
  if (!isObject(found)) throw new Error(definition.function.name + ' has no properties')
  return found
}

function numberField(value: unknown, key: string): number {
  if (!isObject(value)) throw new Error('expected a schema object')
  const found = value[key]
  if (typeof found !== 'number') throw new Error('expected a numeric ' + key)
  return found
}

function isObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}
