// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { AGENT_MEMORY_TOOL_DEFINITIONS } from '../src/tools/agentMemoryTools.js'
import { AI_TOOL_DEFINITIONS } from '../src/tools/aiTools.js'
import { CLAUDE_AGENT_TOOL_DEFINITIONS } from '../src/tools/claudeTools/agentOps.js'
import { NOTEBOOK_EDIT_TOOL_DEFINITION } from '../src/tools/claudeTools/notebook.js'
import { LSP_TOOL_DEFINITION } from '../src/tools/claudeTools/search.js'
import { DATA_TOOL_DEFINITIONS } from '../src/tools/dataTools.js'
import { DUCKDUCKGO_SEARCH_DEFINITION } from '../src/tools/duckduckgoEngine.js'
import { APPEND_FILE_DEFINITION, LIST_DIR_DEFINITION } from '../src/tools/fileTools.js'
import { GOOGLE_SEARCH_DEFINITION } from '../src/tools/googleSearch.js'
import { MATH_TOOL_DEFINITIONS } from '../src/tools/mathTools.js'
import { TEXT_TO_SPEECH_DEFINITION, TRANSCRIBE_AUDIO_DEFINITION, VISION_ANALYZE_DEFINITION } from '../src/tools/mediaTools.js'
import { MEMORY_TOOL_DEFINITIONS } from '../src/tools/memoryTools.js'
import { PDF_WRITER_DEFINITION } from '../src/tools/pdfTools.js'
import { EXEC_COMMAND_DEFINITION, LIST_COMMANDS_DEFINITION } from '../src/tools/processTools.js'
import { SYSTEM_TOOL_DEFINITIONS } from '../src/tools/systemTools.js'
import { WEB_TOOL_DEFINITIONS } from '../src/tools/webTools.js'
import { XLSX_READER_DEFINITION } from '../src/tools/xlsxTools.js'
import type { JsonObject, ToolDefinition } from '../src/types/toolCalls.js'

const DEFINITIONS: readonly ToolDefinition[] = [
  ...SYSTEM_TOOL_DEFINITIONS, ...MATH_TOOL_DEFINITIONS, ...AI_TOOL_DEFINITIONS, ...DATA_TOOL_DEFINITIONS,
  ...WEB_TOOL_DEFINITIONS, ...MEMORY_TOOL_DEFINITIONS, ...AGENT_MEMORY_TOOL_DEFINITIONS,
  EXEC_COMMAND_DEFINITION, LSP_TOOL_DEFINITION, NOTEBOOK_EDIT_TOOL_DEFINITION, DUCKDUCKGO_SEARCH_DEFINITION,
  GOOGLE_SEARCH_DEFINITION, VISION_ANALYZE_DEFINITION, TEXT_TO_SPEECH_DEFINITION, TRANSCRIBE_AUDIO_DEFINITION,
  APPEND_FILE_DEFINITION, LIST_DIR_DEFINITION, LIST_COMMANDS_DEFINITION, XLSX_READER_DEFINITION, PDF_WRITER_DEFINITION,
  ...CLAUDE_AGENT_TOOL_DEFINITIONS.filter(d => ['TaskStopTool', 'TaskUpdateTool', 'CheckAgentMessages', 'ResetAgent'].includes(d.function.name)),
]

const isObject = (v: unknown): v is JsonObject => typeof v === 'object' && v !== null && !Array.isArray(v)
const describes = (name: string): string => {
  const found = DEFINITIONS.find(d => d.function.name === name)
  if (!found) throw new Error('no definition named ' + name)
  return found.function.description
}
const properties = (def: ToolDefinition): JsonObject => {
  const found = (def.function.parameters as JsonObject).properties
  if (!isObject(found)) throw new Error(def.function.name + ' has no properties')
  return found
}
const numberField = (v: unknown, key: string): number => {
  if (!isObject(v) || typeof v[key] !== 'number') throw new Error('expected a numeric ' + key)
  return v[key]
}

test('every tool description carries more than a single restated clause', () => {
  for (const d of DEFINITIONS) expect(d.function.description.length).toBeGreaterThan(240)
})

test('web tool descriptions state the timeout unit the schema cannot', () => {
  for (const d of WEB_TOOL_DEFINITIONS) {
    expect(d.function.description).toContain('SECONDS')
    expect(properties(d).timeout).toMatchObject({ maximum: 300, minimum: 1 })
  }
})

test('exec_command quotes the same limits its schema declares', () => {
  const schema = properties(EXEC_COMMAND_DEFINITION), desc = EXEC_COMMAND_DEFINITION.function.description
  expect(desc).toContain(String(numberField(schema.timeout_ms, 'default')))
  expect(desc).toContain(String(numberField(schema.max_output_chars, 'default')))
})

test('the highest-cost footgun of each tool is named in its own description', () => {
  for (const [name, needle] of [
    ['exec_command', 'no shell'], ['exec_command', 'exitCode is a normal successful call'],
    ['EnvironmentManager', 'identical to a genuinely unset variable'], ['DateTimeProcessor', 'day/month/year'],
    ['CSVProcessor', 'every cell comes back as a string'], ['TextProcessor', 'never opens a file'],
    ['JSONProcessor', 'does NOT read a file'], ['DataConverter', 'not byte-safe'],
    ['WebScraper', 'no JavaScript ever runs'], ['APIClient', 'only for GET and HEAD'],
    ['RSSReader', 'no autodiscovery'], ['URLAnalyzer', 'NO network request'],
    ['delete_memory', 'wipes it'], ['search_memory', 'not semantic search'],
    ['agent_memory_write', 'never a patch'], ['agent_memory_learn', 'currently ignored'],
    ['LSPTool', 'zero-based'], ['NotebookEditTool', 'converts that cell to code'],
    ['DuckDuckGoSearch', 'NOT general web search'], ['GoogleSearch', 'not a thrown error'],
    ['vision_analyze', 'both or neither is refused'], ['text_to_speech', 'writes no file'],
    ['transcribe_audio', 'no path argument'], ['AppendFile', 'AFTER `lines`, never before'],
    ['ListDir', 'one level only'], ['list_commands', 'does not mean it is still running'],
    ['XlsxReader', 'check `truncated`'], ['PdfWriter', 'only on macOS'], ['TaskStopTool', 'Read the output you still need'],
    ['TaskUpdateTool', 'does not interrupt the current step'], ['CheckAgentMessages', 'DRAINS the mailbox'],
    ['ResetAgent', 're-sends its last input'], ['StatisticalAnalyzer', 'split in HALF'],
    ['MathematicalFunctions', 'RADIANS'], ['Calculator', 'does not round'],
    ['NumberTheory', 'sequence length'], ['UnitConverter', 'cross-category'],
    ['TextEmbedder', 'THIS call'], ['TextSimilarity', 'not meaning'],
    ['TextClassifier', 'REQUIRES `categories`'], ['TextSummarizer', 'cannot paraphrase'],
    ['EntityExtractor', 'false positives'],
  ] as const) expect(describes(name)).toContain(needle)
})
