// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import { modelCard } from '../llms/modelCards.js'
import { scanContextContent } from '../security/promptScanner.js'
import type { JsonSchema, ToolDefinition } from '../types/toolCalls.js'
import { findProjectInstructionFiles, type ProjectInstructionFile } from './bootstrap.js'
import { protectedRunExclusion } from './protectedRun.js'

export const PROMPT_PROFILE_ENV = 'XERXES_PROMPT_PROFILE'
export const LEAN_AUTOMATIC_MAX_CONTEXT = 32_768
export type LeanPromptSetting = 'lean' | 'full'

export const LEAN_CORE_TOOL_NAMES: readonly string[] = Object.freeze([
  'ReadFile', 'GlobTool', 'GrepTool', 'WriteFile', 'FileEditTool', 'exec_command',
  'check_command', 'kill_command', 'CSVProcessor', 'XlsxWriter', 'XlsxReader',
  'XlsxConvert', 'AskUserQuestionTool', 'AskAdvisor',
])
export const LEAN_SWE_TOOL_NAMES: readonly string[] = Object.freeze(['ApplyPatchTool', 'FileOutlineTool'])

const MAX_TOOL_DESCRIPTION_CHARS = 200
const MAX_SCHEMA_DESCRIPTION_CHARS = 80
const MAX_PROJECT_INSTRUCTION_CHARS = 1500
const WEEKDAY_FMT = new Intl.DateTimeFormat('en-US', { weekday: 'long' })

export interface PromptProfileRoute { readonly contextLimit?: number; readonly model?: string }
export interface LeanToolOptions { readonly protected?: boolean; readonly includeSweTools?: boolean; readonly extra?: readonly string[] }
export interface LeanSystemPromptInput {
  readonly cwd: string; readonly model: string; readonly date: string; readonly toolNames: readonly string[]
  readonly projectInstructions?: string | undefined; readonly commandSandbox?: boolean; readonly localOnly?: boolean
}
export interface LeanPromptSize { readonly chars: number; readonly estimatedTokens: number }

function normalizeSetting(value: unknown, field: string): LeanPromptSetting {
  if (typeof value === 'string') {
    const n = value.trim().toLowerCase()
    if (n === 'lean' || n === 'full') return n
  }
  throw new ValidationError(field, "must be 'lean' or 'full'", value)
}

export function automaticPromptProfile(route: PromptProfileRoute): LeanPromptSetting {
  const fromCard = modelCard(route.model).promptProfile
  if (fromCard !== undefined) return fromCard
  return route.contextLimit !== undefined && route.contextLimit > 0 && route.contextLimit <= LEAN_AUTOMATIC_MAX_CONTEXT ? 'lean' : 'full'
}

export function parsePromptProfileConfig(
  runtime: Record<string, unknown>,
  env: Record<string, string | undefined>,
  profilePromptProfile?: LeanPromptSetting,
  route?: PromptProfileRoute,
): LeanPromptSetting {
  if (profilePromptProfile !== undefined) return normalizeSetting(profilePromptProfile, 'prompt_profile')
  const fromEnv = env[PROMPT_PROFILE_ENV]?.trim()
  if (fromEnv) return normalizeSetting(fromEnv, PROMPT_PROFILE_ENV)
  const fromFile = runtime.prompt_profile
  return fromFile === undefined || fromFile === null ? (route ? automaticPromptProfile(route) : 'full') : normalizeSetting(fromFile, 'prompt_profile')
}

export function selectLeanTools<T extends ToolDefinition>(definitions: readonly T[], options: LeanToolOptions = {}): ToolDefinition[] {
  const wanted = new Set<string>([...LEAN_CORE_TOOL_NAMES, ...(options.includeSweTools === true ? LEAN_SWE_TOOL_NAMES : []), ...(options.extra ?? [])])
  const seen = new Set<string>(), selected: ToolDefinition[] = []
  for (const def of definitions) {
    const name = def.function.name
    if (!wanted.has(name) || seen.has(name) || (options.protected === true && protectedRunExclusion(name) !== undefined)) continue
    seen.add(name)
    selected.push({
      ...def,
      function: { ...def.function, description: firstSentence(def.function.description, MAX_TOOL_DESCRIPTION_CHARS), parameters: shrinkSchema(def.function.parameters) },
    })
  }
  return selected
}

export const localDay = (date: Date): string =>
  `${date.getFullYear()}-${String(date.getMonth() + 1).padStart(2, '0')}-${String(date.getDate()).padStart(2, '0')} ${WEEKDAY_FMT.format(date)}`

export function buildLeanSystemPrompt(input: LeanSystemPromptInput): string {
  const has = (name: string) => input.toolNames.includes(name)
  const lines: string[] = [
    "You are Xerxes, an assistant for code and data work on the user's computer.",
    `Model: ${input.model}. Date: ${input.date}. Working directory: ${input.cwd}`,
    '', 'Rules:',
    '- Read a file before you edit it. Make the smallest change that does the task.',
    '- Input files are read-only unless the user asks you to change them. Write results to a new file.',
    '- Do not guess file contents or paths. Use the tools to look.',
    "- Keep names, labels and IDs as the input spells them. To group values that differ only in case or spaces, match on a cleaned key but write the input's own spelling, never the cleaned key.",
    '- Check your result by running a check (a test, a validator, or reading the output back) before you say it is done.',
    '- Never say you checked or validated something you did not run. If you could not check, say so.',
  ]
  if (has('exec_command')) lines.push('- exec_command runs one program without a shell: cmd is the program, args is the list of arguments, and stdin is text for its standard input, such as a script for an interpreter.')
  if (has('exec_command') && input.commandSandbox) {
    lines.push(input.localOnly
      ? '- Commands run in a sandbox with no network, and cannot change files that were in the folder when the task started. Nothing runs outside it in this mode.'
      : '- Commands run in a sandbox with no network, and cannot change files that were in the folder when the task started. To run one outside it, set unsandboxed: true; the user is asked first.')
  }
  if (has('check_command')) lines.push('- A command still running at its timeout keeps running in the background. Read it with check_command and the proc_id it returned.')
  if (has('XlsxWriter')) {
    lines.push(has('XlsxConvert')
      ? '- Write .xlsx with XlsxWriter (WriteFile stores plain text). Python may lack openpyxl: for a script, convert .xlsx to CSV and back with XlsxConvert.'
      : '- Write .xlsx files with XlsxWriter. WriteFile would store plain text, not a workbook.')
  } else if (has('XlsxConvert')) lines.push('- Python may lack openpyxl: for a script, convert .xlsx to CSV and back with XlsxConvert.')
  if (has('FileOutlineTool')) lines.push('- Inspect large files structurally with FileOutlineTool before reading line ranges with ReadFile.')
  if (has('ApplyPatchTool')) lines.push('- Prefer ApplyPatchTool for coordinated multi-hunk or multi-file edits, and FileEditTool for single replacements.')
  if (has('AskUserQuestionTool')) lines.push('- If the request is unclear in a way that changes the result, ask with AskUserQuestionTool.')
  if (has('AskAdvisor')) lines.push('- If you are stuck after a real attempt, call AskAdvisor once with the problem. Do not call it otherwise.')
  const instructions = input.projectInstructions?.trim()
  if (instructions) lines.push('', 'Project instructions:', clipText(instructions, MAX_PROJECT_INSTRUCTION_CHARS))
  return lines.join('\n')
}

export function leanProjectInstructions(files: readonly ProjectInstructionFile[]): string | undefined {
  const parts = files.map(file => ({ file, text: scanContextContent(file.content, `Project ${file.name}: ${file.path}`).trim() })).filter(p => p.text !== '')
  if (!parts.length) return undefined
  const text = parts.map(p => (parts.length > 1 ? `[${p.file.name}]\n${p.text}` : p.text)).join('\n\n')
  if (text.length <= MAX_PROJECT_INSTRUCTION_CHARS) return text
  const pointer = `\n(Cut to fit. Read ${parts.map(p => p.file.path).join(', ')} for the rest.)`
  return clipText(text, Math.max(0, MAX_PROJECT_INSTRUCTION_CHARS - pointer.length)) + pointer
}

export const readLeanProjectInstructions = async (cwd: string): Promise<string | undefined> => leanProjectInstructions(await findProjectInstructionFiles(cwd))

export function leanPromptSize(prompt: string, tools: readonly ToolDefinition[]): LeanPromptSize {
  const chars = prompt.length + JSON.stringify(tools).length
  return { chars, estimatedTokens: Math.ceil(chars / 4) }
}

function shrinkSchema(schema: JsonSchema): JsonSchema {
  const out: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(schema)) {
    if (k === 'additionalProperties' && v === false) continue
    out[k] = k === 'description' && typeof v === 'string'
      ? clipText(v.replace(/\s+/gu, ' ').trim(), MAX_SCHEMA_DESCRIPTION_CHARS)
      : Array.isArray(v) ? v.map(shrinkVal) : isRecord(v) ? shrinkSchema(v) : v
  }
  return out
}
const shrinkVal = (v: unknown): unknown => (Array.isArray(v) ? v.map(shrinkVal) : isRecord(v) ? shrinkSchema(v) : v)

function clipText(text: string, max: number): string {
  if (text.length <= max) return text
  const cut = text.slice(0, max - 1), space = cut.lastIndexOf(' ')
  return `${(space > max * 0.6 ? cut.slice(0, space) : cut).trimEnd()}…`
}

function firstSentence(text: string, max: number): string {
  const flat = text.replace(/\s+/gu, ' ').trim()
  const end = /[.!?](?=\s+[A-Z`"'(\[]|\s*$)/gu
  for (let m = end.exec(flat); m !== null; m = end.exec(flat)) {
    const s = flat.slice(0, m.index + 1)
    if (!/(?:\be\.g|\bi\.e|\bvs)\.$/u.test(s)) return clipText(s, max)
  }
  return clipText(flat, max)
}
