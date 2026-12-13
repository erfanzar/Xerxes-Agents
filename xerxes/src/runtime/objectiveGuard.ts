// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isRecord, optionalString, stringArray } from '../core/parse.js'
import { isReadOnlyInvocation, isReadOnlyShellCommand } from '../security/shellAnalysis.js'
import { normalizeInteractionMode } from './interactionModes.js'
import { renderIntervention } from './interventions.js'

export { normalizeInteractionMode } from './interactionModes.js'

const DEFAULT_RETRY_LIMIT = 6
const VERIFIED_SUCCESS_MARKERS = ['acceptance criteria pass', 'all acceptance criteria pass', 'objective met', 'verified complete', 'verified completion', 'all tests pass', 'all benchmarks pass', 'all checks pass'] as const
const UNRESOLVED_MARKERS = ['❌', 'not met', 'unmet', 'not yet', 'still fails', 'still failing', 'still fail', 'still loses', 'still losing', 'still lose', 'cannot beat', "can't beat", 'does not pass', 'do not pass', 'failing benchmark', 'failing test', 'remaining failure', 'remaining issue', 'loses by'] as const
const NEGATABLE_UNRESOLVED_MARKERS = new Set(['unmet', 'failing benchmark', 'failing test', 'remaining failure', 'remaining issue'])
const POSITIVE_LOSSES_PATTERN = /\b(?:[1-9]\d*\s+losses|(?:has|with|remaining|still)\s+losses|benchmark\s+losses)\b/u
const NEGATED_PREFIX_PATTERN = /\b(?:0|zero|no|none|without|fixed|resolved)\s+(?:the\s+|all\s+|any\s+|prior\s+|previous\s+)?$/u
const RUNAWAY_FINAL_MARKERS = ['want me to', 'should i', 'would you like', 'do you want me', 'honest final', 'final state', 'where we stand', 'where we are', 'path forward is', 'next step is'] as const
const BLOCKER_MARKERS = ['blocked:', 'concrete blocker', 'externally blocked', 'cannot proceed because'] as const
const BLOCKER_EVIDENCE_MARKERS = ['evidence:', 'command:', 'stderr', 'traceback', 'permission denied', 'not installed', 'missing dependency', 'requires user'] as const
const EXPLICIT_VERIFICATION_TOOL_NAMES = new Set(['bench', 'benchmark', 'benchmark_tool', 'build', 'build_tool', 'compile', 'compile_tool', 'lint', 'lint_tool', 'run_test', 'run_test_tool', 'run_tests', 'run_tests_tool', 'test', 'test_tool', 'typecheck', 'typecheck_tool', 'verification', 'verification_tool', 'verify', 'verify_tool'])
const READ_ONLY_OBJECTIVE_TOOL_NAMES = new Set(['file_outline', 'file_outline_tool', 'glob_tool', 'grep_tool', 'list_dir', 'read_file'])
const MUTATING_TOOL_NAMES = new Set([
  'agent_memory_append', 'agent_memory_journal', 'agent_memory_learn', 'agent_memory_write', 'agent_tool', 'append_file', 'apply_patch', 'apply_patch_tool',
  'copy_file', 'delete_file', 'enter_worktree_tool', 'exit_worktree_tool', 'file_edit_tool', 'find_and_replace', 'generate_image', 'git_add', 'git_apply_patch',
  'handoff_tool', 'move_file', 'notebook_edit_tool', 'remote_trigger_tool', 'reset_agent', 'schedule_cron_tool', 'send_input', 'send_message_tool', 'spawn_agent',
  'spawn_agents', 'task_create_tool', 'task_stop_tool', 'task_update_tool', 'web_click', 'write', 'write_file', 'xlsx_convert', 'xlsx_writer',
])
const VERIFICATION_SCRIPT_NAMES = /^(?:bench(?:mark)?|build|check|compile|lint|test|tests|typecheck|verify)(?::[\w.-]+)?$/
const DIRECT_VERIFICATION_COMMANDS = new Set(['ava', 'biome', 'eslint', 'jest', 'mypy', 'nextest', 'playwright', 'pytest', 'pyright', 'ruff', 'tsc', 'vitest', 'rspec', 'phpunit', 'ctest', 'tox', 'nox'])
const VALUE_TAKING_COMMAND_FLAGS = new Set(['--cwd', '--config', '--filter', '--prefix', '--package', '--manifest-path', '-C', '-p'])
const FAILURE_STATUSES = new Set(['cancelled', 'denied', 'error', 'failed', 'failure'])

export interface ObjectiveGuardDecision { readonly reason: string; readonly reminder: string; readonly shouldContinue: boolean }
export interface ObjectiveToolExecutionEvidence { readonly inputs: Readonly<Record<string, unknown>>; readonly name: string; readonly permitted: boolean; readonly result: string }
export interface ObjectiveGuardEvidence { readonly verificationSignals?: readonly string[]; readonly toolExecutions?: readonly ObjectiveToolExecutionEvidence[] }
export interface ObjectiveGuardRetryOptions { readonly environment?: Readonly<Record<string, string | undefined>> }

const trimmed = (value: unknown): string => optionalString(value) ?? ''
const allowStop = (): ObjectiveGuardDecision => Object.freeze({ shouldContinue: false, reason: '', reminder: '' })
const continueObjective = (reason: string): ObjectiveGuardDecision =>
  Object.freeze({ shouldContinue: true, reason, reminder: renderIntervention({ kind: 'objective-reminder', reason }) })
const normalizedToolName = (name: string): string => name.replace(/([a-z0-9])([A-Z])/g, '$1_$2').replace(/[.\s-]+/g, '_').toLowerCase()
const firstMarker = (text: string, markers: readonly string[]): string => markers.find(m => text.includes(m)) ?? ''

export function objectiveGuardRetryLimit(config: Readonly<Record<string, unknown>>, options: ObjectiveGuardRetryOptions = {}): number {
  const env = options.environment ?? process.env
  const raw = config.objective_guard_max_retries ? config.objective_guard_max_retries : env.XERXES_OBJECTIVE_GUARD_MAX_RETRIES
  const parsed = typeof raw === 'number' && Number.isSafeInteger(raw) ? raw
    : typeof raw === 'string' && /^[-+]?\d+$/.test(raw.trim()) && Number.isSafeInteger(Number(raw)) ? Number(raw) : undefined
  return parsed === undefined ? DEFAULT_RETRY_LIMIT : Math.max(1, parsed)
}

export function inspectObjectiveResponse(
  text: string,
  options: { readonly evidence?: ObjectiveGuardEvidence; readonly mode: unknown; readonly planMode?: boolean },
): ObjectiveGuardDecision {
  if (normalizeInteractionMode(options.mode, options.planMode ?? false) !== 'objective') return allowStop()
  const stripped = text.trim()
  if (!stripped) return continueObjective('empty assistant response')
  const lowered = stripped.toLowerCase(), success = firstMarker(lowered, VERIFIED_SUCCESS_MARKERS), unresolved = findUnresolvedMarker(lowered)
  if (success && !unresolved) {
    return hasCurrentTurnVerification(options.evidence) ? allowStop() : continueObjective(`unsupported success claim \`${success}\` without current-turn verification evidence`)
  }
  const blocker = firstMarker(lowered, BLOCKER_MARKERS)
  if (blocker && firstMarker(lowered, BLOCKER_EVIDENCE_MARKERS)) {
    return (options.evidence?.toolExecutions?.some(e => toolExecutionOutcome(e) === 'failure') ?? false)
      ? allowStop() : continueObjective(`unsupported blocker claim \`${blocker}\` without current-turn runtime failure evidence`)
  }
  const runaway = firstMarker(lowered, RUNAWAY_FINAL_MARKERS)
  return continueObjective(
    unresolved ? `unresolved acceptance marker \`${unresolved}\`` : runaway ? `premature stopping marker \`${runaway}\`` : 'no verified completion or concrete blocker evidence',
  )
}

export const isReadOnlyObjectiveTool = (toolName: string): boolean => READ_ONLY_OBJECTIVE_TOOL_NAMES.has(normalizedToolName(toolName))

function hasCurrentTurnVerification(evidence: ObjectiveGuardEvidence | undefined): boolean {
  if (evidence?.verificationSignals?.some(s => s.trim().length > 0)) return true
  let verified = false
  for (const exec of evidence?.toolExecutions ?? []) {
    const outcome = toolExecutionOutcome(exec)
    if (exec.permitted && isMutatingExecution(exec)) verified = false
    if (outcome === 'success' && isVerificationExecution(exec)) verified = true
  }
  return verified
}

function toolExecutionOutcome(execution: ObjectiveToolExecutionEvidence): 'failure' | 'pending' | 'success' {
  if (!execution.permitted) return 'failure'
  const lowered = execution.result.trim().toLowerCase()
  if (
    lowered.startsWith('tool execution failed:') || lowered.startsWith('cancelled before execution') || lowered.startsWith('denied by permission')
    || /^(?:error|fail(?:ed|ure)?)(?:\b|:)/.test(lowered) || /\b(?:tests?|checks?|verification)\s+fail(?:ed|ure)?\b/.test(lowered)
  ) return 'failure'
  const structured = parsedRecord(execution.result)
  if (!structured) return 'success'
  if (structured.running === true) return 'pending'
  if (
    structured.timedOut === true || structured.timed_out === true || structured.isError === true || structured.is_error === true
    || structured.ok === false || structured.passed === false || structured.success === false || FAILURE_STATUSES.has(trimmed(structured.status).toLowerCase())
  ) return 'failure'
  const exitCode = structured.exitCode ?? structured.exit_code
  return typeof exitCode !== 'number' || exitCode === 0 ? 'success' : 'failure'
}

function isVerificationExecution(execution: ObjectiveToolExecutionEvidence): boolean {
  const name = normalizedToolName(execution.name)
  if (EXPLICIT_VERIFICATION_TOOL_NAMES.has(name)) return true
  if (name === 'exec_command') {
    const cmd = trimmed(execution.inputs.cmd), args = execution.inputs.args
    return !cmd ? false : Array.isArray(args) && args.every((a): a is string => typeof a === 'string') ? isVerificationArgv(cmd, args) : isVerificationShellCommand(cmd)
  }
  if (name === 'bash') return isVerificationShellCommand(trimmed(execution.inputs.command))
  if (name !== 'write_stdin' && name !== 'check_command') return false
  const structured = parsedRecord(execution.result)
  if (!structured || structured.running === true) return false
  const cmd = Array.isArray(structured.command) ? stringArray(structured.command).join(' ') : trimmed(structured.command)
  return (structured.exitCode ?? structured.exit_code) === 0 && isVerificationShellCommand(cmd)
}

function isMutatingExecution(execution: ObjectiveToolExecutionEvidence): boolean {
  const name = normalizedToolName(execution.name), inputs = execution.inputs
  if (READ_ONLY_OBJECTIVE_TOOL_NAMES.has(name)) return false
  if (MUTATING_TOOL_NAMES.has(name) || name === 'write_stdin') return true
  if (name === 'bash') return trimmed(inputs.stdin) !== '' || !isReadOnlyShellCommand(trimmed(inputs.command))
  if (name === 'exec_command') {
    if (trimmed(inputs.stdin) !== '') return true
    const cmd = trimmed(inputs.cmd), args = inputs.args
    if (Array.isArray(args) && args.every((a): a is string => typeof a === 'string')) return !isReadOnlyInvocation(cmd, args)
    return args === undefined ? !isReadOnlyShellCommand(cmd) : true
  }
  if (name === 'pty_write') return trimmed(inputs.chars) !== '' || inputs.interrupt === true
  if (name === 'json_processor') return inputs.operation === 'save'
  if (name === 'csv_processor') return inputs.operation === 'write' || inputs.operation === 'convert'
  if (name === 'skill_manage') return ['create', 'delete', 'edit'].includes(trimmed(inputs.intent))
  return false
}

function isVerificationShellCommand(command: string): boolean {
  if (!command.trim()) return false
  return command.split(/&&|\|\||[;|\n]/).map(s => s.trim()).filter(Boolean).some(segment => {
    const words = segment.match(/(?:[^\s"']+|"[^"]*"|'[^']*')+/g)?.map(unquote) ?? []
    while (words.length > 1 && /^[A-Za-z_][A-Za-z0-9_]*=/.test(words[0] ?? '')) words.shift()
    return words[0] !== undefined && isVerificationArgv(words[0], words.slice(1))
  })
}

function isVerificationArgv(command: string, args: readonly string[]): boolean {
  const exe = command.replaceAll('\\', '/').split('/').at(-1)?.toLowerCase() ?? ''
  if (DIRECT_VERIFICATION_COMMANDS.has(exe)) return true
  const norm = args.map(a => a.trim()).filter(Boolean), first = firstCommandArgument(norm)
  const after = (marker: string): string => { const idx = norm.findIndex(a => a.toLowerCase() === marker); return idx < 0 ? '' : firstCommandArgument(norm.slice(idx + 1)) }
  const hasScript = () => norm.some(a => VERIFICATION_SCRIPT_NAMES.test(a.toLowerCase()))
  switch (exe) {
    case 'git': return first === 'diff' && norm.includes('--check')
    case 'go': return first === 'test' || first === 'vet'
    case 'swift': case 'mix': return first === 'test'
    case 'dotnet': return first === 'build' || first === 'test'
    case 'mvn': case 'mvnw': case 'gradle': case 'gradlew': case 'make': case 'ninja': return hasScript()
    case 'npx': return DIRECT_VERIFICATION_COMMANDS.has(first)
    case 'uv': return first === 'run' && DIRECT_VERIFICATION_COMMANDS.has(after('run'))
    case 'cargo': return ['bench', 'build', 'check', 'clippy', 'test'].includes(firstCommandArgument(norm[0]?.startsWith('+') ? norm.slice(1) : norm))
    case 'bundle': return first === 'exec' && (DIRECT_VERIFICATION_COMMANDS.has(after('exec')) || (after('exec') === 'rake' && hasScript()))
    case 'deno': return ['bench', 'check', 'lint', 'test'].includes(first) || (first === 'task' && VERIFICATION_SCRIPT_NAMES.test(after('task')))
    case 'bun': return first === 'test' || (first === 'x' && DIRECT_VERIFICATION_COMMANDS.has(after('x'))) || (first === 'run' && VERIFICATION_SCRIPT_NAMES.test(after('run')))
    case 'npm': case 'pnpm': case 'yarn': return VERIFICATION_SCRIPT_NAMES.test(first) || (first === 'run' && VERIFICATION_SCRIPT_NAMES.test(after('run')))
    case 'python': case 'python3': { const idx = norm.indexOf('-m'), t = idx >= 0 ? (norm[idx + 1]?.toLowerCase() ?? '') : ''; return t === 'unittest' || DIRECT_VERIFICATION_COMMANDS.has(t) }
    default: return false
  }
}

function firstCommandArgument(args: readonly string[]): string {
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i] ?? ''
    if (VALUE_TAKING_COMMAND_FLAGS.has(arg)) { i += 1; continue }
    if (!arg.startsWith('-')) return arg.toLowerCase()
  }
  return ''
}

const unquote = (v: string): string => v.length >= 2 && ((v[0] === '"' && v.at(-1) === '"') || (v[0] === "'" && v.at(-1) === "'")) ? v.slice(1, -1) : v
function parsedRecord(text: string): Record<string, unknown> | undefined {
  try { const v: unknown = JSON.parse(text); return isRecord(v) ? v : undefined } catch { return undefined }
}

function findUnresolvedMarker(text: string): string {
  for (const marker of UNRESOLVED_MARKERS) {
    for (let from = 0; from < text.length;) {
      const idx = text.indexOf(marker, from)
      if (idx < 0) break
      if (!NEGATABLE_UNRESOLVED_MARKERS.has(marker) || !NEGATED_PREFIX_PATTERN.test(text.slice(Math.max(0, idx - 36), idx))) return marker
      from = idx + marker.length
    }
  }
  return POSITIVE_LOSSES_PATTERN.test(text) ? 'losses' : ''
}
