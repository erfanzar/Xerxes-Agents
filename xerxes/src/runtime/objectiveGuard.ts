// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { dirname, isAbsolute, join, resolve } from 'node:path'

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

/** Shell-executor tool names used in this repo (normalized): exec_command plus the bash/shell aliases and PTY tools. */
const SHELL_EXECUTOR_TOOL_NAMES = new Set(['exec_command', 'bash', 'shell', 'execute_shell', 'run_command', 'pty_open', 'pty_write'])
/** Shell tools that take a single `command` string, judged like `bash`. */
const COMMAND_STRING_SHELL_TOOLS = new Set(['bash', 'shell', 'execute_shell', 'run_command'])

/** True for any tool that runs shell commands (exec_command, Bash, ExecuteShell, shell, run_command, pty_open, pty_write). */
export const isShellExecutorTool = (toolName: string): boolean => SHELL_EXECUTOR_TOOL_NAMES.has(normalizedToolName(toolName))

export const isCodeEditTool = (name: string): boolean => CODE_EDIT_TOOL_NAMES.has(normalizedToolName(name))

const CODE_EDIT_TOOL_NAMES = new Set([
  'append_file', 'apply_patch', 'apply_patch_tool', 'edit', 'edit_file', 'file_edit_tool', 'find_and_replace', 'multi_edit',
  'notebook_edit_tool', 'str_replace', 'write', 'write_file',
])
const EDIT_PATH_KEYS = ['file_path', 'path', 'notebook_path', 'filePath', 'filename'] as const
const DOC_EXTENSIONS = /\.(?:md|markdown|mdx|txt|text|rst|adoc|asciidoc|org|rtf)$/i
/** Something a person asked to have made, unless it sits in a code project, where it is a template or test data. */
const PAGE_EXTENSIONS = /\.(?:csv|tsv|html?|svg)$/i
const PROJECT_FILES = ['.git', 'package.json', 'tsconfig.json', 'deno.json', 'pyproject.toml', 'setup.py', 'requirements.txt', 'manage.py', 'Cargo.toml', 'go.mod', 'Gemfile', 'composer.json', 'pom.xml', 'build.gradle', 'build.gradle.kts', 'CMakeLists.txt', 'Makefile'] as const
/** Programs that run the file they are given first. What else a command does with a file does not check it. */
const SCRIPT_RUNNERS = /^(?:python[\d.]*|node|bun|deno|tsx|uv|ruby|perl|php|lua|rscript|swift|osascript|bash|sh|zsh)$/i
const SHELLS = /^(?:bash|sh|zsh)$/i
const PATCH_PATH_LINE = /^(?:\*\*\* (?:Update|Add|Delete) File: |\*\*\* Move to: |\+\+\+ (?:b\/)?)(.+)$/

/**
 * Verify-on-stop: the code files successfully edited this turn after the last verification command
 * (test, build, typecheck, lint) ran. Empty when nothing needs checking, including docs-only edits and
 * a script that was run and succeeded, such as one that builds a slide deck.
 * Unknown edit targets count as code so a patch whose paths cannot be read still asks for a check.
 */
export interface UnverifiedEditOptions {
  /** Workspace root used to resolve relative edited paths for the on-disk check. */
  readonly root?: string
  /** On-disk existence check; an edited file that no longer exists (a deleted scratch file) needs no verification. */
  readonly exists?: (absolutePath: string) => boolean
}

export function unverifiedCodeEdits(executions: readonly ObjectiveToolExecutionEvidence[], options: UnverifiedEditOptions = {}): readonly string[] {
  let edited: string[] = []
  let unknownEdit = false
  for (const exec of executions) {
    if (!exec.permitted) continue
    const outcome = toolExecutionOutcome(exec)
    if (CODE_EDIT_TOOL_NAMES.has(normalizedToolName(exec.name))) {
      if (outcome !== 'success') continue
      const paths = editedPaths(exec.inputs)
      if (!paths.length) unknownEdit = true
      for (const path of paths) if (!edited.includes(path)) edited.push(path)
      continue
    }
    // A verification command that ran (pass or fail) answers every edit before it.
    if (outcome !== 'pending' && isVerificationAttempt(exec)) { edited = []; unknownEdit = false; continue }
    // A path the model removed afterwards (rm, git rm, mv source, delete_file, move_file) is not unverified code.
    if (outcome === 'success') {
      const removed = new Set(removedPaths(exec).map(normalizeEditPath))
      if (removed.size) edited = edited.filter(p => !removed.has(normalizeEditPath(p)))
      const ran = new Set(ranScripts(exec, options.root))
      if (ran.size) edited = edited.filter(p => !ran.has(editedFile(p, options)))
    }
  }
  const remaining = edited.filter(p => stillExists(p, options))
  const isDoc = (p: string): boolean => DOC_EXTENSIONS.test(p) || (PAGE_EXTENSIONS.test(p) && !inCodeProject(p, options))
  const code = remaining.filter(p => !isDoc(p))
  if (code.length) return code.concat(remaining.filter(isDoc))
  return unknownEdit ? ['(unknown path)'] : []
}

const normalizeEditPath = (p: string): string => p.trim().replace(/^\.\//, '')

function stillExists(path: string, options: UnverifiedEditOptions): boolean {
  if (!options.exists) return true
  const p = path.trim()
  const absolute = p.startsWith('/') ? p : options.root ? `${options.root.replace(/\/+$/, '')}/${normalizeEditPath(p)}` : undefined
  // Without a root a relative path cannot be checked: keep it, so a real edit is never silently skipped.
  return absolute === undefined ? true : options.exists(absolute)
}

/** The folder's own project files, or those of a folder above it: then a page in it belongs to the code. */
function inCodeProject(path: string, options: UnverifiedEditOptions): boolean {
  if (!options.exists || (!options.root && !isAbsolute(path))) return true
  for (let dir = dirname(resolve(options.root ?? '/', path)); ; dir = dirname(dir)) {
    if (PROJECT_FILES.some(name => options.exists!(join(dir, name)))) return true
    if (dir === dirname(dir)) return false
  }
}

/** True when a folder is, or sits in, a code project, where pages, tables and pictures are source and not finished work. */
export const isCodeProjectFolder = (folder: string): boolean => inCodeProject(join(folder, '_'), { exists: existsSync })

const editedFile = (path: string, options: UnverifiedEditOptions): string => resolve(options.root ?? '/', path.trim())

/** Words and operators of a shell line. A quoted word keeps its spaces; an operator is marked. */
const shellWords = (line: string): { readonly text: string; readonly op: boolean }[] =>
  [...line.matchAll(/"([^"]*)"|'([^']*)'|(\d*>&\d|&>)|(&&|\|\||[;|&\n])|([^\s"';|&]+)/g)].map(m => ({ text: m[1] ?? m[2] ?? m[3] ?? m[4] ?? m[5] ?? '', op: m[4] !== undefined }))

/**
 * The scripts a successful shell command ran, in full. Only a script the interpreter was given as its
 * first argument, or one started by its own path, and only where its failure would have failed the command.
 */
function ranScripts(exec: ObjectiveToolExecutionEvidence, root: string | undefined): string[] {
  if (!isShellExecutorTool(exec.name)) return []
  const args = Array.isArray(exec.inputs.args) && exec.inputs.args.every((a): a is string => typeof a === 'string') ? exec.inputs.args : []
  const start = resolve(root ?? '/', trimmed(exec.inputs.workdir) || trimmed(exec.inputs.cwd) || '.')
  const words = [...shellWords(trimmed(exec.inputs.cmd) || trimmed(exec.inputs.command)), ...args.map(text => ({ text, op: false }))]
  return scriptsIn(words, start)
}

function scriptsIn(words: readonly { readonly text: string; readonly op: boolean }[], start: string): string[] {
  const out: string[] = []
  // Unknown once a command goes somewhere that cannot be read off the line.
  let cwd: string | undefined = start, at = 0
  while (at < words.length) {
    let end = at
    while (end < words.length && !words[end]!.op) end++
    const [program = '', ...given] = words.slice(at, end).map(w => w.text), next = words[end]?.text
    at = end + 1
    if (program === 'cd') { cwd = cwd !== undefined && given.length === 1 && !/^[-~]|[$`*]/.test(given[0]!) ? resolve(cwd, given[0]!) : undefined; continue }
    if (next !== undefined && next !== '&&') continue
    const name = program.split('/').at(-1) ?? ''
    if (SHELLS.test(name) && /^-l?c$/.test(given[0] ?? '') && given.length === 2) { if (cwd !== undefined) out.push(...scriptsIn(shellWords(given[1]!), cwd)); continue }
    const rest = /^(?:bun|deno|uv)$/i.test(name) && given[0] === 'run' ? given.slice(1) : given
    const script = SCRIPT_RUNNERS.test(name) ? rest[0] : program.includes('/') ? program : undefined
    if (script && cwd !== undefined && /\.\w+$/.test(script) && !/^[-~]|[$`*]/.test(script)) out.push(resolve(cwd, script))
  }
  return out
}

function removedPaths(exec: ObjectiveToolExecutionEvidence): string[] {
  const name = normalizedToolName(exec.name), inputs = exec.inputs
  if (name === 'delete_file') return [trimmed(inputs.path) || trimmed(inputs.file_path)].filter(Boolean)
  if (name === 'move_file') return [trimmed(inputs.source)].filter(Boolean)
  if (name !== 'exec_command') return []
  const cmd = trimmed(inputs.cmd)
  const args = Array.isArray(inputs.args) && inputs.args.every((a): a is string => typeof a === 'string') ? inputs.args : []
  const argv = [...cmd.split(/\s+/).filter(Boolean), ...args]
  const exe = argv[0]?.split('/').at(-1) ?? ''
  const operands = (from: number): string[] => argv.slice(from).filter(a => !a.startsWith('-'))
  if (exe === 'rm' || exe === 'unlink') return operands(1)
  if (exe === 'git' && argv[1] === 'rm') return operands(2)
  if (exe === 'mv') return operands(1).slice(0, -1)
  return []
}

/**
 * A check run through another shell tool: `command` on ExecuteShell/shell/run_command, `pty_open` command
 * or `pty_write` chars. Counted only for verify-on-stop, never as objective evidence.
 */
function isPtyVerification(exec: ObjectiveToolExecutionEvidence): boolean {
  const name = normalizedToolName(exec.name)
  if (name === 'pty_write') return isVerificationShellCommand(trimmed(exec.inputs.chars))
  if (name === 'pty_open' || COMMAND_STRING_SHELL_TOOLS.has(name)) return isVerificationShellCommand(trimmed(exec.inputs.command) || trimmed(exec.inputs.cmd))
  return false
}

export function editedPaths(inputs: Readonly<Record<string, unknown>>): string[] {
  const out: string[] = []
  for (const key of EDIT_PATH_KEYS) { const v = trimmed(inputs[key]); if (v) out.push(v) }
  if (out.length) return out
  for (const key of ['patch', 'patch_content', 'input', 'diff'] as const) {
    const text = inputs[key]
    if (typeof text !== 'string') continue
    for (const line of text.split('\n')) {
      const m = PATCH_PATH_LINE.exec(line.trim())
      const p = m?.[1]?.trim()
      if (p && p !== '/dev/null' && !out.includes(p)) out.push(p)
    }
  }
  const edits = inputs.edits
  if (Array.isArray(edits)) for (const e of edits) if (isRecord(e)) { const v = trimmed(e.file_path) || trimmed(e.path); if (v && !out.includes(v)) out.push(v) }
  return out
}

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

export function toolExecutionOutcome(execution: ObjectiveToolExecutionEvidence): 'failure' | 'pending' | 'success' {
  if (!execution.permitted) return 'failure'
  const structured = parsedRecord(execution.result)
  if (!structured) {
    const lowered = execution.result.trim().toLowerCase()
    if (
      lowered.startsWith('tool execution failed:') || lowered.startsWith('cancelled before execution') || lowered.startsWith('denied by permission') || lowered.startsWith('not run.')
      || /^(?:error|fail(?:ed|ure)?)(?:\b|:)/.test(lowered) || /\b(?:tests?|checks?|verification)\s+fail(?:ed|ure)?\b/.test(lowered)
    ) return 'failure'
    return 'success'
  }
  if (structured.running === true || structured.backgrounded === true) return 'pending'
  if (
    structured.timedOut === true || structured.timed_out === true || structured.isError === true || structured.is_error === true
    || structured.ok === false || structured.passed === false || structured.success === false || FAILURE_STATUSES.has(trimmed(structured.status).toLowerCase())
  ) return 'failure'
  const exitCode = structured.exitCode ?? structured.exit_code
  if (structured.exitCode === null || structured.exit_code === null) return 'pending'
  return exitCode === undefined || exitCode === 0 ? 'success' : 'failure'
}

/** Attempts include unsuccessful polls and PTY input. Neither by itself proves objective completion. */
export function isVerificationAttempt(exec: ObjectiveToolExecutionEvidence): boolean {
  return isVerificationExecution(exec, true) || isPtyVerification(exec)
}

function isVerificationExecution(execution: ObjectiveToolExecutionEvidence, attempt = false): boolean {
  const name = normalizedToolName(execution.name)
  if (EXPLICIT_VERIFICATION_TOOL_NAMES.has(name)) return true
  if (name === 'exec_command') {
    const cmd = trimmed(execution.inputs.cmd), args = execution.inputs.args
    return !cmd ? false : Array.isArray(args) && args.every((a): a is string => typeof a === 'string') ? isVerificationArgv(cmd, args) : isVerificationShellCommand(cmd)
  }
  if (name === 'bash') return isVerificationShellCommand(trimmed(execution.inputs.command))
  if (name !== 'write_stdin' && name !== 'check_command') return false
  const structured = parsedRecord(execution.result)
  if (!structured) return false
  const cmd = Array.isArray(structured.command) ? stringArray(structured.command).join(' ') : trimmed(structured.command)
  return (attempt || (structured.running !== true && (structured.exitCode ?? structured.exit_code) === 0)) && isVerificationShellCommand(cmd)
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

/** Strip only a single literal env wrapper. No options, expansion, nested wrappers or shell parsing. */
export function verificationProgram(argv: readonly string[]): readonly string[] {
  if (argv[0] !== '/usr/bin/env' && argv[0] !== 'env') return argv
  let i = 1
  while (/^[A-Za-z_][A-Za-z0-9_]*=[\w./:+,-]*$/.test(argv[i] ?? '')) i++
  return argv.slice(i)
}

function isVerificationArgv(command: string, args: readonly string[]): boolean {
  if (command === '/usr/bin/env' || command === 'env') {
    const [program, ...rest] = verificationProgram([command, ...args])
    if (!program) return false
    command = program
    args = rest
  }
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
export function parsedRecord(text: string): Record<string, unknown> | undefined {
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
