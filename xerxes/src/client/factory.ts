// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { validFactoryHandoff, validFactoryHistory, type FactoryHistory } from './factoryEvidence.js'
import { validFactoryProgress, type FactoryProgress } from './factoryProgress.js'
export { isFactoryStats, isFactoryIssue, type FactoryStats, type FactoryIssue } from './factoryEvidence.js'

export const FACTORY_MAX_CHECKS = 24
export const FACTORY_COMMAND_LENGTH = 2048
export const FACTORY_MAX_EDITS = 40
export const FACTORY_REPLAY_MESSAGE = 'Comparing runner preflight on the original snapshot'
export type FactoryWindow = 'standard' | 'extended' | 'open'
export const FACTORY_WINDOWS = {
  standard: { minutes: 30, calls: 100, repairs: 2 },
  extended: { minutes: 120, calls: 400, repairs: 8 },
} as const

/** Data only. No handles to a workspace, agent or process cross this boundary. */
export interface FactoryCheck { readonly description: string; readonly command: string }
export interface FactoryBrief {
  readonly outcome: string
  readonly scope: string
  readonly constraints: string
  readonly checks: readonly FactoryCheck[]
  /** Existing tests, manifests and runner settings the owner lets this build change. All others stay locked. */
  readonly edits?: readonly string[]
}
export interface FactoryEvidence extends FactoryCheck {
  readonly exitCode: number
  readonly output: string
  /** Why the host counts this as failed when the command's own exit code does not say so. */
  readonly note?: string
}
/** A check's result on the untouched project, before the builder starts. */
export interface FactoryBaseline { readonly command: string; readonly exitCode: number; readonly excerpt: string }
/** Something only the owner can allow. One click continues the same build. */
export type FactoryAsk = { readonly kind: 'localAccess' } | { readonly kind: 'files'; readonly files: readonly string[] } | { readonly kind: 'preview' } | { readonly kind: 'decision' }
export interface FactoryRun extends FactoryHistory {
  readonly id: string
  readonly sessionId: string
  readonly revision: number
  /** Private task label, never a public session title. Absent on older checkpoints. */
  readonly title?: string
  readonly request: string
  readonly model: string
  readonly stage: 'brief' | 'build' | 'verify' | 'review' | 'handoff'
  readonly status: 'queued' | 'running' | 'ready' | 'paused' | 'blocked' | 'stopped' | 'applying' | 'applied'
  readonly message: string
  readonly updatedAt: number
  readonly repairs: number
  readonly window?: FactoryWindow
  /** Paused only because Desktop closed or lost its connection. Desktop resumes it when the thread is open again. */
  readonly interrupted?: true
  readonly continuation?: 'budget' | 'repair' | 'verify' | 'review' | 'plan' | 'build'
  /** Set only while blocked. `continue` with `allow:true` or an answer grants exactly this. */
  readonly ask?: FactoryAsk
  /** The isolated copy no longer fits. `rebuild` starts from the owner's current files and keeps the finished work. */
  readonly stale?: true
  readonly baseline?: readonly FactoryBaseline[]
  /** The builder's own account of its work. A claim to verify, never evidence. */
  readonly summary?: string
  /** What an independent reader still questions about the brief. */
  readonly concerns?: readonly string[]
  /** Answers the owner gave while the build was waiting. */
  readonly decisions?: readonly string[]
  /** Questions from a review that the build settled itself, so the owner can check them before applying. */
  readonly settled?: readonly string[]
  readonly brief?: FactoryBrief
  /** For editing only. Never an approved or executable set of checks. */
  readonly proposal?: FactoryBrief
  /** Zero-based index of a valid but unavailable command in brief.checks. */
  readonly problemCheck?: number
  readonly retryWorker?: 'scout' | 'planner'
  readonly progress?: FactoryProgress
  readonly workspaceId?: string
  readonly reviewId?: string
  readonly destinationState?: string
  /** Empty means the owned checkout was inspected and clean. Absence means unknown. */
  readonly diff?: string
  readonly review?: string
  readonly preview?: { readonly path: string; readonly content: string }
  readonly evidence: readonly FactoryEvidence[]
  readonly activity: readonly string[]
  readonly conversation: readonly { readonly question: string; readonly answer: string }[]
}

export function factoryThreadStatus(run: FactoryRun | null | undefined): 'working' | 'waiting' | 'idle' {
  if (!run || run.status === 'applied' || run.status === 'stopped') return 'idle'
  return run.status === 'running' || run.status === 'queued' || run.status === 'applying' ? 'working' : 'waiting'
}

/** The count spans the whole job. Only a repair carries a failure or review into the writer. */
export function factoryRepairing(run: FactoryRun): boolean {
  return run.stage === 'build' && run.repairs > 0 && (run.review !== undefined || run.evidence.some(check => check.exitCode !== 0))
}

export type FactoryAction =
  | { action: 'start'; brief: FactoryBrief; window?: FactoryWindow; waitingFor?: string; fullReview?: boolean; render?: boolean; localAccess?: boolean }
  | { action: 'replay'; confirm: true }
  | { action: 'continue'; window?: FactoryWindow; allow?: true; text?: string }
  | { action: 'rebuild' }
  | { action: 'inspect' }
  | { action: 'editChecks' }
  | { action: 'pause' | 'resume' | 'stop' }
  | { action: 'revise'; text: string; brief?: FactoryBrief }
  | { action: 'apply'; reviewId: string; destinationState: string }

const record = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v)
const text = (v: unknown, limit: number): v is string => typeof v === 'string' && v.length <= limit && !!v.trim() && !v.includes('\0')
const integer = (v: unknown, min: number): v is number => typeof v === 'number' && Number.isSafeInteger(v) && v >= min
const digest = (v: unknown): v is string => typeof v === 'string' && /^[a-f0-9]{64}$/.test(v)

// Group whole arguments, not shell fragments. No escapes, expansion or concatenation.
function splitCommand(command: string): string[] | undefined {
  if (command.length > FACTORY_COMMAND_LENGTH || !/^[\p{L}\p{M}\p{N}_ ./:'"=-]+$/u.test(command)) return
  const source = command.trim()
  const token = /(--test-name-pattern=|--testNamePattern=)?(?:"([^"]+)"|'([^']+)'|([^ '"]+))(?: +|$)/y
  const args: string[] = []
  while (token.lastIndex < source.length) {
    const match = token.exec(source)
    if (!match) return
    args.push((match[1] ?? '') + (match[2] ?? match[3] ?? match[4]))
  }
  return args
}

// Only relative test paths or simple name filters, never flags, assignments or response files.
function testTarget(arg: string): boolean {
  const path = arg.replace(/^\.\//, '').replace(/\/$/, '')
  return !/^(?:help|info|version|list)$/i.test(arg) && path.split('/').every(part =>
    /^[\p{L}\p{N}_][\p{L}\p{M}\p{N}_ .-]*$/u.test(part) && !part.endsWith(' '))
}

function testOptions(targets: string[], runner: 'bun' | 'vitest' | 'jest' | 'script'): boolean {
  let filtered = false
  for (let i = 0; i < targets.length; i++) {
    const arg = targets[i]!
    if (testTarget(arg)) continue
    if (runner === 'bun' || runner === 'script') {
      if (['--only-failures', '--concurrent', '--dots', '--isolate'].includes(arg) || /^--bail(?:=[1-9]\d{0,4})?$/.test(arg)) continue
      if (arg === '--timeout' || arg.startsWith('--timeout=')) {
        const ms = arg === '--timeout' ? targets[++i] ?? '' : arg.slice('--timeout='.length)
        if (!/^[1-9]\d{0,5}$/.test(ms) || Number(ms) > 120_000) return false
        continue
      }
    }
    if ((runner === 'jest' || runner === 'script') && ['--runInBand', '--ci', '--runTestsByPath', '--verbose'].includes(arg)) continue
    if ((runner === 'vitest' || runner === 'script') && arg === '--no-file-parallelism') continue
    // These are regex options in the underlying runners. Accept literal words only.
    const [option, inline, extra] = arg.split('=')
    const nameOption = arg === '-t' || (option === '--test-name-pattern' && (runner === 'bun' || runner === 'script'))
      || (option === '--testNamePattern' && runner !== 'bun')
    if (filtered || !nameOption || extra !== undefined) return false
    const name = inline ?? targets[++i] ?? ''
    if (!/^[\p{L}\p{N}_][\p{L}\p{M}\p{N}_ :-]*$/u.test(name)) return false
    filtered = true
  }
  return true
}

export type PythonTool = 'pytest' | 'unittest' | 'ruff' | 'mypy'

// Literal values only. A plugin, config override or another root could change what a check proves.
function pythonOptions(tool: PythonTool, args: readonly string[]): boolean {
  const seen = new Set<string>()
  const name = /^[\p{L}\p{N}_][\p{L}\p{M}\p{N}_ ]*$/u
  let rest = args
  if (tool === 'ruff') {
    if (rest[0] !== 'check') return false
    rest = rest.slice(1)
  }
  const discover = tool === 'unittest' && rest[0] === 'discover'
  if (discover) rest = rest.slice(1)
  for (let i = 0; i < rest.length; i++) {
    const arg = rest[i]!
    if (tool === 'pytest' && (['-x', '-q', '-v', '-vv'].includes(arg) || /^--(?:maxfail=[1-9]\d{0,3}|tb=(?:auto|long|short|line|native))$/.test(arg))) continue
    if (tool === 'unittest' && ['-v', '-f', '-b'].includes(arg)) continue
    if ((tool === 'pytest' && (arg === '-k' || arg === '-m')) || (tool === 'unittest' && (arg === '-k' || (discover && (arg === '-s' || arg === '-t'))))) {
      const value = rest[++i] ?? ''
      if (seen.has(arg) || !(arg === '-s' || arg === '-t' ? value === '.' || testTarget(value) : name.test(value))) return false
      seen.add(arg)
      continue
    }
    if (discover) return false
    if (tool !== 'unittest' && arg === '.') continue
    const [path = '', ...members] = tool === 'pytest' ? arg.split('::') : [arg]
    if (!testTarget(path) || !members.every(member => /^\w+$/.test(member)) || (tool === 'unittest' && !/^\w+(?:\.\w+)*$/.test(path) && !path.endsWith('.py'))) return false
  }
  return true
}

/** The Python tool behind `pytest`, `python -m pytest` or `uv run pytest`. The host starts it from the project's environment, never through uv. */
export function pythonCheck(argv: readonly string[]): { readonly tool: PythonTool; readonly args: readonly string[] } | undefined {
  let rest = argv[0] === 'uv' && argv[1] === 'run' ? argv.slice(2) : argv
  const module = (rest[0] === 'python' || rest[0] === 'python3') && rest[1] === '-m'
  if (module) rest = rest.slice(2)
  const [tool, ...args] = rest
  if (tool !== 'pytest' && tool !== 'ruff' && tool !== 'mypy' && !(module && tool === 'unittest')) return
  return pythonOptions(tool, args) ? { tool, args } : undefined
}

const FOLDER_OPTIONS: Readonly<Record<string, string>> = { npm: '--prefix', pnpm: '--dir', yarn: '--cwd' }
/** The part of the project a command names with its tool's own option, and the same command for that folder alone. */
export function checkFolder(argv: readonly string[]): { readonly folder: string; readonly argv: readonly string[] } | undefined {
  const [runner = '', action = '', option, value = '', ...rest] = argv
  const at = (folder: string | undefined, inner: readonly string[]) => folder && testTarget(folder) ? { folder: folder.replace(/^\.\//, '').replace(/\/$/, ''), argv: inner } : undefined
  if (FOLDER_OPTIONS[runner] === action && option) return at(option, [runner, ...argv.slice(3)])
  if (runner === 'bun' && action === 'run' && option === '--cwd') return at(value, [runner, action, ...rest])
  if (runner === 'swift' && option === '--package-path') return at(value, [runner, action, ...rest])
  if (runner === 'cargo' && option === '--manifest-path') return at(/^(.+)\/Cargo\.toml$/.exec(value)?.[1], [runner, action, ...rest])
  return undefined
}

// A check is an argv, never shell text, arbitrary source, or a request to install a runner.
// A project script is still untrusted: the daemon additionally requires the command sandbox.
export function factoryArgv(command: string): string[] | undefined {
  const args = splitCommand(command)
  if (!args?.length) return
  return supportedArgv([...checkFolder(args)?.argv ?? args]) ? args : undefined
}

function supportedArgv(args: string[]): string[] | undefined {
  const [runner, action, ...targets] = args
  if (runner === 'tsc' && action === '--noEmit') {
    if (!targets.length || (targets.length === 2 && targets[0] === '--pretty' && targets[1] === 'false')) return args
    return
  }
  if (runner === 'make' && (action === 'check' || action === 'test') && !targets.length) return args
  if (runner === 'cargo' && (action === 'test' || action === 'check' || action === 'clippy')) {
    if (action === 'clippy' && targets.slice(-3).join(' ') === '-- -D warnings') targets.splice(-3)
    const crate = targets.findIndex(t => t === '-p' || t === '--package')
    if (crate !== -1) {
      if (!/^\w[\w-]*$/.test(targets[crate + 1] ?? '')) return
      targets.splice(crate, 2)
    }
    const rest = targets.filter(t => !['--offline', '--locked', '--quiet', '--release', '--workspace'].includes(t))
    if (action === 'test') {
      if (rest[0] === '--test' && /^\w[\w-]*$/.test(rest[1] ?? '')) rest.splice(0, 2)
      else if (rest[0] === '--lib' || rest[0] === '--tests') rest.shift()
      if (rest.length === 1 && /^\w+(?:::\w+)*$/.test(rest[0]!)) return args
    }
    return !rest.length ? args : undefined
  }
  if (runner === 'swift' && (action === 'build' || action === 'test')) {
    return !targets.length || (action === 'test' && targets.length === 2 && targets[0] === '--filter' && /^\w+(?:[./]\w+)*$/.test(targets[1]!)) ? args : undefined
  }
  if (runner === 'go' && action === 'test') {
    for (let i = 0; i < targets.length; i++) {
      const target = targets[i]!
      if (target === '-run' && /^\w+$/.test(targets[i + 1] ?? '')) { i++; continue }
      if (['-v', '-count=1', '-race', '.', './...'].includes(target)) continue
      if (!testTarget(target.replace(/\/\.\.\.$/, ''))) return
    }
    return args
  }
  if (pythonCheck(args)) return args
  if (runner === 'vitest' && action === 'run') return testOptions(targets, runner) ? args : undefined
  if (runner === 'jest') return testOptions(args.slice(1), runner) ? args : undefined
  if (runner === 'bun' || runner === 'npm' || runner === 'pnpm' || runner === 'yarn') {
    if (action === 'run') {
      const script = targets.shift() ?? ''
      if (!/^(?:test|check|lint|verify|build|typecheck|validate|smoke)[-:\w.]*$/.test(script)) return undefined
      if (!script.startsWith('test')) return targets.length === 0 ? args : undefined
    } else if (action !== 'test') return undefined
    const direct = runner === 'bun' && action === 'test'
    const separator = targets[0] === '--'
    if (separator && targets.length > 1) targets.shift()
    // npm consumes flags itself without a separator. Never expose package manager options.
    if ((runner === 'npm' && !separator) || (direct && separator)) return targets.every(testTarget) ? args : undefined
    return testOptions(targets, direct ? 'bun' : 'script') ? args : undefined
  }
  return undefined
}

// Repository control, credentials and agent instructions. No approval inside a job can unlock them.
const LOCKED = new Set([
  '.git', '.gitmodules', '.gitconfig', '.gitattributes', '.husky', '.hg', '.svn', '.github',
  '.xerxes', '.agents', 'agents.md', '.claude', 'claude.md', '.codex', '.cursor', '.mcp.json',
  '.vscode', '.idea', '.npmrc', '.yarnrc', '.yarnrc.yml', '.pypirc', '.netrc', 'node_modules', '.venv', 'venv',
])
export const factoryPathKey = (part: string): string => part.normalize('NFKC').toLowerCase().replace(/[. ]+$/, '')
export function isFactoryLocked(part: string): boolean {
  const key = factoryPathKey(part)
  return LOCKED.has(key) || key === '.env' || key.startsWith('.env.')
}
/** One exact file inside the project. No folders, patterns, aliases or locked names. */
export function isFactoryEdit(path: unknown): path is string {
  return text(path, 1024) && path === path.trim() && !/[\\:*?<>|]/.test(path) && !/[\p{Cc}\p{Cf}]/u.test(path)
    && path.split('/').every(part => part && part !== '.' && part !== '..' && factoryPathKey(part) && !isFactoryLocked(part))
}

export interface FactoryBriefProblem {
  field: 'outcome' | 'scope' | 'constraints' | 'description' | 'command' | 'add' | 'remove' | 'edits'
  index?: number
  message: string
}

/** One validation pass for the wire parser, planner diagnostics and editor focus. */
export function validateFactoryBrief(value: unknown): { brief: FactoryBrief; problem?: never } | { problem: FactoryBriefProblem; brief?: never } {
  if (!record(value) || !text(value.outcome, 4000)) return { problem: { field: 'outcome', message: 'Fill in the outcome using up to 4000 characters' } }
  if (!text(value.scope, 4000)) return { problem: { field: 'scope', message: 'Fill in the scope using up to 4000 characters' } }
  const { constraints = '' } = value
  if (typeof constraints !== 'string' || constraints.length > 4000 || constraints.includes('\0')) {
    return { problem: { field: 'constraints', message: 'Use plain text up to 4000 characters for constraints or leave them empty' } }
  }
  if (!Array.isArray(value.checks) || !value.checks.length) return { problem: { field: 'add', message: 'Add at least one supported check' } }
  if (value.checks.length > FACTORY_MAX_CHECKS) {
    return { problem: { field: 'remove', index: value.checks.length - 1, message: `Keep at most ${FACTORY_MAX_CHECKS} checks` } }
  }
  const checks: FactoryCheck[] = [], seen = new Set<string>()
  for (const [index, item] of value.checks.entries()) {
    if (!record(item) || !text(item.description, 600)) {
      return { problem: { field: 'description', index, message: `Describe check ${index + 1} using up to 600 characters` } }
    }
    if (typeof item.command !== 'string' || !item.command.trim()) {
      return { problem: { field: 'command', index, message: `Enter a command for check ${index + 1}` } }
    }
    if (item.command.length > FACTORY_COMMAND_LENGTH) {
      return { problem: { field: 'command', index, message: `Shorten the command for check ${index + 1} to ${FACTORY_COMMAND_LENGTH} characters` } }
    }
    const argv = factoryArgv(item.command)
    if (!argv) return { problem: { field: 'command', index, message: `Use a supported command for check ${index + 1}, such as bun test or bun run check` } }
    const key = JSON.stringify(argv)
    if (seen.has(key)) return { problem: { field: 'command', index, message: `Check ${index + 1} repeats an earlier command` } }
    seen.add(key)
    checks.push({ description: item.description.trim(), command: item.command })
  }
  const { edits = [] } = value
  if (!Array.isArray(edits) || edits.length > FACTORY_MAX_EDITS) {
    return { problem: { field: 'edits', message: `List at most ${FACTORY_MAX_EDITS} files the build may change` } }
  }
  const refused = edits.find(path => !isFactoryEdit(path))
  if (refused !== undefined) {
    const shown = typeof refused === 'string' ? refused.replace(/\p{Cc}/gu, '').slice(0, 80) : ''
    return { problem: { field: 'edits', message: shown ? `“${shown}” cannot be unlocked. Use the path of one file in this project` : 'Use the path of one file in this project' } }
  }
  const unlocked = [...new Set<string>(edits)]
  return { brief: { outcome: value.outcome.trim(), scope: value.scope.trim(), constraints: constraints.trim(), checks, ...(unlocked.length ? { edits: unlocked } : {}) } }
}

export function parseFactoryBrief(value: unknown): FactoryBrief | undefined {
  return validateFactoryBrief(value).brief
}

/** Drafts allow blanks and invalid commands, but not hidden controls or arbitrary model data. */
export function factoryProposalText(value: unknown, limit: number): value is string {
  return typeof value === 'string' && value.length <= limit && !/[\p{Cc}\p{Cf}\p{Cs}]/u.test(value.replace(/[\n\r\t]/g, ''))
}

function proposalRecord(value: unknown, fields: readonly string[], optional?: string): value is Record<string, unknown> {
  return record(value) && fields.every(field => Object.hasOwn(value, field))
    && Object.keys(value).length === fields.length + (optional !== undefined && Object.hasOwn(value, optional) ? 1 : 0)
}

export function isFactoryProposal(value: unknown): value is FactoryBrief {
  if (!proposalRecord(value, ['outcome', 'scope', 'constraints', 'checks'], 'edits')
    || (value.edits !== undefined && !(Array.isArray(value.edits) && value.edits.length <= FACTORY_MAX_EDITS && value.edits.every(isFactoryEdit))) || !factoryProposalText(value.outcome, 4000)
    || !factoryProposalText(value.scope, 4000) || !factoryProposalText(value.constraints, 4000)
    || !Array.isArray(value.checks) || value.checks.length > FACTORY_MAX_CHECKS) return false
  let meaningful = !!(value.outcome.trim() || value.scope.trim())
  for (const check of value.checks) {
    if (!proposalRecord(check, ['description', 'command']) || !factoryProposalText(check.description, 600)
      || !factoryProposalText(check.command, FACTORY_COMMAND_LENGTH)) return false
    meaningful ||= !!(check.description.trim() || check.command.trim())
  }
  return meaningful && !parseFactoryBrief(value)
}

export function isFactoryTitle(value: unknown): value is string {
  return text(value, 60) && value === value.trim() && /[\p{L}\p{N}]/u.test(value.replaceAll('[redacted]', ''))
    && !/[\p{Cc}\p{Cf}\p{Cs}\p{Zl}\p{Zp}<>`]|\]\(|\*\*|:\/\//u.test(value)
}

const strings = (v: unknown, count: number, size: number): boolean => v === undefined || (Array.isArray(v) && v.length <= count && v.every(s => text(s, size)))
function isFactoryAsk(v: unknown): v is FactoryAsk {
  return record(v) && (((v.kind === 'localAccess' || v.kind === 'preview' || v.kind === 'decision') && Object.keys(v).length === 1)
    || (v.kind === 'files' && Array.isArray(v.files) && v.files.length > 0 && v.files.length <= FACTORY_MAX_EDITS && v.files.every(isFactoryEdit)))
}

function isRunState(v: unknown): v is Omit<FactoryRun, 'brief'> {
  if (!record(v) || !text(v.id, 128) || !text(v.sessionId, 256) || !integer(v.revision, 1) || !text(v.request, 16_000)
    || (v.title !== undefined && !isFactoryTitle(v.title))
    || !text(v.model, 512) || !text(v.message, 1600) || !integer(v.updatedAt, 0) || !integer(v.repairs, 0)
    || (v.window !== undefined && v.window !== 'standard' && v.window !== 'extended' && v.window !== 'open')
    || (v.problemCheck !== undefined && (v.stage !== 'brief' || !integer(v.problemCheck, 0)))
    || (v.retryWorker !== undefined && (v.stage !== 'brief' || (v.retryWorker !== 'scout' && v.retryWorker !== 'planner')))
    || (v.proposal !== undefined && (v.stage !== 'brief' || !isFactoryProposal(v.proposal)))
    || (v.progress !== undefined && !validFactoryProgress(v.progress))
    || (v.interrupted !== undefined && (v.interrupted !== true || v.status !== 'paused'))
    || (v.continuation !== undefined && ((v.status !== 'blocked' && v.status !== 'running') || v.stage === 'handoff'
      || typeof v.continuation !== 'string' || !['budget', 'repair', 'verify', 'review', 'plan', 'build'].includes(v.continuation)))
    || (v.ask !== undefined && (v.status !== 'blocked' || v.continuation === undefined || !isFactoryAsk(v.ask)))
    || (v.stale !== undefined && (v.stale !== true || v.status !== 'blocked'))
    || (v.summary !== undefined && !text(v.summary, 4000))
    || !strings(v.concerns, 12, 1000) || !strings(v.decisions, 12, 4000) || !strings(v.settled, 3, 2000)
    || (v.baseline !== undefined && !(Array.isArray(v.baseline) && v.baseline.length <= FACTORY_MAX_CHECKS && v.baseline.every(item => record(item)
      && text(item.command, FACTORY_COMMAND_LENGTH) && integer(item.exitCode, 0) && typeof item.excerpt === 'string' && item.excerpt.length <= 2000)))
    || typeof v.stage !== 'string' || !['brief', 'build', 'verify', 'review', 'handoff'].includes(v.stage)
    || typeof v.status !== 'string' || !['queued', 'running', 'ready', 'paused', 'blocked', 'stopped', 'applying', 'applied'].includes(v.status)
    || !validFactoryHistory(v)
    || !Array.isArray(v.activity) || v.activity.length > 64 || !v.activity.every(item => text(item, 1600))
    || !Array.isArray(v.conversation) || v.conversation.length > 20 || !v.conversation.every(item => record(item) && text(item.question, 4000) && text(item.answer, 8000))
    || !Array.isArray(v.evidence) || v.evidence.length > FACTORY_MAX_CHECKS || !v.evidence.every(item => record(item) && text(item.command, FACTORY_COMMAND_LENGTH) && text(item.description, 600)
      && integer(item.exitCode, 0) && typeof item.output === 'string' && item.output.length <= 12_000
      && (item.note === undefined || (item.exitCode !== 0 && text(item.note, 400))))) return false
  if ((v.workspaceId !== undefined && !text(v.workspaceId, 128))
    || (v.reviewId !== undefined && !digest(v.reviewId)) || (v.destinationState !== undefined && !digest(v.destinationState))
    || (v.diff !== undefined && !(v.diff === '' && v.workspaceId) && !text(v.diff, 1_048_576)) || (v.review !== undefined && !text(v.review, 8000))
    || (v.preview !== undefined && !(record(v.preview) && text(v.preview.path, 1024) && text(v.preview.content, 100_000)))) return false
  return true
}

export function parseFactoryRun(value: unknown): FactoryRun | undefined {
  if (!record(value)) return
  const { brief: input, ...state } = value
  if (!isRunState(state)) return
  const brief = parseFactoryBrief(input)
  if (input !== undefined && (!brief || state.proposal)) return
  if (state.problemCheck !== undefined && (!brief || state.problemCheck >= brief.checks.length)) return
  const pair = state.comparison
  if (pair && (!state.base || !state.workspaceId || state.replayUnavailable || pair.version !== state.workflow?.version
    || pair.caseCount !== state.cases?.length || pair.checkCount !== brief?.checks.length)) return
  if (state.status === 'ready' && state.stage === 'brief') {
    if (brief) return { ...state, brief }
    const { cases } = state
    if (!state.proposal || cases?.length !== 2 || !cases[0] || !cases[1] || cases[0].kind === cases[1].kind
      || cases[0].description.trim() === cases[1].description.trim()) return
    return state
  }
  if (state.status === 'ready' || state.status === 'applying' || state.status === 'applied') {
    const { evidence } = state
    if (state.stage !== 'handoff' || !state.workspaceId || !state.reviewId || !state.destinationState || !state.diff || !state.review || !brief || !validFactoryHandoff(state)
      || evidence.length !== brief.checks.length || !brief.checks.every((c, i) => evidence[i]?.exitCode === 0 && evidence[i]?.command === c.command && evidence[i]?.description === c.description)) return
  }
  return brief ? { ...state, brief } : state
}
