// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync, readFileSync, statSync } from 'node:fs'
import { basename, dirname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { expandHome, isMissingFileError } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import { errorMessage, isRecord } from '../core/parse.js'
import type { PermissionDecision, PermissionDisposition } from '../streaming/permissions.js'
import { inspectPatchTargets } from '../tools/applyPatchTool.js'
import { documentImagePaths } from '../tools/pdfHtml.js'
import type { JsonObject, ToolCall } from '../types/toolCalls.js'
import { LENT_FILE_READERS } from './hiddenFolders.js'
import { canonicalPath, commandWords, CONTENT_SEARCH_TOOLS, DIRECTORY_LIST_TOOLS, fold, insideKey, isAncestorOrEqual, isPathLike, literalPrefix, NAME_GLOB_TOOLS, PATH_KEYS, pathKey, shellInput, shellTokens, toPosix, WRITE_TOOLS, type ShellInput } from './boundaryPaths.js'
import { DataBoundaryError, type DataBoundaryErrorCode, type DataBoundaryMode, type DataTrust, type OutboundApproval, type OutboundGate, type OutboundRequestSummary, type OutboundVerdict } from './boundaryTypes.js'
import { folderShieldReady } from './commandSandbox.js'
import type { DisclosureLog } from './disclosureLog.js'
import { SensitiveAccess, sensitiveRefusal, type SensitiveAsk, type SensitiveAudience } from './sensitiveAccess.js'
import { maskSensitiveNumbers } from './sensitiveText.js'
import { analyzeShellCommand, isReadOnlyInvocation } from './shellAnalysis.js'

export { canonicalPath } from './boundaryPaths.js'

export const DATA_POLICY_FILE = '.xerxes/data-policy.yaml'
export const DEFAULT_BOUNDARY_AGENT = 'default'
export const SUMMARY_MAX_BYTES_DEFAULT = 8000
/**
 * What Hybrid led from the cloud writes: the lead works on files itself, and only `private_folders` stay
 * with the local model. Commands run under the chat's own permission mode with those folders hidden from them.
 */
export const HYBRID_BOUNDARY: Readonly<Record<string, unknown>> = Object.freeze({ commands: 'hide', cloud_results: 'summary', approve_outbound: 'off' })
/** Hybrid with every file private: the cloud lead reads and writes no file here. */
export const ALL_FILES_BOUNDARY: Readonly<Record<string, unknown>> = Object.freeze({ private_paths: ['**'], cloud_results: 'summary', approve_outbound: 'off' })
/**
 * Beside either, unless the settings file says otherwise: local agents work in the person's own folder, as
 * they do in Local, and one reply carries about a page of text.
 */
export const HYBRID_BOUNDARY_DEFAULTS: Readonly<Record<string, unknown>> = Object.freeze({ read_only_inputs: false, output_dir: '.', summary_max_bytes: 3000 })
/** Replies of one local agent that a cloud model may get in all, as a multiple of what one reply may carry. */
const SUMMARY_REPLIES_PER_AGENT = 3

const MODES: readonly DataBoundaryMode[] = ['off', 'private', 'hybrid', 'cloud']
const APPROVALS: readonly OutboundApproval[] = ['off', 'first', 'every']
const BOUNDARY_KEYS = new Set(['approve_outbound', 'read_only_inputs', 'private_paths', 'output_dir', 'cloud_results', 'summary_max_bytes', 'commands'])
const SENSITIVE_FILES: readonly SensitiveFiles[] = ['ask', 'allow']
const CLOUD_RESULTS: readonly CloudResults[] = ['withhold', 'summary']
const COMMAND_RULES: readonly CommandRule[] = ['ask', 'hide']
const PROJECT_POLICY_KEYS = new Set(['private_paths', 'read_only_inputs'])
const MAX_PRIVATE_PATHS = 256, MAX_PATTERN_LENGTH = 1024, MAX_POLICY_BYTES = 64 * 1024

export type CloudResults = 'withhold' | 'summary'
/**
 * `ask`: a command that is not plainly read-only asks first. `hide`: a command runs under the chat's own
 * permission mode with the private folders hidden from it; where they cannot be hidden, it asks first too.
 */
export type CommandRule = 'ask' | 'hide'
/** `runtime.sensitive_files`: whether Hybrid's cloud lead asks before it reads a file that looks sensitive (the default). */
export type SensitiveFiles = 'ask' | 'allow'
export interface DataBoundaryConfig {
  readonly mode: DataBoundaryMode; readonly approveOutbound: OutboundApproval; readonly readOnlyInputs: boolean
  readonly privatePaths: readonly string[]; readonly outputDir: string; readonly cloudResults: CloudResults; readonly summaryMaxBytes: number
  /** Folders the person keeps private, by their full path; they hold in every mode that has a cloud model. */
  readonly privateFolders: readonly string[]; readonly commands: CommandRule
  /** The cloud model opens files itself, and asks the person first about those that look sensitive. */
  readonly askSensitive: boolean
}
export interface DataBoundaryProject { readonly root: string; readonly readFile?: (path: string) => string | undefined }
export interface BoundaryTaintStore { mark(agentId: string, reason: string): void; isTainted(agentId: string): boolean }
export interface BoundaryToolVerdict { readonly disposition: Exclude<PermissionDisposition, 'allow'>; readonly reason: string; readonly code?: DataBoundaryErrorCode }
export interface BoundaryToolContext {
  readonly agentId?: string; readonly trust: DataTrust
  /** Commands of a cloud agent really run with the private folders hidden (`folderShield`). */
  readonly shielded?: boolean
  /** The chat this is for, whose answers about sensitive files hold for its agents too; the agent itself when not given. */
  readonly chat?: string
  /** Where the agent works when that is a copy of the workspace. */
  readonly workdir?: string
  /** Who hears a question about a sensitive file: nobody unless said otherwise, and then it is refused. */
  readonly audience?: SensitiveAudience
}
export interface SubagentResultContext { readonly childAgentId: string; readonly childTrust: DataTrust; readonly parentTrust: DataTrust; readonly parentAgentId?: string; readonly childAliases?: readonly string[] }
export interface TierSelectionContext { readonly requestedTrust: DataTrust; readonly tierTrust?: DataTrust; readonly parentTrust: DataTrust; readonly parentAgentId?: string }
export interface OutboundGatePorts { approve(summary: OutboundRequestSummary, signal?: AbortSignal): Promise<boolean>; readonly log: DisclosureLog }
export interface BoundaryPermissionPort {
  toolDisposition(call: Pick<ToolCall, 'function'>, agentId?: string): PermissionDisposition | undefined
  reason(call: Pick<ToolCall, 'function'>, agentId?: string): string | undefined
  instruction?(): string
  /** Folders this agent may not see: commands run without them and searches pass them by. */
  hiddenFolders?(agentId?: string): readonly string[]
  /** Single files in them that the person lets this agent read until their next message. */
  lentFiles?(): readonly string[]
  /** Whether a file the person names by hand may go into the message as it is; `ask`: they are asked when the model opens it. */
  mayAttach?(path: string): boolean | 'ask'
  /** What to ask the person before this call opens a sensitive file; absent on a port with nobody to ask. `later` are calls of the same round. */
  sensitiveAsk?(call: Pick<ToolCall, 'function'>, later: readonly Pick<ToolCall, 'function'>[], agentId?: string): SensitiveAsk | undefined
  /** What to ask before this result is sent. A port with nobody to ask gives `refusal`, to send in its place. */
  sensitiveResult?(call: Pick<ToolCall, 'function'>, output: string, agentId?: string): { readonly ask: SensitiveAsk; readonly refusal?: string } | undefined
  /** Records the answer; returns what the model gets instead when it is no. */
  answerSensitive?(ask: SensitiveAsk, decision: PermissionDecision, agentId?: string): string | undefined
  /** A new message of the person begins. */
  newTurn?(): void
  /** Nothing in the chat's folder may reach this model, its project notes included. */
  workspacePrivate?(): boolean
}
export interface SubagentResultVerdict { readonly text: string; readonly withheld: boolean; readonly forwardedBytes?: number; readonly keptBytes?: number }

type Glob = InstanceType<typeof Bun.Glob>
interface CompiledPattern { readonly source: string; readonly absolute: boolean; readonly globs: readonly Glob[]; readonly base: string; /** A private folder: its path as the disk spells it. */ readonly folder?: string }
interface ShellSegment { readonly executable: string | undefined; readonly args: readonly string[] }

const WRITE_TARGET_KEYS: Readonly<Record<string, readonly string[]>> = {
  XlsxWriter: ['path'], XlsxConvert: ['output_path'], PdfWriter: ['path'], PdfEditor: ['output_path'], DocxWriter: ['path'], SlidesWriter: ['path'], OfficeEditor: ['output_path'], copy_file: ['destination'], move_file: ['source', 'destination'], delete_file: ['path'], generate_image: ['output_path'],
}
const DATA_PROCESSOR_WRITE_OPERATIONS: Readonly<Record<string, string>> = { CSVProcessor: 'write', JSONProcessor: 'save' }
const OUTBOUND_CONTENT_TOOLS = new Set([
  'gmail_search', 'gmail_read', 'gmail_draft', 'gmail_send', 'calendar_list', 'calendar_create', 'calendar_update', 'calendar_delete',
  'APIClient', 'send_message', 'vision_analyze', 'text_to_speech', 'transcribe_audio', 'image_generate', 'generate_image',
  'WebScraper', 'RSSReader', 'URLAnalyzer', 'DuckDuckGoSearch', 'GoogleSearch',
  'web.open', 'web.click', 'web.search_query', 'web.image_query', 'web.weather', 'web.finance', 'web.sports',
  'AskAdvisor', 'mixture_of_agents', 'RemoteTriggerTool', 'ha_call_service',
])
const SEARCH_EXECUTABLES = new Set(['rg', 'ag', 'ack', 'fd', 'find', 'tar', 'zip', 'rsync'])

const isExternalCodeTool = (name: string): boolean => { const l = name.toLowerCase(); return l.startsWith('mcp__') || l.startsWith('mcp_') || l.startsWith('plugin_') }
const isDataProcessorWrite = (name: string, inputs: JsonObject): boolean => DATA_PROCESSOR_WRITE_OPERATIONS[name] !== undefined && inputs.operation === DATA_PROCESSOR_WRITE_OPERATIONS[name]

export function parseDataBoundaryConfig(runtime: Record<string, unknown>, env: Record<string, string | undefined>, project?: DataBoundaryProject): DataBoundaryConfig {
  const envMode = env.XERXES_DATA_BOUNDARY?.trim().toLowerCase()
  const saved = runtime.data_boundary === undefined ? 'off' : oneOf('data_boundary', runtime.data_boundary, MODES)
  const privateFolders = parsePrivateFolders(runtime.private_folders)
  // Private folders hold in Cloud too, where no other boundary is set. Local has no cloud model to keep them from.
  const forFolders = !envMode && saved === 'off' && privateFolders.length > 0 && runtime.local_only !== true
  const mode = envMode ? oneOf('XERXES_DATA_BOUNDARY', envMode, MODES) : forFolders ? 'cloud' : saved
  const raw = forFolders ? { ...HYBRID_BOUNDARY_DEFAULTS, ...HYBRID_BOUNDARY } : runtime.boundary
  if (raw !== undefined && !isRecord(raw)) throw new ValidationError('boundary', 'must be an object with approve_outbound, read_only_inputs, private_paths or output_dir', raw)
  const b = raw === undefined ? {} : mode === 'hybrid' && savedByHybridMode(raw) ? { ...HYBRID_BOUNDARY_DEFAULTS, ...raw } : raw
  for (const k of Object.keys(b)) if (!BOUNDARY_KEYS.has(k)) throw new ValidationError(`boundary.${k}`, 'unknown setting', b[k])
  const approveOutbound = b.approve_outbound === undefined ? (mode === 'hybrid' ? 'first' : 'off') : oneOf('boundary.approve_outbound', b.approve_outbound, APPROVALS)
  let readOnlyInputs = b.read_only_inputs === undefined ? mode !== 'off' : booleanSetting('boundary.read_only_inputs', b.read_only_inputs)
  const privatePaths = patternList('boundary.private_paths', b.private_paths)
  const outputDir = b.output_dir === undefined ? 'out' : relativeDirectory('boundary.output_dir', b.output_dir)
  if (mode !== 'off' && project) {
    const policy = readProjectPolicy(project)
    if (policy.readOnlyInputs === true) readOnlyInputs = true
    privatePaths.push(...policy.privatePaths)
  }
  const unique = [...new Set(privatePaths)]
  if (unique.length > MAX_PRIVATE_PATHS) throw new ValidationError('boundary.private_paths', `at most ${MAX_PRIVATE_PATHS} patterns`, unique.length)
  const cloudResults = b.cloud_results === undefined ? 'withhold' : oneOf('boundary.cloud_results', b.cloud_results, CLOUD_RESULTS)
  const summaryMaxBytes = b.summary_max_bytes === undefined ? SUMMARY_MAX_BYTES_DEFAULT : boundedInteger('boundary.summary_max_bytes', b.summary_max_bytes, 256, 65536)
  const commands = b.commands === undefined ? 'ask' : oneOf('boundary.commands', b.commands, COMMAND_RULES)
  const sensitive = runtime.sensitive_files === undefined ? 'ask' : oneOf('sensitive_files', runtime.sensitive_files, SENSITIVE_FILES)
  return Object.freeze({ mode, approveOutbound, readOnlyInputs, privatePaths: Object.freeze(unique), outputDir, cloudResults, summaryMaxBytes, privateFolders: Object.freeze(mode === 'off' ? [] : privateFolders), commands, askSensitive: mode === 'hybrid' && commands === 'hide' && sensitive === 'ask' })
}

/** `runtime.private_folders`: full paths (or `~/…`), taken as they are spelled, never as patterns. */
export function parsePrivateFolders(value: unknown): string[] {
  if (value === undefined || value === null) return []
  if (!Array.isArray(value)) throw new ValidationError('private_folders', 'must be a list of folders', value)
  if (value.length > MAX_PRIVATE_PATHS) throw new ValidationError('private_folders', `at most ${MAX_PRIVATE_PATHS} folders`, value.length)
  return [...new Set(value.map((entry, i) => {
    const key = `private_folders[${i}]`
    if (typeof entry !== 'string' || !entry.trim()) throw new ValidationError(key, 'must be a folder path', entry)
    if (entry.length > MAX_PATTERN_LENGTH) throw new ValidationError(key, `must be at most ${MAX_PATTERN_LENGTH} characters`, entry.length)
    if (/[\u0000-\u001f\u007f]/.test(entry)) throw new ValidationError(key, 'must not contain control characters', entry)
    const path = expandHome(entry)
    if (!isAbsolute(path)) throw new ValidationError(key, 'must be a full path, or start with ~/', entry)
    return resolve(path)
  }))]
}

/**
 * Hybrid chosen in an earlier build saved only its own three settings, so those people would keep a local model
 * that may not touch their files and longer replies to the cloud. Exactly that shape reads as Hybrid does
 * now; a boundary that sets anything else was written by hand and is left as it is.
 */
function savedByHybridMode(b: Record<string, unknown>): boolean {
  return Object.keys(b).length === 3 && Array.isArray(b.private_paths) && b.private_paths.length === 1 && b.private_paths[0] === '**'
    && b.approve_outbound === 'off' && (b.cloud_results === 'summary' || b.cloud_results === 'withhold')
}

function readProjectPolicy(project: DataBoundaryProject): { readonly privatePaths: string[]; readonly readOnlyInputs?: boolean } {
  const path = join(project.root, DATA_POLICY_FILE), text = (project.readFile ?? readPolicyFile)(path)
  if (text === undefined) return { privatePaths: [] }
  if (text.length > MAX_POLICY_BYTES) throw new ValidationError(DATA_POLICY_FILE, `must be at most ${MAX_POLICY_BYTES} bytes`, text.length)
  let parsed: unknown
  try { parsed = Bun.YAML.parse(text) } catch (e) { throw new ValidationError(DATA_POLICY_FILE, `is not valid YAML: ${errorMessage(e)}`) }
  if (parsed === null || parsed === undefined) return { privatePaths: [] }
  if (!isRecord(parsed)) throw new ValidationError(DATA_POLICY_FILE, 'must be a mapping with private_paths and/or read_only_inputs', parsed)
  for (const k of Object.keys(parsed)) if (!PROJECT_POLICY_KEYS.has(k)) throw new ValidationError(`${DATA_POLICY_FILE}: ${k}`, 'unknown setting', parsed[k])
  const privatePaths = patternList(`${DATA_POLICY_FILE}: private_paths`, parsed.private_paths)
  return parsed.read_only_inputs === undefined ? { privatePaths } : { privatePaths, readOnlyInputs: booleanSetting(`${DATA_POLICY_FILE}: read_only_inputs`, parsed.read_only_inputs) }
}

function readPolicyFile(path: string): string | undefined {
  try {
    if (statSync(path).size > MAX_POLICY_BYTES) throw new ValidationError(DATA_POLICY_FILE, `must be at most ${MAX_POLICY_BYTES} bytes`)
    return readFileSync(path, 'utf8')
  } catch (e) { if (isMissingFileError(e)) return undefined; throw e }
}

export function deriveDataTrust(profile: { readonly base_url?: string; readonly data_trust?: DataTrust } | undefined): DataTrust {
  if (profile?.data_trust === 'local' || profile?.data_trust === 'cloud') return profile.data_trust
  const baseUrl = profile?.base_url?.trim() ?? ''
  if (!baseUrl) return 'cloud'
  if (baseUrl.startsWith('/') || /^unix:/i.test(baseUrl) || /^http\+unix:/i.test(baseUrl)) return 'local'
  let host: string
  try { host = new URL(baseUrl).hostname.toLowerCase() } catch { return 'cloud' }
  if (host.startsWith('[') && host.endsWith(']')) host = host.slice(1, -1)
  if (host === 'localhost' || host.endsWith('.localhost') || host === '::1') return 'local'
  if (host.startsWith('::ffff:')) {
    const mapped = host.slice(7)
    return /^7f[\da-f]{2}:[\da-f]{1,4}$/.test(mapped) || /^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(mapped) ? 'local' : 'cloud'
  }
  return /^127\.\d{1,3}\.\d{1,3}\.\d{1,3}$/.test(host) ? 'local' : 'cloud'
}

/** How a cloud model hands work to the slow model of this computer without making the person wait long. */
const SMALL_PIECES: readonly string[] = [
  '- Numbers, rows, dates, counting, comparing: write the python3 script yourself and send it as the whole brief, in one ```python block with nothing around it. It runs on this computer within seconds and what it prints comes back as the reply. Use the standard library only and print results, never whole rows. If you do not know the columns, send a first script that prints the header and the distinct values you need. For an .xlsx, name it in a comment (# "Folder/Name.xlsx") and read the copy made of its first sheet, Folder/.work/Name.csv. A result goes back to .xlsx with XlsxConvert.',
  '- Text: one file and one question for each agent. Put the path in quotes, so that the file is open before the agent starts, and say exactly what to reply with. For a long result, one section or one file to write for each agent.',
  '- There is one such model, so agents take turns: starting several at once is no faster.',
  '- Wait up to 120 seconds at a time. Xerxes itself asks the person whether to go on waiting, so do not ask them. If an agent comes back cancelled, its error says what they decided: do that.',
]

export class MemoryTaintStore implements BoundaryTaintStore {
  private readonly marks = new Map<string, string>()
  mark(agentId: string, reason: string): void { if (!this.marks.has(agentId)) this.marks.set(agentId, reason) }
  isTainted(agentId: string): boolean { return this.marks.has(agentId) }
  reason(agentId: string): string | undefined { return this.marks.get(agentId) }
}

export class DataBoundary {
  readonly root: string
  private current!: DataBoundaryConfig
  private readonly taints: BoundaryTaintStore
  private readonly rootKey: string
  private patterns: readonly CompiledPattern[] = []
  private outputKey = ''
  private version = 0
  private everything = false
  private readonly sensitive: SensitiveAccess
  /** Private files the person let the cloud model of a chat read, for the message it works on. */
  private readonly lent = new Map<string, Set<string>>()
  /** What each local agent has already sent to a cloud model: the last text, and how many bytes in all. */
  private readonly forwarded = new Map<string, { readonly last: string; readonly bytes: number }>()

  constructor(config: DataBoundaryConfig, root: string, taints: BoundaryTaintStore = new MemoryTaintStore()) {
    this.root = canonicalPath(resolve(root)); this.taints = taints; this.rootKey = pathKey(this.root); this.sensitive = new SensitiveAccess(this.root)
    this.reconfigure(config)
  }

  /** New settings for the same workspace. What its agents have read stays on record, and a running chat sees the change at once. */
  reconfigure(config: DataBoundaryConfig): void {
    this.current = config
    this.patterns = [...config.privatePaths.map(p => compilePattern(p, this.root)), ...config.privateFolders.map(compileFolder)]
    this.outputKey = pathKey(canonicalPath(resolve(this.root, config.outputDir)))
    // Asked of a name no one chose, so a rule about certain names or endings does not count as the whole workspace.
    this.everything = this.isPrivatePath(join(this.root, 'any file at all'))
    this.version += 1
  }

  get config(): DataBoundaryConfig { return this.current }
  /** Counts the settings this boundary has had. */
  get revision(): number { return this.version }
  /** Every file here is private: the person keeps this folder (or all files) from cloud models. */
  get wholeWorkspacePrivate(): boolean { return this.everything }
  private get folderItselfPrivate(): boolean { return this.isPrivatePath(this.root) }
  /** Only whole folders are private here, so they can be hidden from commands and searches instead of refusing those. */
  private get hidesFolders(): boolean { return this.current.commands === 'hide' && this.current.privatePaths.length === 0 && !this.everything }
  /**
   * What an agent on such a model may not see: private folders, and the files the person kept here in this chat.
   * An agent in a copy of the workspace (a git worktree) has the copies hidden too.
   */
  hiddenFolders(trust: DataTrust, workdir?: string, chat = DEFAULT_BOUNDARY_AGENT): readonly string[] {
    if (trust === 'local' || this.current.mode === 'off') return []
    const folders = [...this.patterns.flatMap(p => p.folder === undefined ? [] : [p.folder]), ...(this.current.askSensitive ? this.sensitive.hidden(chat) : [])]
    if (workdir === undefined || !folders.length) return folders
    const copy = canonicalPath(workdir)
    if (insideKey(this.rootKey, pathKey(copy)) !== undefined) return folders
    return [...folders, ...folders.filter(f => insideKey(this.rootKey, pathKey(f))).map(f => join(copy, relative(this.root, f)))]
  }

  get mode(): DataBoundaryMode { return this.current.mode }
  get enabled(): boolean { return this.current.mode !== 'off' }
  isTainted(agentId: string | undefined): boolean { return this.taints.isTainted(agentId ?? DEFAULT_BOUNDARY_AGENT) }
  markTainted(agentId: string | undefined, reason: string): void { this.taints.mark(agentId ?? DEFAULT_BOUNDARY_AGENT, reason) }

  isPrivatePath(path: string): boolean {
    if (!this.patterns.length || !path.trim()) return false
    const key = pathKey(canonicalPath(resolve(this.root, expandHome(path)))), relativeKey = insideKey(this.rootKey, key)
    for (const p of this.patterns) {
      if (p.folder !== undefined) { if (isAncestorOrEqual(p.base, key)) return true; continue }
      const target = p.absolute ? key : relativeKey
      if (target && ancestry(target).some(c => p.globs.some(g => g.match(c)))) return true
    }
    return false
  }

  overlapsPrivate(scope: string): boolean {
    if (!this.patterns.length) return false
    const key = pathKey(canonicalPath(resolve(this.root, expandHome(scope))))
    return this.patterns.some(p => isAncestorOrEqual(key, p.base) || isAncestorOrEqual(p.base, key))
  }

  toolDisposition(call: Pick<ToolCall, 'function'>, ctx: BoundaryToolContext): PermissionDisposition | undefined { return this.toolVerdict(call, ctx)?.disposition }

  toolVerdict(call: Pick<ToolCall, 'function'>, ctx: BoundaryToolContext): BoundaryToolVerdict | undefined {
    if (this.current.mode === 'off') return undefined
    const name = call.function.name, inputs = call.function.arguments, agent = ctx.agentId ?? DEFAULT_BOUNDARY_AGENT
    if (this.current.mode === 'private' && ctx.trust === 'cloud') return deny('DATA_BOUNDARY_NO_LOCAL_ROUTE', `Data boundary is private: a cloud model may not run tools (${name}). Switch to a local provider profile.`)
    const verdicts: BoundaryToolVerdict[] = [], shell = shellInput(name, inputs)
    if (shell) { const v = this.shellVerdict(name, shell, ctx, agent); if (v) verdicts.push(v) }
    else {
      // A search over the folder above a private one leaves that one out (`hiddenFolders`), so it is not refused.
      const touched = this.isLent(name, inputs, ctx) ? undefined : this.privateTargets(name, inputs, ctx.trust === 'cloud' && this.hidesFolders)
      if (touched !== undefined) {
        if (ctx.trust === 'cloud') verdicts.push(deny('DATA_BOUNDARY_DENIED', `Data boundary: ${name} would expose private data (${touched}) to a cloud model. Use a local agent for private files.`))
        else this.taints.mark(agent, `${name} touched ${touched}`)
      }
    }
    if (this.current.askSensitive) { const v = this.sensitiveVerdict(call, ctx, agent); if (v) verdicts.push(v) }
    if (this.current.readOnlyInputs && (WRITE_TOOLS.has(name) || isDataProcessorWrite(name, inputs))) { const v = this.writeVerdict(name, inputs); if (v) verdicts.push(v) }
    if ((OUTBOUND_CONTENT_TOOLS.has(name) || isExternalCodeTool(name)) && this.taints.isTainted(agent)) {
      verdicts.push(prompt(`Data boundary: this agent has read private data, and ${name} sends its arguments to another host. Approve only if no private content is included.`))
    }
    return verdicts.find(v => v.disposition === 'deny') ?? verdicts[0]
  }

  private sensitiveVerdict(call: Pick<ToolCall, 'function'>, ctx: BoundaryToolContext, agent: string): BoundaryToolVerdict | undefined {
    if (ctx.trust === 'local') {
      const read = this.sensitive.reads(call, undefined, ctx.workdir)
      if (read !== undefined) this.taints.mark(agent, `${call.function.name} touched ${read}`)
      return undefined
    }
    const chat = ctx.chat ?? agent, audience = ctx.audience ?? 'nobody', kept = this.sensitive.keptBy(call, chat, ctx.workdir)
    if (kept.length) return deny('DATA_BOUNDARY_DENIED', sensitiveRefusal({ files: kept }, audience === 'nobody' ? 'nobody' : 'person'))
    const ask = this.sensitive.before(call, chat, ctx.workdir)
    if (ask === undefined) return undefined
    return audience === 'person' ? prompt('Data boundary: this opens a file that looks sensitive; the person decides whether a cloud model reads it.') : deny('DATA_BOUNDARY_DENIED', sensitiveRefusal(ask, audience))
  }

  sensitiveAsk(call: Pick<ToolCall, 'function'>, later: readonly Pick<ToolCall, 'function'>[], ctx: BoundaryToolContext): SensitiveAsk | undefined {
    if (!this.current.askSensitive || ctx.trust === 'local' || ctx.audience !== 'person') return undefined
    const chat = ctx.chat ?? ctx.agentId ?? DEFAULT_BOUNDARY_AGENT
    return this.sensitive.keptBy(call, chat, ctx.workdir).length ? undefined : this.sensitive.before(call, chat, ctx.workdir, later)
  }

  /** Looks at a result before it is sent. One a local agent read counts as private for it from then on. */
  sensitiveResult(call: Pick<ToolCall, 'function'>, output: string, ctx: BoundaryToolContext): { readonly ask: SensitiveAsk; readonly refusal?: string } | undefined {
    if (!this.current.askSensitive) return undefined
    const agent = ctx.agentId ?? DEFAULT_BOUNDARY_AGENT, audience = ctx.audience ?? 'nobody'
    if (ctx.trust === 'local') {
      const read = this.sensitive.reads(call, output, ctx.workdir)
      if (read !== undefined) this.taints.mark(agent, `${call.function.name} returned ${read}`)
      return undefined
    }
    const ask = this.sensitive.after(call, output, ctx.chat ?? agent, ctx.workdir)
    return ask === undefined ? undefined : audience === 'person' ? { ask } : { ask, refusal: sensitiveRefusal(ask, audience) }
  }

  answerSensitive(ask: SensitiveAsk, decision: PermissionDecision, chat: string, workdir?: string): string | undefined {
    this.sensitive.answer(ask, decision, chat, workdir)
    return decision === 'reject' ? sensitiveRefusal(ask, 'person') : undefined
  }

  newTurn(chat: string): void { this.sensitive.newTurn(chat); this.lent.delete(chat) }

  /** Whether a cloud model of this chat is kept from a file: it is in a private folder, or the person kept it here. */
  keptFromCloud(path: string, chat: string): boolean {
    const real = canonicalPath(resolve(this.root, expandHome(path)))
    return this.current.mode !== 'off' && !this.lent.get(chat)?.has(pathKey(real)) && (this.isPrivatePath(real) || (this.current.askSensitive && this.sensitive.keeps(real, chat)))
  }

  /** The person lets the cloud model of this chat read these files, until their next message. The folder stays closed. */
  lend(paths: readonly string[], chat: string): void {
    const files = paths.map(path => canonicalPath(resolve(this.root, expandHome(path)))), lent = this.lent.get(chat) ?? new Set<string>()
    for (const file of files) lent.add(pathKey(file))
    this.lent.set(chat, lent)
    this.sensitive.answer({ files: files.map(path => ({ path, name: path })) }, 'approve', chat)
  }

  lentFiles(chat: string): readonly string[] { return [...this.lent.get(chat) ?? []] }

  /** Only the chat the person answered in, and only the tools that read one named file. */
  private isLent(name: string, inputs: JsonObject, ctx: BoundaryToolContext): boolean {
    const path = LENT_FILE_READERS.has(name) ? name === 'ReadFile' ? inputs.file_path : inputs.path : undefined, lent = ctx.chat === undefined || ctx.audience !== 'person' ? undefined : this.lent.get(ctx.chat)
    return lent !== undefined && typeof path === 'string' && lent.has(pathKey(canonicalPath(resolve(this.root, expandHome(path)))))
  }
  /** Whether the person is asked about this file, which they named by hand, when the model opens it. */
  asksAbout(path: string, chat: string): boolean { return this.current.askSensitive && this.sensitive.asksAbout(path, chat) }

  filterSubagentResult(given: string, ctx: SubagentResultContext): SubagentResultVerdict {
    // Someone's numbers are not part of an answer to a cloud model, whatever the local agent was asked to report.
    const text = this.current.askSensitive && ctx.childTrust === 'local' && ctx.parentTrust === 'cloud' ? maskSensitiveNumbers(given) : given
    if (this.current.mode === 'off') return { text, withheld: false }
    if (![ctx.childAgentId, ...(ctx.childAliases ?? [])].some(k => k && this.taints.isTainted(k))) return { text, withheld: false }
    if (ctx.parentTrust === 'cloud' && this.current.cloudResults === 'summary') {
      const before = this.forwarded.get(ctx.childAgentId) ?? { last: '', bytes: 0 }, left = this.current.summaryMaxBytes * SUMMARY_REPLIES_PER_AGENT - before.bytes
      const full = utf8Prefix(text, this.current.summaryMaxBytes)
      // The same reply is read again whenever an agent is polled, often longer than the last time: only what is new counts.
      const known = full.startsWith(before.last) ? Buffer.byteLength(before.last, 'utf8') : 0
      const kept = utf8Prefix(full, Math.max(0, known + left)), bytes = Buffer.byteLength(text, 'utf8'), sent = Buffer.byteLength(kept, 'utf8')
      this.forwarded.set(ctx.childAgentId, { last: kept, bytes: before.bytes + sent - Math.min(known, sent) })
      const note = sent === 0 && bytes > 0
        ? `[Local agent ${ctx.childAgentId} read private data and has sent all it may to the cloud model; this reply of ${bytes} bytes stays on this machine. Start a new agent for the next step, or have the result written to a file.]`
        : sent < bytes
        ? `[Reply of local agent ${ctx.childAgentId}, which read private data: the first ${sent} of ${bytes} bytes go to the cloud model; the rest stays on this machine.]`
        : `[Reply of local agent ${ctx.childAgentId}, which read private data: ${sent} bytes go to the cloud model.]`
      return { text: `${note}\n${kept}`, withheld: false, forwardedBytes: sent, keptBytes: bytes - sent }
    }
    if (ctx.parentTrust === 'cloud') {
      return { text: `[Result withheld by the data boundary: subagent ${ctx.childAgentId} read private data and this conversation runs on a cloud model. ${Buffer.byteLength(text, 'utf8')} bytes were not forwarded. Continue the follow-up on a local model, or ask the user to review the result.]`, withheld: true }
    }
    if (ctx.parentAgentId) this.taints.mark(ctx.parentAgentId, `received a result from tainted subagent ${ctx.childAgentId}`)
    return { text, withheld: false }
  }

  /** What a cloud model is told about the files kept from it. Local models get nothing: they may open everything. */
  leadInstruction(trust: DataTrust): string {
    if (trust !== 'cloud' || (this.mode !== 'hybrid' && this.mode !== 'cloud')) return ''
    if (this.mode === 'cloud') return this.current.privateFolders.length ? this.keptFoldersInstruction() : ''
    if (this.everything || this.current.privatePaths.length) return this.localFileWorkInstruction()
    return this.keptFoldersInstruction()
  }

  /** The private folders inside this workspace, by the path its tools use; how many there are elsewhere is counted only. */
  private keptFolders(): { readonly here: readonly string[]; readonly elsewhere: boolean } {
    const kept = this.patterns.flatMap(p => p.folder === undefined ? [] : [{ folder: p.folder, inside: insideKey(this.rootKey, p.base) }])
    return { here: kept.flatMap(p => p.inside ? [`${toPosix(relative(this.root, p.folder))}/`] : []), elsewhere: kept.some(p => p.inside === undefined) }
  }

  private get replyLimit(): string {
    return this.current.cloudResults === 'summary'
      ? `Their replies reach you cut to ${this.current.summaryMaxBytes} bytes, so ask for results, not contents.`
      : 'Their replies are withheld from you once they read private files, so have them write every result to a file in the output folder and confirm only that they finished.'
  }

  /** How to give work to the model here, wherever the reason for it is that a file stays on this computer. */
  private localPieces(where: string): string {
    return [
      'The person waits on that model, which is small and slow, so give it little:',
      ...SMALL_PIECES,
      `- Have it save anything it makes from such files ${where}.`,
    ].join('\n')
  }

  private get sensitiveFilesNote(): string {
    return 'Open the files the task needs. Before you read one that looks sensitive (tax, pay, bank or health records, identity documents, passwords), Xerxes asks the person by itself and tells you if they keep it on their computer. So do not ask them in your own words, and do not avoid such a file or work around the question. Name the file in the command that reads it, so they can see which one it is.'
  }

  /** The cloud model works as usual; only the folders the person keeps private go to a local agent. */
  private keptFoldersInstruction(): string {
    const { here, elsewhere } = this.keptFolders(), hybrid = this.mode === 'hybrid'
    const away = elsewhere ? ['Some folders elsewhere on this computer are private too, and commands cannot open them. If the person needs one, tell them to open a chat in that folder.'] : []
    if (this.everything) {
      return ['# This folder is private', 'You run on a cloud model, and the person keeps the folder of this chat on this computer, so you cannot open, search or run commands on anything in it. Do not look for another way in. If the task needs its files, say so in one or two sentences and tell the person to switch Xerxes to Hybrid or Local, where a model on this computer can work with them.'].join('\n')
    }
    if (!here.length) {
      return !hybrid || this.current.commands === 'ask' ? (away.length ? ['# Private folders', ...away].join('\n') : '') : [
        '# The model on this computer',
        'Do the work yourself, files included. Agents with intelligence "light" run on a small model on this computer, which is slow and less able: use one only when the person asks for something to be done on their computer, or keeps a file there.',
        ...(this.current.askSensitive ? [this.sensitiveFilesNote, this.localPieces('next to them')] : []), ...away,
      ].join('\n')
    }
    return [
      '# Private folders',
      `You run on a cloud model, and the person keeps these folders on this computer: ${here.join(', ')}. You cannot open them. Your searches and commands leave them out, so a file there can look missing. Do not look for another way in.`,
      ...(hybrid ? [
        'When the task needs something in one of them, hand that step, and only that step, to an agent with intelligence "light", which runs on this computer. First tell the person in one short line that a model on their computer handles this part and that it takes longer.',
        this.localPieces('in the same private folder'),
        `${this.replyLimit} Say nothing about those files that no agent reported.`,
        ...(this.current.askSensitive ? [this.sensitiveFilesNote] : []),
        `Do everything else yourself: "light" agents are for the private folders${this.current.askSensitive ? ' and the files the person keeps here' : ''} only.`,
      ] : ['If the task needs something in one of them, say so and tell the person to switch Xerxes to Hybrid or Local, where a model on this computer can work with it.']),
      ...away,
    ].join('\n')
  }

  /** Every file, or files named by a pattern, stay here: the cloud model leads and local agents do the file work. */
  private localFileWorkInstruction(): string {
    const kept = this.everything && !this.current.privatePaths.length ? 'everything in the folder of this chat' : [...this.current.privatePaths, ...this.keptFolders().here].join(', ')
    return [
      '# Data boundary: you lead, local agents do the file work',
      `You run on a cloud model. These paths stay on this machine and you cannot read, search or run commands on them: ${kept}.${this.folderItselfPrivate ? ' You cannot list the files either: when you need to know what is there, that is the first thing to ask a local agent.' : ''}`,
      'Hand every step that touches them to local agents (AgentTool or SpawnAgents with intelligence "light", which runs on this computer). Give each one a complete brief: which files, the exact output path and format, and the checks to run before reporting. Tell them to keep names, labels and IDs as the input spells them.',
      'The person waits on the model behind them, which is small and slow, so give each one little:',
      ...SMALL_PIECES,
      `Ask them to reply with what you need to decide: row counts, totals, check results and the paths they wrote. ${this.replyLimit}`,
      'You know the files only from what local agents report. Never state a fact about them that no agent reported, such as how the input spells a value, which currency or unit it uses, or why an output looks as it does; ask a local agent to check it, or say you do not know.',
      this.current.readOnlyInputs
        ? `Have them write outputs, scripts and scratch files under ${this.current.outputDir}/ (inputs are read-only). Finish only after a local agent has checked each output against the task.`
        : 'They may create files, and change the ones the person asked to change. Have them save results in the folder of the chat, next to the files they came from, under a clear name, and keep scripts and scratch files in the system temporary folder. Never have them replace or delete a file the person did not ask to change. Finish only after a local agent has checked each output against the task, and name the finished files in your answer.',
    ].join('\n')
  }

  assertTierAllowed(ctx: TierSelectionContext): void {
    if (this.current.mode === 'off' || ctx.requestedTrust !== 'cloud') return
    if (this.current.mode === 'private') throw new DataBoundaryError('DATA_BOUNDARY_NO_LOCAL_ROUTE', 'Data boundary is private: a cloud-trust model or profile cannot be selected. Choose a local profile.')
    if (ctx.tierTrust === 'local') throw new DataBoundaryError('DATA_BOUNDARY_TIER_LOCKED', 'Data boundary: this intelligence tier runs locally; an explicit cloud model or profile cannot override it. Omit model/provider_profile or pick a local one.')
    if (ctx.parentTrust === 'local' && ctx.parentAgentId !== undefined && this.taints.isTainted(ctx.parentAgentId)) throw new DataBoundaryError('DATA_BOUNDARY_TIER_LOCKED', 'Data boundary: this agent has read private data, so it cannot hand work to a cloud-trust model. Use a local model for the subagent.')
  }

  outboundGate(ports: OutboundGatePorts): OutboundGate {
    const config = this.current, approved = new Set<string>(), pending = new Map<string, Promise<boolean>>(), sent: OutboundVerdict = { allow: true, decision: 'sent' }
    return {
      async check(request: OutboundRequestSummary, signal?: AbortSignal): Promise<OutboundVerdict> {
        if (config.mode === 'off') return sent
        if (request.trust === 'local') { ports.log.record(request, 'sent'); return sent }
        if (config.mode === 'private') { const reason = `data boundary is private: refused to send ${request.purpose} request to cloud provider ${request.provider}`; ports.log.record(request, 'denied', reason); return { allow: false, reason } }
        const key = `${request.sessionId ?? ''}\u0000${request.provider}`
        if (config.approveOutbound === 'off' || (config.approveOutbound === 'first' && approved.has(key))) { ports.log.record(request, 'sent'); return sent }
        let ok: boolean
        try {
          if (config.approveOutbound === 'first') {
            let shared = pending.get(key)
            if (!shared) { shared = ports.approve(request, signal).finally(() => pending.delete(key)); pending.set(key, shared) }
            ok = await shared
          } else ok = await ports.approve(request, signal)
        } catch (e) { ports.log.record(request, 'denied', 'approval was not completed'); throw e }
        if (!ok) { const reason = `user declined sending ${request.bytes} bytes to ${request.provider}/${request.model}`; ports.log.record(request, 'denied', reason); return { allow: false, reason } }
        if (config.approveOutbound === 'first') approved.add(key)
        ports.log.record(request, 'approved'); return { allow: true, decision: 'approved' }
      },
    }
  }

  private privateTargets(name: string, inputs: JsonObject, passesBy: boolean): string | undefined {
    for (const k of PATH_KEYS) { const v = inputs[k]; if (typeof v === 'string' && v.trim() && this.isPrivatePath(v)) return v }
    // Without a path these work on the chat's own folder. In a private folder the names of the files are private too.
    if ((DIRECTORY_LIST_TOOLS.has(name) || CONTENT_SEARCH_TOOLS.has(name) || NAME_GLOB_TOOLS.has(name)) && this.folderItselfPrivate) return 'this folder'
    if (name === 'ApplyPatchTool' && typeof inputs.patch === 'string' && inputs.patch.trim()) {
      for (const c of inspectPatchTargets(inputs.patch).allPaths) if (this.isPrivatePath(c)) return c
    }
    if (name === 'PdfEditor' && Array.isArray(inputs.sources)) for (const s of inputs.sources) {
      const path = isRecord(s) ? s.path : s
      if (typeof path === 'string' && path.trim() && this.isPrivatePath(path)) return path
    }
    if (name === 'SlidesWriter' && Array.isArray(inputs.slides)) {
      for (const slide of inputs.slides) for (const part of isRecord(slide) ? [slide, ...(Array.isArray(slide.columns) ? slide.columns : [])] : []) {
        if (isRecord(part) && typeof part.image === 'string' && part.image.trim() && this.isPrivatePath(part.image)) return part.image
      }
    }
    if (name === 'PdfWriter' || name === 'DocxWriter') {
      // Images named in inline markdown/html are read and embedded. For source_path only the document's own path (PATH_KEYS) is seen here.
      for (const key of ['markdown', 'html'] as const) {
        const text = inputs[key]
        if (typeof text === 'string') for (const p of documentImagePaths(text)) if (this.isPrivatePath(p)) return p
      }
    }
    if (name === 'FileOutlineTool' && typeof inputs.file_path === 'string' && inputs.file_path.trim()) {
      const t = inputs.file_path.trim()
      if (/[*?[{]/.test(t)) { const p = literalPrefix(t); if (p && this.isPrivatePath(p)) return p; if (!passesBy && this.overlapsPrivate(p || '.')) return `${t} overlaps private paths` }
      else if (!passesBy && isDirectory(resolve(this.root, expandHome(t))) && this.overlapsPrivate(t)) return `${t} contains private paths`
    }
    if (Array.isArray(inputs.files)) {
      const repoBase = typeof inputs.repo_path === 'string' && inputs.repo_path.trim() ? inputs.repo_path : '.'
      for (const e of inputs.files) if (typeof e === 'string' && e.trim() && (this.isPrivatePath(e) || this.isPrivatePath(join(repoBase, e)))) return e
    }
    if (!passesBy && DIRECTORY_LIST_TOOLS.has(name) && inputs.recursive === true) {
      const raw = typeof inputs.directory_path === 'string' && inputs.directory_path.trim() ? inputs.directory_path : typeof inputs.directory === 'string' && inputs.directory.trim() ? inputs.directory : '.'
      if (this.overlapsPrivate(raw)) return `${raw} contains private paths`
    }
    if (!passesBy && CONTENT_SEARCH_TOOLS.has(name)) { const s = typeof inputs.path === 'string' && inputs.path.trim() ? inputs.path : '.'; if (this.overlapsPrivate(s)) return `${s} contains private paths` }
    if (NAME_GLOB_TOOLS.has(name) && typeof inputs.pattern === 'string') {
      const base = typeof inputs.path === 'string' && inputs.path.trim() ? inputs.path : '.', p = literalPrefix(inputs.pattern)
      if (p && this.isPrivatePath(join(base, p))) return join(base, p)
    }
    return undefined
  }

  private shellVerdict(name: string, shell: ShellInput, { trust, shielded }: BoundaryToolContext, agent: string): BoundaryToolVerdict | undefined {
    // Only exec_command starts a process of its own each time; text typed into an open terminal cannot be shielded.
    const hidden = trust === 'cloud' && shielded === true && this.hidesFolders && name === 'exec_command'
    const workdir = resolve(this.root, expandHome(shell.workdir ?? '.'))
    let readOnly: boolean, unresolved = false, segments: readonly ShellSegment[], tokens: string[]
    if (shell.kind === 'argv') {
      readOnly = isReadOnlyInvocation(shell.command, shell.args); segments = [{ executable: basename(shell.command).toLowerCase(), args: shell.args }]
      // A name with spaces or brackets arrives whole here, and is looked up whole as well as in pieces.
      tokens = [...shell.args.filter(isPathLike), ...[shell.command, ...shell.args].flatMap(shellTokens)]
    } else {
      const a = analyzeShellCommand(shell.text); readOnly = a.verdict === 'safe'; unresolved = a.verdict === 'unresolved'
      segments = a.segments.map(s => ({ executable: s.executable, args: s.args }))
      // A name with spaces is one word only inside its quotes.
      tokens = [...new Set([...shellTokens(shell.text), ...commandWords(shell)])]
    }
    if (shell.stdin !== undefined) { readOnly = false; tokens = [...tokens, ...shellTokens(shell.stdin)] }
    const ref = this.shellPrivateReference(tokens, segments, workdir, hidden)
    if (ref !== undefined) {
      if (trust === 'cloud') return deny('DATA_BOUNDARY_DENIED', `Data boundary: ${name} references a private path (${ref}) and this agent runs on a cloud model.`)
      this.taints.mark(agent, `${name} referenced ${ref}`)
      if (this.hidesFolders) return undefined
      return prompt(`Data boundary: ${name} references a private path (${ref}); confirm before it runs.`)
    }
    if (hidden) return undefined
    if (this.hidesFolders && trust === 'local') {
      // A script may open a private folder without naming it, so a local agent beside one counts as having read it.
      if ((unresolved || !readOnly) && this.overlapsPrivate(this.root)) this.taints.mark(agent, `${name} ran a command that could reach a private folder`)
      return undefined
    }
    // With no private folder there is nothing to keep a command from.
    if (this.hidesFolders && !this.patterns.length) return undefined
    if (unresolved) {
      if (trust === 'local' && this.patterns.length) this.taints.mark(agent, `${name} ran a command the boundary cannot resolve`)
      return prompt(`Data boundary: ${name} uses shell constructs that cannot be checked statically (substitution, backticks, process substitution); confirm before it runs.`)
    }
    return readOnly ? undefined : prompt(`Data boundary: ${name} is not a read-only command; confirm before it runs.`)
  }

  private shellPrivateReference(tokens: readonly string[], segments: readonly ShellSegment[], workdir: string, hidden: boolean): string | undefined {
    if (!this.patterns.length) return undefined
    if (this.isPrivatePath(workdir)) return workdir
    for (const token of tokens) {
      if (!token || token.startsWith('-') || token.includes('://')) continue
      if (this.isPrivatePath(resolve(workdir, expandHome(token)))) return token
      if (/[*?[{]/.test(token)) {
        const prefix = literalPrefix(token)
        if (prefix && this.isPrivatePath(resolve(workdir, expandHome(prefix)))) return token
        try { const g = new Bun.Glob(pathKey(resolve(workdir, expandHome(token)))); if (this.patterns.some(p => g.match(p.base))) return token } catch { /* ignore invalid glob */ }
      }
    }
    if (hidden) return undefined
    const searches = segments.length ? segments.filter(isRecursiveSearch) : tokens.some(t => SEARCH_EXECUTABLES.has(t.toLowerCase())) ? [{ executable: undefined, args: [] }] : []
    for (const seg of searches) {
      const scopes = seg.args.filter(a => !a.startsWith('-')).map(a => resolve(workdir, expandHome(a))).filter(isDirectory)
      for (const s of scopes.length ? scopes : [workdir]) if (this.overlapsPrivate(s)) return `${s} (recursive search over private paths)`
    }
    return undefined
  }

  private writeVerdict(name: string, inputs: JsonObject): BoundaryToolVerdict | undefined {
    const candidates: readonly unknown[] = name === 'ApplyPatchTool' && typeof inputs.patch === 'string'
      ? inspectPatchTargets(inputs.patch).writePaths : (WRITE_TARGET_KEYS[name] ?? ['file_path', 'notebook_path']).map(k => inputs[k])
    for (const c of candidates) {
      if (typeof c !== 'string' || !c.trim()) continue
      const abs = resolve(this.root, expandHome(c))
      if (isAncestorOrEqual(this.outputKey, pathKey(canonicalPath(abs)))) continue
      if (this.isPrivatePath(abs)) return deny('DATA_BOUNDARY_READ_ONLY', `Data boundary: ${name} may not write into private path ${c}; write into ${this.current.outputDir}/.`)
      if (existsSync(abs)) return deny('DATA_BOUNDARY_READ_ONLY', `Data boundary: inputs are read-only; ${name} may not modify existing file ${c}. Write new files, or write into ${this.current.outputDir}/.`)
    }
    return undefined
  }
}

/** Whether work in this folder could reach a private one: it is in one, or holds one. */
export function nearPrivateFolder(folder: string, privateFolders: readonly string[]): boolean {
  const key = pathKey(canonicalPath(resolve(folder)))
  return privateFolders.some(p => { const kept = pathKey(canonicalPath(p)); return isAncestorOrEqual(kept, key) || isAncestorOrEqual(key, kept) })
}

/** `person`: the chat whose person answers questions about sensitive files. Without one those files are refused to a cloud model. */
export function boundaryPermissionPort(boundary: DataBoundary, trustOf: (agentId?: string) => DataTrust, person?: { readonly chat: string }): BoundaryPermissionPort {
  const ctx = (agentId?: string): BoundaryToolContext => ({
    ...(agentId === undefined ? {} : { agentId }), trust: trustOf(agentId), shielded: folderShieldReady(), ...(person ? { chat: person.chat, audience: 'person' as const } : {}),
  })
  return {
    toolDisposition: (c, id) => boundary.toolDisposition(c, ctx(id)), reason: (c, id) => boundary.toolVerdict(c, ctx(id))?.reason, instruction: () => boundary.leadInstruction(trustOf()),
    hiddenFolders: id => boundary.hiddenFolders(trustOf(id), undefined, person?.chat ?? id),
    mayAttach: path => trustOf() === 'local' || (boundary.isPrivatePath(path) ? false : person && boundary.asksAbout(path, person.chat) ? 'ask' : true),
    sensitiveResult: (c, output, id) => boundary.sensitiveResult(c, output, ctx(id)),
    ...(person ? {
      sensitiveAsk: (c, later, id) => boundary.sensitiveAsk(c, later, ctx(id)),
      answerSensitive: (ask, decision) => boundary.answerSensitive(ask, decision, person.chat),
      newTurn: () => boundary.newTurn(person.chat),
      lentFiles: () => boundary.lentFiles(person.chat),
    } : {}),
    workspacePrivate: () => trustOf() === 'cloud' && boundary.wholeWorkspacePrivate,
  }
}

/** `chat`: the chat the agent works for, whose answers about sensitive files hold for it. Only the chat itself can ask. */
export function subagentBoundaryPort(boundary: DataBoundary, trust: DataTrust, taskId: string, workdir?: string, chat?: string): BoundaryPermissionPort {
  const ctx = (): BoundaryToolContext => ({ agentId: taskId, trust, shielded: folderShieldReady(), audience: 'agent', ...(chat === undefined ? {} : { chat }), ...(workdir === undefined ? {} : { workdir }) })
  const verdict = (c: Pick<ToolCall, 'function'>) => { const j = boundary.toolVerdict(c, ctx()); return j?.disposition === 'prompt' && trust === 'local' ? undefined : j }
  return { toolDisposition: c => verdict(c)?.disposition, reason: c => verdict(c)?.reason, hiddenFolders: () => boundary.hiddenFolders(trust, workdir, chat ?? taskId), sensitiveResult: (c, output) => boundary.sensitiveResult(c, output, ctx()) }
}

function utf8Prefix(text: string, maxBytes: number): string {
  const bytes = Buffer.from(text, 'utf8')
  if (bytes.length <= maxBytes) return text
  let end = maxBytes
  while (end > 0 && (bytes[end]! & 0xc0) === 0x80) end -= 1
  return bytes.subarray(0, end).toString('utf8')
}

const deny = (code: DataBoundaryErrorCode, reason: string): BoundaryToolVerdict => ({ disposition: 'deny', reason, code })
const prompt = (reason: string): BoundaryToolVerdict => ({ disposition: 'prompt', reason })

function isRecursiveSearch(seg: ShellSegment): boolean {
  const ex = seg.executable?.toLowerCase()
  if (!ex) return false
  if (SEARCH_EXECUTABLES.has(ex)) return true
  if (ex === 'grep' || ex === 'egrep' || ex === 'fgrep') return seg.args.some(a => a === '--recursive' || a.startsWith('--dereference-recursive') || /^-[A-Za-z]*[rR]/.test(a) || a === '-d' || a.startsWith('--directories=recurse'))
  if (ex === 'git') return seg.args[0] === 'grep' || seg.args[0] === 'archive'
  return ex === 'cp' && seg.args.some(a => /^-[A-Za-z]*[rRa]/.test(a) || a === '--recursive' || a === '--archive')
}

function compilePattern(pattern: string, root: string): CompiledPattern {
  const trimmed = pattern.trim().replace(/^\.\//, '').replace(/\/+$/, ''), absolute = isAbsolute(trimmed) || trimmed.startsWith('~/')
  const segments = toPosix(absolute ? expandHome(trimmed) : trimmed).split('/'), sc = segments.findIndex(s => /[*?[{]/.test(s))
  const pre = sc < 0 ? segments : segments.slice(0, sc), rest = sc < 0 ? [] : segments.slice(sc)
  const base = absolute ? pathKey(canonicalPath(pre.join('/') || '/')) : pathKey(resolve(root, pre.join('/') || '.'))
  const text = absolute ? ([base === '/' ? '' : base, ...rest].join('/') || '/') : fold(segments.join('/'))
  const sources = text.endsWith('/**') ? [text, text.slice(0, -3) || '/'] : [text]
  return { source: pattern, absolute, globs: sources.map(s => new Bun.Glob(s)), base }
}

function compileFolder(path: string): CompiledPattern {
  const folder = canonicalPath(path)
  return { source: path, absolute: true, globs: [], base: pathKey(folder), folder }
}

function ancestry(path: string): string[] {
  const res: string[] = []; let cur = path
  while (cur && cur !== '/' && cur !== '.') { res.push(cur); const i = cur.lastIndexOf('/'); if (i <= 0) break; cur = cur.slice(0, i) }
  return res
}
const isDirectory = (path: string): boolean => { try { return statSync(path).isDirectory() } catch { return false } }
const oneOf = <V extends string>(k: string, v: unknown, allowed: readonly V[]): V => { const m = allowed.find(c => c === v); if (m === undefined) throw new ValidationError(k, `must be one of ${allowed.join(', ')}`, v); return m }
const boundedInteger = (k: string, v: unknown, min: number, max: number): number => { if (typeof v !== 'number' || !Number.isInteger(v)) throw new ValidationError(k, 'must be an integer', v); if (v < min || v > max) throw new ValidationError(k, `must be between ${min} and ${max}`, v); return v }
const booleanSetting = (k: string, v: unknown): boolean => { if (typeof v !== 'boolean') throw new ValidationError(k, 'must be true or false', v); return v }

function patternList(key: string, value: unknown): string[] {
  if (value === undefined || value === null) return []
  if (!Array.isArray(value)) throw new ValidationError(key, 'must be a list of glob patterns', value)
  if (value.length > MAX_PRIVATE_PATHS) throw new ValidationError(key, `at most ${MAX_PRIVATE_PATHS} patterns`, value.length)
  return value.map((entry, i) => {
    if (typeof entry !== 'string' || !entry.trim()) throw new ValidationError(`${key}[${i}]`, 'must be a non-empty glob pattern', entry)
    const p = entry.trim()
    if (p.length > MAX_PATTERN_LENGTH) throw new ValidationError(`${key}[${i}]`, `must be at most ${MAX_PATTERN_LENGTH} characters`, p.length)
    if (/[\u0000-\u001f\u007f]/.test(p)) throw new ValidationError(`${key}[${i}]`, 'must not contain control characters', p)
    if (toPosix(p).split('/').includes('..')) throw new ValidationError(`${key}[${i}]`, "must not contain '..' segments", p)
    try { new Bun.Glob(p) } catch (e) { throw new ValidationError(`${key}[${i}]`, `is not a valid glob: ${errorMessage(e)}`, p) }
    return p
  })
}

function relativeDirectory(key: string, value: unknown): string {
  if (typeof value !== 'string' || !value.trim()) throw new ValidationError(key, 'must be a non-empty project-relative directory', value)
  const dir = value.trim().replace(/\/+$/, '')
  if (isAbsolute(dir) || dir.startsWith('~') || toPosix(dir).split('/').includes('..')) throw new ValidationError(key, "must be relative to the project and must not contain '..'", value)
  return dir || '.'
}
