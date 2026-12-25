// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync, readFileSync, realpathSync, statSync } from 'node:fs'
import { basename, dirname, isAbsolute, join, resolve, sep } from 'node:path'
import { expandHome, isMissingFileError } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import { errorMessage, isRecord } from '../core/parse.js'
import type { PermissionDisposition } from '../streaming/permissions.js'
import { inspectPatchTargets } from '../tools/applyPatchTool.js'
import { documentImagePaths } from '../tools/pdfHtml.js'
import type { JsonObject, ToolCall } from '../types/toolCalls.js'
import { DataBoundaryError, type DataBoundaryErrorCode, type DataBoundaryMode, type DataTrust, type OutboundApproval, type OutboundGate, type OutboundRequestSummary, type OutboundVerdict } from './boundaryTypes.js'
import type { DisclosureLog } from './disclosureLog.js'
import { analyzeShellCommand, isReadOnlyInvocation } from './shellAnalysis.js'

export const DATA_POLICY_FILE = '.xerxes/data-policy.yaml'
export const DEFAULT_BOUNDARY_AGENT = 'default'
export const SUMMARY_MAX_BYTES_DEFAULT = 8000
/** What Hybrid led from the cloud writes: the cloud lead reads and writes no file here. */
export const HYBRID_BOUNDARY: Readonly<Record<string, unknown>> = Object.freeze({ private_paths: ['**'], cloud_results: 'summary', approve_outbound: 'off' })
/**
 * Beside it, unless the settings file says otherwise: local agents work in the person's own folder, as
 * they do in Local, and one reply carries about a page of text.
 */
export const HYBRID_BOUNDARY_DEFAULTS: Readonly<Record<string, unknown>> = Object.freeze({ read_only_inputs: false, output_dir: '.', summary_max_bytes: 3000 })
/** Replies of one local agent that a cloud model may get in all, as a multiple of what one reply may carry. */
const SUMMARY_REPLIES_PER_AGENT = 3

const MODES: readonly DataBoundaryMode[] = ['off', 'private', 'hybrid', 'cloud']
const APPROVALS: readonly OutboundApproval[] = ['off', 'first', 'every']
const BOUNDARY_KEYS = new Set(['approve_outbound', 'read_only_inputs', 'private_paths', 'output_dir', 'cloud_results', 'summary_max_bytes'])
const CLOUD_RESULTS: readonly CloudResults[] = ['withhold', 'summary']
const PROJECT_POLICY_KEYS = new Set(['private_paths', 'read_only_inputs'])
const MAX_PRIVATE_PATHS = 256, MAX_PATTERN_LENGTH = 1024, MAX_POLICY_BYTES = 64 * 1024

export type CloudResults = 'withhold' | 'summary'
export interface DataBoundaryConfig {
  readonly mode: DataBoundaryMode; readonly approveOutbound: OutboundApproval; readonly readOnlyInputs: boolean
  readonly privatePaths: readonly string[]; readonly outputDir: string; readonly cloudResults: CloudResults; readonly summaryMaxBytes: number
}
export interface DataBoundaryProject { readonly root: string; readonly readFile?: (path: string) => string | undefined }
export interface BoundaryTaintStore { mark(agentId: string, reason: string): void; isTainted(agentId: string): boolean }
export interface BoundaryToolVerdict { readonly disposition: Exclude<PermissionDisposition, 'allow'>; readonly reason: string; readonly code?: DataBoundaryErrorCode }
export interface BoundaryToolContext { readonly agentId?: string; readonly trust: DataTrust }
export interface SubagentResultContext { readonly childAgentId: string; readonly childTrust: DataTrust; readonly parentTrust: DataTrust; readonly parentAgentId?: string; readonly childAliases?: readonly string[] }
export interface TierSelectionContext { readonly requestedTrust: DataTrust; readonly tierTrust?: DataTrust; readonly parentTrust: DataTrust; readonly parentAgentId?: string }
export interface OutboundGatePorts { approve(summary: OutboundRequestSummary, signal?: AbortSignal): Promise<boolean>; readonly log: DisclosureLog }
export interface BoundaryPermissionPort {
  toolDisposition(call: Pick<ToolCall, 'function'>, agentId?: string): PermissionDisposition | undefined
  reason(call: Pick<ToolCall, 'function'>, agentId?: string): string | undefined
  instruction?(): string
}
export interface SubagentResultVerdict { readonly text: string; readonly withheld: boolean; readonly forwardedBytes?: number; readonly keptBytes?: number }

type Glob = InstanceType<typeof Bun.Glob>
interface CompiledPattern { readonly source: string; readonly absolute: boolean; readonly globs: readonly Glob[]; readonly base: string }
type ShellInput =
  | { readonly kind: 'argv'; readonly command: string; readonly args: readonly string[]; readonly workdir?: string; readonly stdin?: string }
  | { readonly kind: 'shell'; readonly text: string; readonly workdir?: string; readonly stdin?: string }
interface ShellSegment { readonly executable: string | undefined; readonly args: readonly string[] }

const SHELL_TOOLS = new Set(['exec_command', 'ExecuteShell', 'Bash', 'shell', 'pty_open', 'pty_write'])
const WRITE_TOOLS = new Set([
  'Write', 'WriteFile', 'write_file', 'Edit', 'FileEditTool', 'ApplyPatchTool', 'find_and_replace', 'MultiEdit',
  'AppendFile', 'NotebookEdit', 'NotebookEditTool', 'copy_file', 'move_file', 'delete_file', 'XlsxWriter', 'XlsxConvert', 'PdfWriter', 'generate_image',
])
const WRITE_TARGET_KEYS: Readonly<Record<string, readonly string[]>> = {
  XlsxWriter: ['path'], XlsxConvert: ['output_path'], PdfWriter: ['path'], copy_file: ['destination'], move_file: ['source', 'destination'], delete_file: ['path'], generate_image: ['output_path'],
}
const DIRECTORY_LIST_TOOLS = new Set(['ListDir', 'list_directory'])
const DATA_PROCESSOR_WRITE_OPERATIONS: Readonly<Record<string, string>> = { CSVProcessor: 'write', JSONProcessor: 'save' }
const OUTBOUND_CONTENT_TOOLS = new Set([
  'gmail_search', 'gmail_read', 'gmail_draft', 'gmail_send', 'calendar_list', 'calendar_create', 'calendar_update', 'calendar_delete',
  'APIClient', 'send_message', 'vision_analyze', 'text_to_speech', 'transcribe_audio', 'image_generate', 'generate_image',
  'WebScraper', 'RSSReader', 'URLAnalyzer', 'DuckDuckGoSearch', 'GoogleSearch',
  'web.open', 'web.click', 'web.search_query', 'web.image_query', 'web.weather', 'web.finance', 'web.sports',
  'AskAdvisor', 'mixture_of_agents', 'RemoteTriggerTool', 'ha_call_service',
])
const CONTENT_SEARCH_TOOLS = new Set(['GrepTool', 'Grep'])
const NAME_GLOB_TOOLS = new Set(['GlobTool', 'Glob'])
const PATH_KEYS = ['file_path', 'path', 'directory_path', 'directory', 'notebook_path', 'source', 'destination', 'output_path', 'repo_path', 'source_path'] as const
const SEARCH_EXECUTABLES = new Set(['rg', 'ag', 'ack', 'fd', 'find', 'tar', 'zip', 'rsync'])
const FOLD_CASE = process.platform === 'darwin' || process.platform === 'win32'

const isExternalCodeTool = (name: string): boolean => { const l = name.toLowerCase(); return l.startsWith('mcp__') || l.startsWith('mcp_') || l.startsWith('plugin_') }
const isDataProcessorWrite = (name: string, inputs: JsonObject): boolean => DATA_PROCESSOR_WRITE_OPERATIONS[name] !== undefined && inputs.operation === DATA_PROCESSOR_WRITE_OPERATIONS[name]

export function parseDataBoundaryConfig(runtime: Record<string, unknown>, env: Record<string, string | undefined>, project?: DataBoundaryProject): DataBoundaryConfig {
  const envMode = env.XERXES_DATA_BOUNDARY?.trim().toLowerCase()
  const mode = envMode ? oneOf('XERXES_DATA_BOUNDARY', envMode, MODES) : runtime.data_boundary === undefined ? 'off' : oneOf('data_boundary', runtime.data_boundary, MODES)
  const raw = runtime.boundary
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
  return Object.freeze({ mode, approveOutbound, readOnlyInputs, privatePaths: Object.freeze(unique), outputDir, cloudResults, summaryMaxBytes })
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

export class MemoryTaintStore implements BoundaryTaintStore {
  private readonly marks = new Map<string, string>()
  mark(agentId: string, reason: string): void { if (!this.marks.has(agentId)) this.marks.set(agentId, reason) }
  isTainted(agentId: string): boolean { return this.marks.has(agentId) }
  reason(agentId: string): string | undefined { return this.marks.get(agentId) }
}

export class DataBoundary {
  readonly config: DataBoundaryConfig
  readonly root: string
  private readonly taints: BoundaryTaintStore
  private readonly rootKey: string
  private readonly patterns: readonly CompiledPattern[]
  private readonly outputKey: string
  /** What each local agent has already sent to a cloud model: the last text, and how many bytes in all. */
  private readonly forwarded = new Map<string, { readonly last: string; readonly bytes: number }>()

  constructor(config: DataBoundaryConfig, root: string, taints: BoundaryTaintStore = new MemoryTaintStore()) {
    this.config = config; this.root = canonicalPath(resolve(root)); this.taints = taints
    this.rootKey = pathKey(this.root); this.patterns = config.privatePaths.map(p => compilePattern(p, this.root))
    this.outputKey = pathKey(canonicalPath(resolve(this.root, config.outputDir)))
  }

  get mode(): DataBoundaryMode { return this.config.mode }
  get enabled(): boolean { return this.config.mode !== 'off' }
  isTainted(agentId: string | undefined): boolean { return this.taints.isTainted(agentId ?? DEFAULT_BOUNDARY_AGENT) }
  markTainted(agentId: string | undefined, reason: string): void { this.taints.mark(agentId ?? DEFAULT_BOUNDARY_AGENT, reason) }

  isPrivatePath(path: string): boolean {
    if (!this.patterns.length || !path.trim()) return false
    const key = pathKey(canonicalPath(resolve(this.root, expandHome(path)))), relativeKey = insideKey(this.rootKey, key)
    for (const p of this.patterns) {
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
    if (this.config.mode === 'off') return undefined
    const name = call.function.name, inputs = call.function.arguments, agent = ctx.agentId ?? DEFAULT_BOUNDARY_AGENT
    if (this.config.mode === 'private' && ctx.trust === 'cloud') return deny('DATA_BOUNDARY_NO_LOCAL_ROUTE', `Data boundary is private: a cloud model may not run tools (${name}). Switch to a local provider profile.`)
    const verdicts: BoundaryToolVerdict[] = [], shell = shellInput(name, inputs)
    if (shell) { const v = this.shellVerdict(name, shell, ctx.trust, agent); if (v) verdicts.push(v) }
    else {
      const touched = this.privateTargets(name, inputs)
      if (touched !== undefined) {
        if (ctx.trust === 'cloud') verdicts.push(deny('DATA_BOUNDARY_DENIED', `Data boundary: ${name} would expose private data (${touched}) to a cloud model. Use a local agent for private files.`))
        else this.taints.mark(agent, `${name} touched ${touched}`)
      }
    }
    if (this.config.readOnlyInputs && (WRITE_TOOLS.has(name) || isDataProcessorWrite(name, inputs))) { const v = this.writeVerdict(name, inputs); if (v) verdicts.push(v) }
    if ((OUTBOUND_CONTENT_TOOLS.has(name) || isExternalCodeTool(name)) && this.taints.isTainted(agent)) {
      verdicts.push(prompt(`Data boundary: this agent has read private data, and ${name} sends its arguments to another host. Approve only if no private content is included.`))
    }
    return verdicts.find(v => v.disposition === 'deny') ?? verdicts[0]
  }

  filterSubagentResult(text: string, ctx: SubagentResultContext): SubagentResultVerdict {
    if (this.config.mode === 'off') return { text, withheld: false }
    if (![ctx.childAgentId, ...(ctx.childAliases ?? [])].some(k => k && this.taints.isTainted(k))) return { text, withheld: false }
    if (ctx.parentTrust === 'cloud' && this.config.cloudResults === 'summary') {
      const before = this.forwarded.get(ctx.childAgentId) ?? { last: '', bytes: 0 }, left = this.config.summaryMaxBytes * SUMMARY_REPLIES_PER_AGENT - before.bytes
      const full = utf8Prefix(text, this.config.summaryMaxBytes)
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

  leadInstruction(trust: DataTrust): string {
    if (this.config.mode !== 'hybrid' || trust !== 'cloud' || !this.patterns.length) return ''
    const results = this.config.cloudResults === 'summary'
      ? `Their replies reach you cut to ${this.config.summaryMaxBytes} bytes, so ask for results, not contents.`
      : 'Their replies are withheld from you once they read private files, so have them write every result to a file in the output folder and confirm only that they finished.'
    return [
      '# Data boundary: you lead, local agents do the file work',
      `You run on a cloud model. These paths stay on this machine and you cannot read, search or run commands on them: ${this.config.privatePaths.join(', ')}.`,
      'Hand every step that touches them to local agents (AgentTool or SpawnAgents with a local intelligence tier). Give each one a complete brief: which files, the exact output path and format, and the checks to run before reporting. Tell them to keep names, labels and IDs as the input spells them.',
      'Local agents have a small context window and are slow. Give each one a small piece (a few files, or one calculation), and tell it to work on data files with a script (python3) that prints only short results, never reading a whole data file into its own context. Python here may lack openpyxl and pandas: have it convert an .xlsx input to CSV with XlsxConvert first, and a CSV result to .xlsx the same way, so scripts need only the standard library.',
      'Wait at most a few minutes at a time. If an agent is still busy, read its progress; if it repeats itself or stalls, stop it and send the work again in smaller pieces with a sharper brief.',
      `Ask them to reply with what you need to decide: row counts, totals, check results and the paths they wrote. ${results}`,
      'You know the files only from what local agents report. Never state a fact about them that no agent reported, such as how the input spells a value, which currency or unit it uses, or why an output looks as it does; ask a local agent to check it, or say you do not know.',
      this.config.readOnlyInputs
        ? `Have them write outputs, scripts and scratch files under ${this.config.outputDir}/ (inputs are read-only). Finish only after a local agent has checked each output against the task.`
        : 'They may create files, and change the ones the person asked to change. Have them save results in the folder of the chat, next to the files they came from, under a clear name, and keep scripts and scratch files in the system temporary folder. Never have them replace or delete a file the person did not ask to change. Finish only after a local agent has checked each output against the task, and name the finished files in your answer.',
    ].join('\n')
  }

  assertTierAllowed(ctx: TierSelectionContext): void {
    if (this.config.mode === 'off' || ctx.requestedTrust !== 'cloud') return
    if (this.config.mode === 'private') throw new DataBoundaryError('DATA_BOUNDARY_NO_LOCAL_ROUTE', 'Data boundary is private: a cloud-trust model or profile cannot be selected. Choose a local profile.')
    if (ctx.tierTrust === 'local') throw new DataBoundaryError('DATA_BOUNDARY_TIER_LOCKED', 'Data boundary: this intelligence tier runs locally; an explicit cloud model or profile cannot override it. Omit model/provider_profile or pick a local one.')
    if (ctx.parentTrust === 'local' && ctx.parentAgentId !== undefined && this.taints.isTainted(ctx.parentAgentId)) throw new DataBoundaryError('DATA_BOUNDARY_TIER_LOCKED', 'Data boundary: this agent has read private data, so it cannot hand work to a cloud-trust model. Use a local model for the subagent.')
  }

  outboundGate(ports: OutboundGatePorts): OutboundGate {
    const config = this.config, approved = new Set<string>(), pending = new Map<string, Promise<boolean>>(), sent: OutboundVerdict = { allow: true, decision: 'sent' }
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

  private privateTargets(name: string, inputs: JsonObject): string | undefined {
    for (const k of PATH_KEYS) { const v = inputs[k]; if (typeof v === 'string' && v.trim() && this.isPrivatePath(v)) return v }
    if (name === 'ApplyPatchTool' && typeof inputs.patch === 'string' && inputs.patch.trim()) {
      for (const c of inspectPatchTargets(inputs.patch).allPaths) if (this.isPrivatePath(c)) return c
    }
    if (name === 'PdfWriter') {
      // Images named in inline markdown/html are read and embedded. For source_path only the document's own path (PATH_KEYS) is seen here.
      for (const key of ['markdown', 'html'] as const) {
        const text = inputs[key]
        if (typeof text === 'string') for (const p of documentImagePaths(text)) if (this.isPrivatePath(p)) return p
      }
    }
    if (name === 'FileOutlineTool' && typeof inputs.file_path === 'string' && inputs.file_path.trim()) {
      const t = inputs.file_path.trim()
      if (/[*?[{]/.test(t)) { const p = literalPrefix(t); if (p && this.isPrivatePath(p)) return p; if (this.overlapsPrivate(p || '.')) return `${t} overlaps private paths` }
      else if (isDirectory(resolve(this.root, expandHome(t))) && this.overlapsPrivate(t)) return `${t} contains private paths`
    }
    if (Array.isArray(inputs.files)) {
      const repoBase = typeof inputs.repo_path === 'string' && inputs.repo_path.trim() ? inputs.repo_path : '.'
      for (const e of inputs.files) if (typeof e === 'string' && e.trim() && (this.isPrivatePath(e) || this.isPrivatePath(join(repoBase, e)))) return e
    }
    if (DIRECTORY_LIST_TOOLS.has(name) && inputs.recursive === true) {
      const raw = typeof inputs.directory_path === 'string' && inputs.directory_path.trim() ? inputs.directory_path : typeof inputs.directory === 'string' && inputs.directory.trim() ? inputs.directory : '.'
      if (this.overlapsPrivate(raw)) return `${raw} contains private paths`
    }
    if (CONTENT_SEARCH_TOOLS.has(name)) { const s = typeof inputs.path === 'string' && inputs.path.trim() ? inputs.path : '.'; if (this.overlapsPrivate(s)) return `${s} contains private paths` }
    if (NAME_GLOB_TOOLS.has(name) && typeof inputs.pattern === 'string') {
      const base = typeof inputs.path === 'string' && inputs.path.trim() ? inputs.path : '.', p = literalPrefix(inputs.pattern)
      if (p && this.isPrivatePath(join(base, p))) return join(base, p)
    }
    return undefined
  }

  private shellVerdict(name: string, shell: ShellInput, trust: DataTrust, agent: string): BoundaryToolVerdict | undefined {
    const workdir = resolve(this.root, expandHome(shell.workdir ?? '.'))
    let readOnly: boolean, unresolved = false, segments: readonly ShellSegment[], tokens: string[]
    if (shell.kind === 'argv') {
      readOnly = isReadOnlyInvocation(shell.command, shell.args); segments = [{ executable: basename(shell.command).toLowerCase(), args: shell.args }]
      tokens = [shell.command, ...shell.args].flatMap(shellTokens)
    } else {
      const a = analyzeShellCommand(shell.text); readOnly = a.verdict === 'safe'; unresolved = a.verdict === 'unresolved'
      segments = a.segments.map(s => ({ executable: s.executable, args: s.args })); tokens = shellTokens(shell.text)
    }
    if (shell.stdin !== undefined) { readOnly = false; tokens = [...tokens, ...shellTokens(shell.stdin)] }
    const ref = this.shellPrivateReference(tokens, segments, workdir)
    if (ref !== undefined) {
      if (trust === 'cloud') return deny('DATA_BOUNDARY_DENIED', `Data boundary: ${name} references a private path (${ref}) and this agent runs on a cloud model.`)
      this.taints.mark(agent, `${name} referenced ${ref}`); return prompt(`Data boundary: ${name} references a private path (${ref}); confirm before it runs.`)
    }
    if (unresolved) {
      if (trust === 'local' && this.patterns.length) this.taints.mark(agent, `${name} ran a command the boundary cannot resolve`)
      return prompt(`Data boundary: ${name} uses shell constructs that cannot be checked statically (substitution, backticks, process substitution); confirm before it runs.`)
    }
    return readOnly ? undefined : prompt(`Data boundary: ${name} is not a read-only command; confirm before it runs.`)
  }

  private shellPrivateReference(tokens: readonly string[], segments: readonly ShellSegment[], workdir: string): string | undefined {
    if (!this.patterns.length) return undefined
    if (this.isPrivatePath(workdir)) return workdir
    for (const token of tokens) {
      if (!token || token.startsWith('-') || token.includes('://')) continue
      if (/[*?[{]/.test(token)) {
        const prefix = literalPrefix(token)
        if (prefix && this.isPrivatePath(resolve(workdir, expandHome(prefix)))) return token
        try { const g = new Bun.Glob(pathKey(resolve(workdir, expandHome(token)))); if (this.patterns.some(p => g.match(p.base))) return token } catch { /* ignore invalid glob */ }
      } else if (this.isPrivatePath(resolve(workdir, expandHome(token)))) return token
    }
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
      if (this.isPrivatePath(abs)) return deny('DATA_BOUNDARY_READ_ONLY', `Data boundary: ${name} may not write into private path ${c}; write into ${this.config.outputDir}/.`)
      if (existsSync(abs)) return deny('DATA_BOUNDARY_READ_ONLY', `Data boundary: inputs are read-only; ${name} may not modify existing file ${c}. Write new files, or write into ${this.config.outputDir}/.`)
    }
    return undefined
  }
}

export function boundaryPermissionPort(boundary: DataBoundary, trustOf: (agentId?: string) => DataTrust): BoundaryPermissionPort {
  const ctx = (agentId?: string): BoundaryToolContext => ({ ...(agentId === undefined ? {} : { agentId }), trust: trustOf(agentId) })
  return { toolDisposition: (c, id) => boundary.toolDisposition(c, ctx(id)), reason: (c, id) => boundary.toolVerdict(c, ctx(id))?.reason, instruction: () => boundary.leadInstruction(trustOf()) }
}

export function subagentBoundaryPort(boundary: DataBoundary, trust: DataTrust, taskId: string): BoundaryPermissionPort {
  const ctx: BoundaryToolContext = { agentId: taskId, trust }
  const verdict = (c: Pick<ToolCall, 'function'>) => { const j = boundary.toolVerdict(c, ctx); return j?.disposition === 'prompt' && trust === 'local' ? undefined : j }
  return { toolDisposition: c => verdict(c)?.disposition, reason: c => verdict(c)?.reason }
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
const strField = (v: unknown): string | undefined => (typeof v === 'string' ? v : undefined)

function shellInput(name: string, inputs: JsonObject): ShellInput | undefined {
  if (!SHELL_TOOLS.has(name)) return undefined
  const workdir = strField(inputs.workdir) ?? strField(inputs.cwd), where = workdir === undefined ? {} : { workdir }
  if (name === 'exec_command') {
    const command = (strField(inputs.cmd) ?? strField(inputs.command))?.trim()
    if (!command) return undefined
    const extra = { ...where, ...(typeof inputs.stdin === 'string' ? { stdin: inputs.stdin } : {}) }, args = inputs.args
    if (Array.isArray(args) && args.every(v => typeof v === 'string')) return { kind: 'argv', command, args: args as string[], ...extra }
    return args !== undefined || /\s|[;&|`$()<>]/.test(command) ? { kind: 'shell', text: command, ...extra } : { kind: 'argv', command, args: [], ...extra }
  }
  const text = name === 'pty_write' ? strField(inputs.chars) : strField(inputs.command) ?? strField(inputs.cmd)
  return text?.trim() ? { kind: 'shell', text, ...where } : undefined
}

function isRecursiveSearch(seg: ShellSegment): boolean {
  const ex = seg.executable?.toLowerCase()
  if (!ex) return false
  if (SEARCH_EXECUTABLES.has(ex)) return true
  if (ex === 'grep' || ex === 'egrep' || ex === 'fgrep') return seg.args.some(a => a === '--recursive' || a.startsWith('--dereference-recursive') || /^-[A-Za-z]*[rR]/.test(a) || a === '-d' || a.startsWith('--directories=recurse'))
  if (ex === 'git') return seg.args[0] === 'grep' || seg.args[0] === 'archive'
  return ex === 'cp' && seg.args.some(a => /^-[A-Za-z]*[rRa]/.test(a) || a === '--recursive' || a === '--archive')
}

const shellTokens = (text: string): string[] => text.split(/[\s;&|<>()`'"=,${}]+/).filter(Boolean)
function literalPrefix(pattern: string): string {
  const i = pattern.search(/[*?[{]/)
  if (i < 0) return pattern
  const head = pattern.slice(0, i)
  return !head ? '' : head.endsWith('/') ? head.slice(0, -1) : dirname(head) === '.' ? '' : dirname(head)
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

function canonicalPath(path: string): string {
  const missing: string[] = []
  let cur = resolve(path)
  for (;;) {
    try { return join(realpathSync.native(cur), ...[...missing].reverse()) }
    catch { const p = dirname(cur); if (p === cur) return resolve(path); missing.push(basename(cur)); cur = p }
  }
}

const toPosix = (v: string): string => (sep === '/' ? v : v.split(sep).join('/'))
const fold = (v: string): string => (FOLD_CASE ? v.toLowerCase() : v)
const pathKey = (p: string): string => fold(toPosix(p))
const insideKey = (root: string, key: string): string | undefined => key === root ? '' : key.startsWith(root.endsWith('/') ? root : `${root}/`) ? key.slice(root.endsWith('/') ? root.length : root.length + 1) : undefined
const isAncestorOrEqual = (a: string, p: string): boolean => insideKey(a, p) !== undefined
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
