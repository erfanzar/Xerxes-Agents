// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { constants } from 'node:fs'
import { open, realpath } from 'node:fs/promises'
import { pathToFileURL } from 'node:url'
import { isRecord } from '../core/parse.js'
import type { LspAdapter, LspRequest } from '../tools/claudeTools/search.js'
import { WorkspacePathResolver } from '../tools/pathSafety.js'
import { LspConnection, type LspConnectionOptions } from './connection.js'

export interface LspConnectionPort { readonly connected: boolean; request(method: string, params?: unknown, signal?: AbortSignal): Promise<unknown>; notify(method: string, params?: unknown): Promise<void>; close(): Promise<void> }
export interface LspHostOptions extends Omit<LspConnectionOptions, 'onNotification' | 'onRequest'> { readonly languageId: string; readonly connectionFactory?: (options: LspConnectionOptions) => LspConnectionPort; readonly configuration?: Readonly<Record<string, unknown>> }
export interface LspCompletionItem { readonly label: string; readonly kind?: number; readonly detail?: string; readonly documentation?: string; readonly insertText: string; readonly replace?: { readonly start: number; readonly end: number }; readonly sortText?: string }
export const LSP_COMPLETION_LIMIT = 100
interface Document { text: string; version: number; diagnostics?: unknown[]; diagnosticError?: string }
const METHODS = { definition: ['textDocument/definition', 'definitionProvider'], references: ['textDocument/references', 'referencesProvider'], hover: ['textDocument/hover', 'hoverProvider'], symbols: ['textDocument/documentSymbol', 'documentSymbolProvider'] } as const
const utf8 = new TextDecoder('utf-8', { fatal: true }), cancelled = (msg = 'LSP request cancelled') => new DOMException(msg, 'AbortError')
const isPos = (v: unknown): v is { line: number; character: number } => isRecord(v) && Number.isSafeInteger(v.line) && Number.isSafeInteger(v.character) && Number(v.line) >= 0 && Number(v.character) >= 0
export function raceAbort<T>(promise: Promise<T>, signal?: AbortSignal): Promise<T> {
  if (!signal) return promise
  if (signal.aborted) return Promise.reject(cancelled())
  return new Promise((resolve, reject) => { const abort = () => reject(cancelled()); signal.addEventListener('abort', abort, { once: true }); promise.then(resolve, reject).finally(() => signal.removeEventListener('abort', abort)) })
}

/** One explicitly configured language server, scoped to one canonical workspace. */
export class LspHost implements LspAdapter {
  private connection!: LspConnectionPort; private capabilities: Record<string, unknown> = {}
  private readonly documents = new Map<string, Document>(); private readonly diagnosticWaiters = new Map<string, () => void>()
  private sequence = 0; private queue: Promise<void> = Promise.resolve(); private pending = 0; private closed = false; private syncKind = 0
  private readonly paths: WorkspacePathResolver
  private constructor(root: string, private readonly languageId: string) { this.paths = new WorkspacePathResolver(root) }

  static async start(options: LspHostOptions, signal?: AbortSignal): Promise<LspHost> {
    if (signal?.aborted) throw cancelled('LSP initialization cancelled')
    if (!options.languageId.trim() || options.languageId.length > 128) throw new Error('Configure an LSP language ID')
    const root = await realpath(options.cwd); if (signal?.aborted) throw cancelled('LSP initialization cancelled')
    const host = new LspHost(root, options.languageId), rootUri = pathToFileURL(root).href
    host.connection = (options.connectionFactory ?? (c => new LspConnection(c)))({
      command: options.command, cwd: root, ...(options.args ? { args: options.args } : {}), ...(options.env ? { env: options.env } : {}), ...(options.timeoutMs ? { timeoutMs: options.timeoutMs } : {}),
      onNotification: (m, p) => host.notification(m, p),
      onRequest: (m, p) => m === 'workspace/configuration' ? { result: (isRecord(p) && Array.isArray(p.items) ? p.items : []).map(i => (isRecord(i) && typeof i.section === 'string' ? options.configuration?.[i.section] : undefined) ?? {}) } : m === 'window/workDoneProgress/create' || m === 'client/registerCapability' || m === 'client/unregisterCapability' ? { result: null } : undefined,
    })
    try {
      const result = await host.connection.request('initialize', { processId: process.pid, rootUri, workspaceFolders: [{ uri: rootUri, name: root.split(/[\\/]/).at(-1) }], capabilities: { general: { positionEncodings: ['utf-16'] }, workspace: { configuration: true, workspaceFolders: true }, textDocument: { synchronization: { dynamicRegistration: false }, publishDiagnostics: { versionSupport: true }, completion: { completionItem: { snippetSupport: false, documentationFormat: ['plaintext', 'markdown'] }, contextSupport: true } } } }, signal)
      if (!isRecord(result) || !isRecord(result.capabilities)) throw new Error('Language server returned invalid initialization capabilities')
      host.capabilities = result.capabilities
      if (host.capabilities.positionEncoding !== undefined && host.capabilities.positionEncoding !== 'utf-16') throw new Error('Language server must support UTF-16 positions')
      const sync = host.capabilities.textDocumentSync
      host.syncKind = typeof sync === 'number' ? sync : isRecord(sync) && sync.openClose === true && typeof sync.change === 'number' ? sync.change : 0
      if (host.syncKind !== 1 && host.syncKind !== 2) throw new Error('Language server must support document open/change synchronization')
      await host.connection.notify('initialized', {})
      if (signal?.aborted) throw cancelled('LSP initialization cancelled')
      return host
    } catch (error) { await host.connection.close(); throw error }
  }
  get connected(): boolean { return !this.closed && this.connection.connected }
  async execute(req: LspRequest, signal?: AbortSignal): Promise<unknown> {
    this.assertReady(signal)
    if (!Object.hasOwn(METHODS, req.action) && req.action !== 'diagnostics') throw new Error('Unsupported LSP action; use definition, references, hover, symbols or diagnostics')
    this.assertPos(req.line, req.character)
    if (req.diagnosticsWaitMs !== undefined && (!Number.isSafeInteger(req.diagnosticsWaitMs) || req.diagnosticsWaitMs < 0 || req.diagnosticsWaitMs > 5000)) throw new Error('LSP diagnostics wait must be 0–5000 milliseconds')
    return this.enqueue(signal, async () => {
      const path = await this.paths.resolve(req.filePath), text = await readDocument(path); if (signal?.aborted) throw cancelled()
      const uri = pathToFileURL(path).href, doc = await this.syncDoc(uri, text)
      if (req.action === 'diagnostics') {
        const assertDiag = () => { if (signal?.aborted) throw cancelled(); if (!this.connected) throw new Error('Language server unavailable during diagnostics') }
        await this.waitForDiagnostics(uri, doc, req.diagnosticsWaitMs ?? 0, signal); assertDiag()
        if (text !== await readDocument(await this.paths.resolve(path))) throw new Error('Document changed during diagnostics; retry against the current version')
        assertDiag(); return { uri, version: doc.version, fresh: doc.diagnostics !== undefined, diagnostics: doc.diagnostics ?? [], ...(doc.diagnostics === undefined ? { reason: doc.diagnosticError ?? 'No diagnostics published for this document version yet' } : {}) }
      }
      const [method, cap] = METHODS[req.action as keyof typeof METHODS]
      if (this.capabilities[cap] !== true && !isRecord(this.capabilities[cap])) throw new Error(`Language server does not support ${req.action}`)
      if (req.action !== 'symbols') this.assertPos(req.line, req.character, text)
      const result = await this.connection.request(method, { textDocument: { uri }, ...(req.action === 'symbols' ? {} : { position: { line: req.line, character: req.character } }), ...(req.action === 'references' ? { context: { includeDeclaration: true } } : {}) }, signal)
      if (signal?.aborted) throw cancelled()
      if (this.closed || text !== await readDocument(await this.paths.resolve(path))) throw new Error('Document or language-server state changed during navigation; retry against the current version')
      return result
    })
  }
  async complete(req: { readonly filePath: string; readonly text: string; readonly line: number; readonly character: number }, signal?: AbortSignal): Promise<{ readonly items: readonly LspCompletionItem[]; readonly incomplete: boolean }> {
    this.assertReady(signal); if (!this.capabilities.completionProvider) throw new Error('Language server does not support completion')
    if (typeof req.text !== 'string' || req.text.length > 1_048_576) throw new Error('Completion text exceeds 1 MiB')
    this.assertPos(req.line, req.character, req.text)
    return this.enqueue(signal, async () => {
      const uri = pathToFileURL(await this.paths.resolve(req.filePath)).href; await this.syncDoc(uri, req.text)
      return completionItems(await this.connection.request('textDocument/completion', { textDocument: { uri }, position: { line: req.line, character: req.character }, context: { triggerKind: 1 } }, signal), req.line)
    })
  }
  async close(): Promise<void> { this.closed = true; for (const wake of this.diagnosticWaiters.values()) wake(); this.diagnosticWaiters.clear(); this.documents.clear(); await this.connection.close() }
  private assertReady(signal?: AbortSignal): void { if (!this.connected) throw new Error('Language server unavailable; restart its host'); if (signal?.aborted) throw cancelled() }
  private assertPos(line: number, character: number, text?: string): void {
    if (!Number.isSafeInteger(line) || !Number.isSafeInteger(character) || line < 0 || character < 0) throw new Error('LSP positions must be nonnegative integers')
    if (text !== undefined) { const lines = text.split('\n'); if (line >= lines.length || character > lines[line]!.replace(/\r$/, '').length) throw new Error('LSP position is outside the document') }
  }
  private enqueue<T>(signal: AbortSignal | undefined, work: () => Promise<T>): Promise<T> {
    if (this.pending >= 32) throw new Error('Language server workspace queue is full')
    this.pending++; const op = this.queue.then(() => { this.assertReady(signal); return work() }).finally(() => { this.pending-- })
    this.queue = op.then(() => {}, () => {}); return raceAbort(op, signal)
  }
  private async syncDoc(uri: string, text: string): Promise<Document> {
    const old = this.documents.get(uri); if (old && old.text === text) return old
    if (this.sequence >= 2_147_483_647) throw new Error('LSP document version limit reached; restart its host')
    const version = ++this.sequence
    if (!old && this.documents.size >= 32) { const oldest = this.documents.keys().next().value!; await this.connection.notify('textDocument/didClose', { textDocument: { uri: oldest } }); this.documents.delete(oldest) }
    const doc: Document = { text, version }; this.documents.set(uri, doc)
    try { await this.connection.notify(old ? 'textDocument/didChange' : 'textDocument/didOpen', old ? { textDocument: { uri, version }, contentChanges: [{ text }] } : { textDocument: { uri, version, languageId: this.languageId, text } }); return doc }
    catch (error) { this.documents.delete(uri); this.closed = true; await this.connection.close(); throw error }
  }
  private waitForDiagnostics(uri: string, doc: Document, ms: number, signal?: AbortSignal): Promise<void> {
    if (!ms || doc.diagnostics !== undefined || doc.diagnosticError || signal?.aborted || this.closed) return Promise.resolve()
    return new Promise(resolve => {
      const finish = () => { clearTimeout(timer); signal?.removeEventListener('abort', finish); if (this.diagnosticWaiters.get(uri) === finish) this.diagnosticWaiters.delete(uri); resolve() }
      const timer = setTimeout(finish, ms); this.diagnosticWaiters.set(uri, finish); signal?.addEventListener('abort', finish, { once: true }); if (signal?.aborted) finish()
    })
  }
  private notification(method: string, params: unknown): void {
    if (method !== 'textDocument/publishDiagnostics' || !isRecord(params) || typeof params.uri !== 'string') return
    const doc = this.documents.get(params.uri); if (!doc || params.version !== doc.version) return
    this.diagnosticWaiters.get(params.uri)?.()
    if (!Array.isArray(params.diagnostics) || params.diagnostics.length > 1000) { doc.diagnosticError = 'Invalid or oversized diagnostics response'; delete doc.diagnostics; return }
    const diagnostics: unknown[] = []
    for (const i of params.diagnostics) {
      if (!isRecord(i) || typeof i.message !== 'string' || !isRecord(i.range) || !isPos(i.range.start) || !isPos(i.range.end) || i.range.end.line < i.range.start.line || (i.range.end.line === i.range.start.line && i.range.end.character < i.range.start.character)) { doc.diagnosticError = 'Malformed diagnostics response'; delete doc.diagnostics; return }
      diagnostics.push({ message: i.message.slice(0, 8192), range: { start: { line: i.range.start.line, character: i.range.start.character }, end: { line: i.range.end.line, character: i.range.end.character } }, ...(typeof i.severity === 'number' && [1, 2, 3, 4].includes(i.severity) ? { severity: i.severity } : {}) })
    }
    doc.diagnostics = diagnostics; delete doc.diagnosticError
  }
}
/** Normalize a CompletionList / CompletionItem[] into at most LSP_COMPLETION_LIMIT editor items. */
export function completionItems(result: unknown, line: number): { readonly items: readonly LspCompletionItem[]; readonly incomplete: boolean } {
  const raw = Array.isArray(result) ? result : isRecord(result) && Array.isArray(result.items) ? result.items : [], incomplete = isRecord(result) && result.isIncomplete === true
  const clip = (v: unknown, n: number) => typeof v === 'string' && v ? v.slice(0, n) : undefined, items: LspCompletionItem[] = []
  for (const i of raw) {
    if (!isRecord(i) || typeof i.label !== 'string' || !i.label) continue
    const edit = isRecord(i.textEdit) ? i.textEdit : undefined, range = edit && isRecord(edit.range) ? edit.range : edit && isRecord(edit.replace) ? edit.replace : undefined
    const replace = range && isPos(range.start) && isPos(range.end) && range.start.line === line && range.end.line === line ? { start: range.start.character, end: range.end.character } : undefined
    const detail = clip(i.detail, 512), documentation = clip(typeof i.documentation === 'string' ? i.documentation : isRecord(i.documentation) ? i.documentation.value : undefined, 4096), sortText = clip(i.sortText, 256)
    items.push({ label: i.label.slice(0, 256), insertText: (edit && typeof edit.newText === 'string' ? edit.newText : typeof i.insertText === 'string' ? i.insertText : i.label).slice(0, 4096), ...(typeof i.kind === 'number' && Number.isSafeInteger(i.kind) ? { kind: i.kind } : {}), ...(detail ? { detail } : {}), ...(documentation ? { documentation } : {}), ...(replace ? { replace } : {}), ...(sortText ? { sortText } : {}) })
  }
  items.sort((a, b) => (a.sortText ?? a.label).localeCompare(b.sortText ?? b.label))
  return { items: items.slice(0, LSP_COMPLETION_LIMIT), incomplete: incomplete || items.length > LSP_COMPLETION_LIMIT }
}
async function readDocument(path: string): Promise<string> {
  const file = await open(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK)
  try {
    if (!(await file.stat()).isFile()) throw new Error('LSP document must be a regular file')
    const buf = Buffer.alloc(1_048_577); let size = 0
    while (size < buf.length) { const { bytesRead } = await file.read(buf, size, buf.length - size, null); if (!bytesRead) break; size += bytesRead }
    if (size > 1_048_576) throw new Error('LSP document exceeds 1 MiB')
    try { return utf8.decode(buf.subarray(0, size)) } catch { throw new Error('LSP document is not valid UTF-8') }
  } finally { await file.close() }
}
