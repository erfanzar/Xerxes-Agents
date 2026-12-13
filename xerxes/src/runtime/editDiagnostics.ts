// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { isAbsolute, join, resolve } from 'node:path'
import { analyzeWorkspaceChanges, changedWorkspacePaths, defaultCommandRunner, formatChangeGuardNotification, type CommandRunner } from './changeGuard.js'
import { localOnlyActive } from './localOnly.js'

const MAX_REPORT_CHARS = 3000, MAX_FILES_REPORTED = 8, MAX_DIAGNOSTICS_PER_FILE = 5, MAX_MESSAGE_CHARS = 220, MAX_INSTANCES = 64, SEPARATOR = '\u001f'

export type DiagnosticSeverity = 'error' | 'warning'
export interface DiagnosticRange { readonly startLine: number; readonly startColumn: number; readonly endLine: number; readonly endColumn: number }
export interface Diagnostic { readonly severity: DiagnosticSeverity; readonly source: string; readonly code: string; readonly range: DiagnosticRange; readonly message: string }
export interface CheckerSpec { readonly source: string; readonly command: readonly string[] }
export interface EditDiagnosticsOptions {
  readonly checker?: CheckerSpec; readonly commandRunner?: CommandRunner; readonly fileExists?: (path: string) => boolean
  readonly includeWorkspaceRisk?: boolean; readonly maxReportChars?: number
}
export interface FileDiagnostics { readonly diagnostics: readonly Diagnostic[]; readonly path: string }
export interface EditDiagnosticsReport { readonly checkerSource: string; readonly files: readonly FileDiagnostics[]; readonly text: string; readonly truncated: boolean }
export interface FormatEditDiagnosticsOptions { readonly cwd: string; readonly maxChars?: number; readonly source: string; readonly suffix?: string }

const CHECKERS: readonly { readonly marker: string; readonly spec: CheckerSpec }[] = [
  { marker: 'tsconfig.json', spec: { source: 'tsc', command: ['bunx', 'tsc', '--noEmit', '--pretty', 'false', '-p', 'tsconfig.json'] } },
  { marker: 'pyproject.toml', spec: { source: 'ruff', command: ['ruff', 'check', '--output-format', 'concise', '.'] } },
  { marker: 'Cargo.toml', spec: { source: 'cargo', command: ['cargo', 'check', '--quiet', '--message-format', 'short'] } },
]
const EMPTY_REPORT: EditDiagnosticsReport = Object.freeze({ checkerSource: '', files: Object.freeze([]), text: '', truncated: false })

function localOnlyCommand(command: readonly string[]): readonly string[] {
  if (!localOnlyActive()) return command
  if (command[0] === 'bunx') return ['bunx', '--no-install', ...command.slice(1)]
  return command[0] === 'cargo' ? [...command, '--offline'] : command
}

export function detectChecker(cwd: string, fileExists: (path: string) => boolean = existsSync): CheckerSpec | undefined {
  return CHECKERS.find(c => fileExists(join(cwd, c.marker)))?.spec
}

/** Turn-scoped checker-output differ over absolute path -> diagnostic identity -> diagnostic. */
export class EditDiagnostics {
  readonly cwd: string
  readonly checker: CheckerSpec | undefined
  #baseline = new Map<string, Map<string, Diagnostic>>()
  #baselineCapture: Promise<void> | undefined
  #captured = false
  #runner: CommandRunner
  #includeWorkspaceRisk: boolean
  #maxReportChars: number
  #tracked = new Set<string>()

  constructor(cwd: string, options: EditDiagnosticsOptions = {}) {
    this.cwd = cwd
    this.checker = options.checker ?? detectChecker(cwd, options.fileExists ?? existsSync)
    this.#runner = options.commandRunner ?? defaultCommandRunner
    this.#includeWorkspaceRisk = options.includeWorkspaceRisk ?? true
    this.#maxReportChars = options.maxReportChars ?? MAX_REPORT_CHARS
  }

  get trackedPaths(): readonly string[] { return [...this.#tracked].sort((a, b) => a.localeCompare(b)) }

  begin(): void {
    if (!this.#baselineCapture && this.checker) {
      this.#baselineCapture = this.#runChecker().then(p => { if (p) { this.#baseline = p; this.#captured = true } })
    }
  }

  async noteFileWillChange(path: string): Promise<void> {
    this.#tracked.add(isAbsolute(path) ? resolve(path) : resolve(this.cwd, path))
    this.begin()
    await this.#baselineCapture
  }

  reset(): void { this.#baseline = new Map(); this.#baselineCapture = undefined; this.#captured = false; this.#tracked.clear() }

  async report(): Promise<EditDiagnosticsReport> {
    if (!this.checker || !this.#baselineCapture) return EMPTY_REPORT
    await this.#baselineCapture
    if (!this.#captured) return EMPTY_REPORT
    const tracked = this.#tracked.size ? this.trackedPaths
      : (await changedWorkspacePaths(this.cwd, { commandRunner: this.#runner }))
        .map(p => (isAbsolute(p) ? resolve(p) : resolve(this.cwd, p))).sort((a, b) => a.localeCompare(b))
    if (!tracked.length) return EMPTY_REPORT
    const current = await this.#runChecker()
    if (!current) return EMPTY_REPORT

    const files: FileDiagnostics[] = []
    for (const path of tracked) {
      const after = current.get(path)
      if (!after) continue
      const before = this.#baseline.get(path)
      const added = [...after].filter(([key]) => !before?.has(key)).map(([, d]) => d)
      if (added.length) files.push({ path, diagnostics: added })
    }
    this.#baseline = current; this.#tracked.clear()
    if (!files.length) return { ...EMPTY_REPORT, checkerSource: this.checker.source }
    const riskReport = this.#includeWorkspaceRisk ? await analyzeWorkspaceChanges(this.cwd, { commandRunner: this.#runner }) : undefined
    const risk = riskReport?.shouldNotify ? formatChangeGuardNotification(riskReport) : ''
    const formatted = formatEditDiagnostics(files, { cwd: this.cwd, maxChars: this.#maxReportChars, source: this.checker.source, suffix: risk })
    return { checkerSource: this.checker.source, files, text: formatted.text, truncated: formatted.truncated }
  }

  async #runChecker(): Promise<Map<string, Map<string, Diagnostic>> | undefined> {
    if (!this.checker) return undefined
    try {
      const res = await this.#runner(localOnlyCommand(this.checker.command), { cwd: this.cwd })
      return parseDiagnostics(`${res.stdout}\n${res.stderr ?? ''}`, this.checker.source, this.cwd)
    } catch { return undefined }
  }
}

export function formatEditDiagnostics(files: readonly FileDiagnostics[], options: FormatEditDiagnosticsOptions): { readonly text: string; readonly truncated: boolean } {
  if (!files.length) return { text: '', truncated: false }
  const maxChars = options.maxChars ?? MAX_REPORT_CHARS, total = files.reduce((sum, f) => sum + f.diagnostics.length, 0)
  const shown = files.slice(0, MAX_FILES_REPORTED), base = resolve(options.cwd)
  const lines = [`[${options.source}] ${total} new problem(s) in ${files.length} file(s) changed this turn:`]
  let truncated = files.length > shown.length
  for (const file of shown) {
    const rel = file.path.startsWith(`${base}/`) ? file.path.slice(base.length + 1) : file.path
    for (const d of file.diagnostics.slice(0, MAX_DIAGNOSTICS_PER_FILE)) {
      lines.push(`${rel}:${d.range.startLine}:${d.range.startColumn} ${d.severity}${d.code ? ` ${d.code}` : ''}: ${truncate(d.message, MAX_MESSAGE_CHARS)}`)
    }
    if (file.diagnostics.length > MAX_DIAGNOSTICS_PER_FILE) { truncated = true; lines.push(`  +${file.diagnostics.length - MAX_DIAGNOSTICS_PER_FILE} more in ${rel}`) }
  }
  if (files.length > shown.length) lines.push(`  +${files.length - shown.length} more file(s)`)
  if (options.suffix) lines.push('', options.suffix)
  let text = lines.join('\n')
  if (text.length > maxChars) { truncated = true; text = truncate(text, maxChars) }
  return { text, truncated }
}

const PARSERS: Readonly<Record<string, readonly [RegExp, (m: RegExpExecArray) => readonly [string | undefined, string | undefined, string | undefined, DiagnosticSeverity, string, string]]>> = {
  tsc: [/^(.+?)\((\d+),(\d+)\):\s+(error|warning)\s+([A-Z]+\d+):\s+(.*)$/, m => [m[1], m[2], m[3], m[4] as DiagnosticSeverity, m[5] ?? '', m[6] ?? '']],
  ruff: [/^(.+?):(\d+):(\d+):\s+([A-Z]+\d+)\s+(?:\[\*\]\s+)?(.*)$/, m => [m[1], m[2], m[3], (m[4] ?? '').startsWith('W') ? 'warning' : 'error', m[4] ?? '', m[5] ?? '']],
  cargo: [/^(.+?):(\d+):(\d+):\s+(error|warning)(?:\[([A-Za-z0-9]+)\])?:\s+(.*)$/, m => [m[1], m[2], m[3], m[4] as DiagnosticSeverity, m[5] ?? '', m[6] ?? '']],
}

export function parseDiagnostics(output: string, source: string, cwd: string): Map<string, Map<string, Diagnostic>> {
  const parsed = new Map<string, Map<string, Diagnostic>>(), parser = PARSERS[source]
  if (!parser) return parsed
  const [pattern, extract] = parser
  for (const raw of output.split(/\r?\n/)) {
    const line = raw.trimEnd()
    if (!line) continue
    const match = pattern.exec(line)
    if (!match) continue
    const [path, lineText, colText, severity, code, message] = extract(match)
    if (!path) continue
    const startLine = Number.parseInt(lineText ?? '', 10), startColumn = Number.parseInt(colText ?? '', 10)
    if (!Number.isFinite(startLine) || !Number.isFinite(startColumn)) continue
    const trimmedPath = path.trim(), absolute = isAbsolute(trimmedPath) ? resolve(trimmedPath) : resolve(cwd, trimmedPath)
    const diagnostic: Diagnostic = { severity, source, code, range: { startLine, startColumn, endLine: startLine, endColumn: startColumn }, message: message.trim() }
    const bucket = parsed.get(absolute) ?? new Map<string, Diagnostic>()
    bucket.set(diagnosticKey(diagnostic), diagnostic)
    parsed.set(absolute, bucket)
  }
  return parsed
}

export function diagnosticKey(d: Diagnostic): string {
  const { startLine, startColumn, endLine, endColumn } = d.range
  return [d.severity, d.source, d.code, `${startLine}:${startColumn}-${endLine}:${endColumn}`, d.message].join(SEPARATOR)
}

const INSTANCES = new Map<string, EditDiagnostics>()
export function editDiagnosticsFor(cwd: string, options: EditDiagnosticsOptions = {}): EditDiagnostics {
  const key = resolve(cwd), existing = INSTANCES.get(key)
  if (existing) return existing
  if (INSTANCES.size >= MAX_INSTANCES) { const oldest = INSTANCES.keys().next().value; if (oldest !== undefined) INSTANCES.delete(oldest) }
  const created = new EditDiagnostics(key, options)
  INSTANCES.set(key, created)
  return created
}

export const beginEditDiagnosticsTurn = (cwd: string, options: EditDiagnosticsOptions = {}): void => editDiagnosticsFor(cwd, options).begin()
export const noteEditedPath = async (cwd: string, path: string): Promise<void> => { await editDiagnosticsFor(cwd).noteFileWillChange(path) }
export const reportEditDiagnostics = async (cwd: string): Promise<string> => (await editDiagnosticsFor(cwd).report()).text
export const resetEditDiagnostics = (cwd?: string): void => { if (cwd === undefined) INSTANCES.clear(); else INSTANCES.delete(resolve(cwd)) }
const truncate = (value: string, limit: number): string => (value.length <= limit ? value : `${value.slice(0, Math.max(0, limit - 3))}...`)
