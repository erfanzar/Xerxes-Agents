// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { resolve } from 'node:path'
import { runGit } from '../core/git.js'

const BUILD_CONFIG_PATHS = new Set([
  '.github/workflows/ci.yml', '.github/workflows/ci.yaml', '.github/workflows/bun-ci.yml', '.github/workflows/bun-release.yml',
  'Dockerfile', 'Makefile', 'package.json', 'bun.lock', 'bun.lockb', 'tsconfig.json',
  'xerxes/package.json', 'xerxes/tsconfig.json', 'xerxes/tsconfig.ui.json', 'xerxes/vitest.ui.config.ts',
])
const CRITICAL_SOURCE_PREFIXES = ['xerxes/src/bridge/', 'xerxes/src/daemon/', 'xerxes/src/runtime/', 'xerxes/src/security/', 'xerxes/src/streaming/', 'xerxes/src/tools/'] as const

export type ChangeSeverity = 'info' | 'warning' | 'error'
export interface ChangeGuardFinding { readonly code: string; readonly message: string; readonly path: string; readonly severity: ChangeSeverity }
export interface ChangeGuardReportOptions { readonly findings?: readonly ChangeGuardFinding[]; readonly statusAvailable?: boolean }
export interface CommandResult { readonly exitCode: number; readonly stdout: string; readonly stderr?: string }
export type CommandRunner = (args: readonly string[], options: { readonly cwd: string }) => CommandResult | Promise<CommandResult>
export interface AnalyzeWorkspaceChangesOptions { readonly commandRunner?: CommandRunner }

export class WorkspaceChange {
  readonly oldPath: string; readonly path: string; readonly status: string
  constructor(status: string, path: string, oldPath = '') { this.status = status; this.path = path; this.oldPath = oldPath; Object.freeze(this) }
  get deleted(): boolean { return this.status.includes('D') && !this.untracked }
  get tracked(): boolean { return this.status !== '??' }
  get untracked(): boolean { return this.status === '??' }
}

export class ChangeGuardReport {
  readonly findings: readonly ChangeGuardFinding[]; readonly statusAvailable: boolean
  constructor(options: ChangeGuardReportOptions = {}) {
    this.findings = Object.freeze((options.findings ?? []).map(f => Object.freeze({ ...f })))
    this.statusAvailable = options.statusAvailable ?? true
    Object.freeze(this)
  }
  get severity(): ChangeSeverity {
    return this.findings.some(f => f.severity === 'error') ? 'error' : this.findings.some(f => f.severity === 'warning') ? 'warning' : 'info'
  }
  get shouldNotify(): boolean { return this.severity === 'error' }
  get fingerprint(): string { return new Bun.CryptoHasher('sha1').update(JSON.stringify({ findings: this.findings, status_available: this.statusAvailable })).digest('hex') }
}

export async function analyzeWorkspaceChanges(cwd: string, options: AnalyzeWorkspaceChangesOptions = {}): Promise<ChangeGuardReport> {
  const runner = options.commandRunner ?? defaultCommandRunner
  try {
    const result = await runner(['git', 'status', '--porcelain=v1', '--untracked-files=no'], { cwd })
    return result.exitCode === 0 ? analyzeStatusLines(result.stdout.split(/\r?\n/)) : new ChangeGuardReport({ statusAvailable: false })
  } catch { return new ChangeGuardReport({ statusAvailable: false }) }
}

export async function changedWorkspacePaths(cwd: string, options: AnalyzeWorkspaceChangesOptions = {}): Promise<string[]> {
  const runner = options.commandRunner ?? defaultCommandRunner
  try {
    const root = await runner(['git', 'rev-parse', '--show-toplevel'], { cwd })
    if (root.exitCode !== 0) return []
    const base = root.stdout.trim() || cwd, result = await runner(['git', 'status', '--porcelain=v1', '--untracked-files=all'], { cwd })
    return result.exitCode === 0 ? parsePorcelainStatus(result.stdout.split(/\r?\n/)).filter(c => !c.deleted && c.path).map(c => resolve(base, c.path)) : []
  } catch { return [] }
}

export const analyzeStatusLines = (lines: readonly string[]): ChangeGuardReport =>
  new ChangeGuardReport({ findings: findingsForChanges(parsePorcelainStatus(lines)) })

export function parsePorcelainStatus(lines: readonly string[]): WorkspaceChange[] {
  const changes: WorkspaceChange[] = []
  for (const raw of lines) {
    if (raw.length < 4) continue
    const pathText = raw.slice(3), rename = pathText.indexOf(' -> ')
    changes.push(new WorkspaceChange(
      raw.slice(0, 2),
      normalizeGitPath(rename < 0 ? pathText : pathText.slice(rename + 4)),
      rename < 0 ? '' : normalizeGitPath(pathText.slice(0, rename)),
    ))
  }
  return changes
}

export const formatChangeGuardNotification = (report: ChangeGuardReport): string =>
  report.findings.length ? ['Risky workspace changes detected:', ...report.findings.map(f => `- ${f.message}${f.path ? ` [${f.path}]` : ''}`)].join('\n') : ''

const isTestFile = (p: string): boolean =>
  (p.startsWith('xerxes/test/') && /\.(test|spec)\.ts$/.test(p)) || (p.startsWith('xerxes/src/ui/') && /\.(test|spec)\.tsx?$/.test(p))
const isSourceFile = (p: string): boolean => p.startsWith('xerxes/src/') && /\.tsx?$/.test(p)
const isBuildConfig = (p: string): boolean => BUILD_CONFIG_PATHS.has(p) || p.startsWith('.github/workflows/')
const isCriticalSource = (p: string): boolean => isSourceFile(p) && CRITICAL_SOURCE_PREFIXES.some(prefix => p.startsWith(prefix))

const CHANGE_RULES: readonly (readonly [ChangeSeverity, string, (c: WorkspaceChange) => boolean, (n: number) => string])[] = [
  ['error', 'deleted-tests', c => c.deleted && isTestFile(c.path), n => `${n} tracked test file(s) were deleted`],
  ['warning', 'deleted-source', c => c.deleted && isSourceFile(c.path), n => `${n} source file(s) were deleted`],
  ['warning', 'build-config-changed', c => c.tracked && isBuildConfig(c.path), () => 'build, install, lockfile, or CI configuration changed'],
  ['warning', 'runtime-critical-changed', c => c.tracked && !c.deleted && isCriticalSource(c.path), () => 'runtime, daemon, bridge, security, streaming, or tool code changed'],
]

function findingsForChanges(changes: readonly WorkspaceChange[]): ChangeGuardFinding[] {
  const findings: ChangeGuardFinding[] = []
  for (const [severity, code, match, describe] of CHANGE_RULES) {
    const paths = changes.filter(match).map(c => c.path).sort((a, b) => a.localeCompare(b))
    if (paths.length) findings.push(Object.freeze({ severity, code, path: samplePaths(paths), message: describe(paths.length) }))
  }
  return findings
}

export async function defaultCommandRunner(args: readonly string[], options: { readonly cwd: string }): Promise<CommandResult> {
  if (args[0] === 'git') return runGit(args.slice(1), { cwd: options.cwd, allowNonZero: true })
  const proc = Bun.spawn([...args], { cwd: options.cwd, stdin: 'ignore', stdout: 'pipe', stderr: 'pipe' })
  const [stdout, stderr, exitCode] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text(), proc.exited])
  return { exitCode, stdout, stderr }
}

const normalizeGitPath = (v: string): string => v.trim().replace(/^"|"$/g, '').replaceAll('\\', '/')
const samplePaths = (paths: readonly string[], limit = 5): string =>
  paths.slice(0, limit).join(', ') + (paths.length > limit ? `, +${paths.length - limit} more` : '')
