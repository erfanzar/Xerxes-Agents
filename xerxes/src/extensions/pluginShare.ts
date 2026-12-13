// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, randomBytes } from 'node:crypto'
import { constants } from 'node:fs'
import { copyFile, lstat, mkdir, readdir, readFile, rm } from 'node:fs/promises'
import { basename, dirname, join, relative, resolve, sep } from 'node:path'

import { assertNotLocalOnly } from '../runtime/localOnly.js'

export type GitRunner = (args: readonly string[], options: { readonly cwd: string; readonly timeoutMs: number }) => Promise<{ readonly exitCode: number; readonly output: string }>
export interface PreviewFile { readonly path: string; readonly lines?: number; readonly symlink?: boolean }
export interface GitPluginPreview { readonly url: string; readonly directory: string; readonly entry: string; readonly files: readonly PreviewFile[]; readonly truncated: boolean; readonly declaredPermissions?: string; readonly readmeHead?: string; readonly token: string; readonly expiresAt: string }

const CLONE_TIMEOUT_MS = 120_000, TOKEN_TTL_MS = 30 * 60_000, MAX_PREVIEW_FILES = 300, MAX_LINE_COUNT_BYTES = 1_000_000
const MAX_PENDING_TOKENS = 64, OUTPUT_TAIL = 2_000, EXPORT_SKIP = new Set(['.git', 'node_modules'])

export const defaultGitRunner: GitRunner = async (args, options) => {
  const env: Record<string, string> = { GIT_TERMINAL_PROMPT: '0' }
  for (const k of ['PATH', 'HOME', 'SSH_AUTH_SOCK', 'LANG']) if (process.env[k]) env[k] = process.env[k]!
  const child = Bun.spawn(['git', ...args], { cwd: options.cwd, env, stdin: 'ignore', stdout: 'pipe', stderr: 'pipe' })
  const timer = setTimeout(() => { try { child.kill('SIGKILL') } catch { /* gone */ } }, options.timeoutMs)
  try {
    const [stdout, stderr, exitCode] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
    return { exitCode, output: `${stdout}${stderr}` }
  } finally { clearTimeout(timer) }
}

export const looksLikeGitSource = (text: string): boolean => /^[a-z][a-z0-9+.-]*:\/\//i.test(text) || /^[A-Za-z0-9._-]+@[A-Za-z0-9.-]+:/.test(text)

/** Accept https://, ssh://, and scp-style user@host:path URLs only; reject credentials and unsafe schemes. */
export function validateGitUrl(raw: string): string {
  const url = typeof raw === 'string' ? raw.trim() : '', refused = 'Only https://, ssh:// or user@host:path git URLs are accepted (file://, http://, git:// and local paths are refused)'
  if (!url || /\s/.test(url) || url.startsWith('-') || url.includes('::')) throw new Error('Not an acceptable git URL')
  if (/^(https|ssh):\/\//i.test(url)) {
    let parsed: URL; try { parsed = new URL(url) } catch { throw new Error(refused) }
    if (!parsed.hostname) throw new Error(refused)
    if (parsed.protocol === 'https:' && (parsed.username || parsed.password)) throw new Error('Do not put credentials in the git URL; configure a git credential helper instead')
    if (parsed.password) throw new Error('Do not put credentials in the git URL')
    return url
  }
  if (/^[A-Za-z0-9._-]+@[A-Za-z0-9.-]+:\/?[A-Za-z0-9._~/-]+$/.test(url)) return url
  throw new Error(refused)
}

/** Clones plugin sources for review without executing code; requires a single-use token to install. */
export class PluginSourceCache {
  private readonly pending = new Map<string, { readonly url: string; readonly directory: string; readonly entry: string; readonly expires: number }>()
  constructor(private readonly directory: string, private readonly options: { readonly git?: GitRunner; readonly now?: () => number } = {}) {}

  async preview(rawUrl: string): Promise<GitPluginPreview> {
    const url = validateGitUrl(rawUrl), now = this.options.now?.() ?? Date.now()
    assertNotLocalOnly('cloning a plugin from a git remote')
    for (const [k, item] of this.pending) if (item.expires < now) this.pending.delete(k)
    await mkdir(this.directory, { recursive: true, mode: 0o700 })
    const target = join(this.directory, createHash('sha256').update(url).update('\0').update(randomBytes(8)).digest('hex').slice(0, 24))
    const res = await (this.options.git ?? defaultGitRunner)(['-c', 'protocol.file.allow=never', '-c', 'core.hooksPath=/dev/null', 'clone', '--depth', '1', '--', url, target], { cwd: this.directory, timeoutMs: CLONE_TIMEOUT_MS })
    if (res.exitCode !== 0) { await rm(target, { recursive: true, force: true }); throw new Error(`git clone failed (exit ${res.exitCode}): ${res.output.trim().slice(-OUTPUT_TAIL)}`) }
    try {
      const entry = await findEntry(target)
      const [{ files, truncated }, source, readme] = await Promise.all([listFiles(target), readFile(entry, 'utf8'), readFile(join(target, 'README.md'), 'utf8').catch(() => undefined)])
      const declaredPermissions = staticPermissions(source), token = randomBytes(12).toString('hex'), expires = now + TOKEN_TTL_MS
      this.pending.set(token, { url, directory: target, entry, expires })
      if (this.pending.size > MAX_PENDING_TOKENS) this.pending.delete(this.pending.keys().next().value!)
      return { url, directory: target, entry, files, truncated, token, expiresAt: new Date(expires).toISOString(), ...(declaredPermissions ? { declaredPermissions } : {}), ...(readme ? { readmeHead: readme.split(/\r?\n/).slice(0, 20).join('\n') } : {}) }
    } catch (error) { await rm(target, { recursive: true, force: true }); throw error }
  }

  consume(token: string): { readonly url: string; readonly directory: string; readonly entry: string } {
    const pending = this.pending.get(token); this.pending.delete(token)
    if (!pending) throw new Error('Unknown or already used install token; run /plugins install <git-url> again to get a new preview')
    if (pending.expires < (this.options.now?.() ?? Date.now())) throw new Error('This install token expired; run /plugins install <git-url> again')
    return pending
  }
}

async function findEntry(root: string): Promise<string> {
  for (const name of ['index.ts', 'index.js', 'index.mjs']) {
    const path = join(root, name), info = await lstat(path).catch(() => undefined)
    if (info?.isFile()) return path
    if (info?.isSymbolicLink()) throw new Error(`${name} is a symlink; refusing to install it`)
  }
  throw new Error('The repository has no index.ts, index.js or index.mjs at its root')
}

async function listFiles(root: string): Promise<{ files: PreviewFile[]; truncated: boolean }> {
  const files: PreviewFile[] = []; let truncated = false
  const walk = async (dir: string): Promise<void> => {
    for (const e of (await readdir(dir, { withFileTypes: true })).sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0))) {
      if (files.length >= MAX_PREVIEW_FILES) { truncated = true; return }
      const p = join(dir, e.name), shown = relative(root, p)
      if (e.isDirectory()) { if (e.name !== '.git') await walk(p); continue }
      if (e.isSymbolicLink()) { files.push({ path: shown, symlink: true }); continue }
      if (!e.isFile()) continue
      if ((await lstat(p)).size > MAX_LINE_COUNT_BYTES) { files.push({ path: shown }); continue }
      const text = await readFile(p, 'utf8')
      files.push({ path: shown, lines: text === '' ? 0 : text.split('\n').length - (text.endsWith('\n') ? 1 : 0) })
    }
  }
  await walk(root); return { files, truncated }
}

/** Extract literal `permissions: { ... }` text by brace matching (unexecuted preview). */
export function staticPermissions(source: string): string | undefined {
  const m = /permissions\s*:\s*\{/.exec(source); if (!m) return undefined
  let depth = 0
  for (let i = source.indexOf('{', m.index); i < source.length && i - m.index < 2_000; i += 1) {
    if (source[i] === '{') depth += 1
    else if (source[i] === '}' && --depth === 0) return source.slice(m.index, i + 1).replace(/\s+/g, ' ')
  }
  return undefined
}

export const renderGitPreview = (p: GitPluginPreview): string => [
  `Cloned ${p.url} for review. Nothing was loaded or run.`, `Entry: ${p.entry}`, `Files (${p.files.length}${p.truncated ? '+, list truncated' : ''}):`,
  ...p.files.map(f => `  ${f.path}${f.symlink ? ' (symlink, not followed)' : f.lines === undefined ? ' (large)' : ` · ${f.lines} lines`}`),
  p.declaredPermissions ? `Declared permissions (read from the source text, not verified): ${p.declaredPermissions}` : 'Declared permissions: none found in the entry file (exact permissions are shown after install).',
  ...(p.readmeHead ? ['README (first lines):', ...p.readmeHead.split('\n').map(l => `  ${l}`)] : ['No README.md.']), '',
  'Installing runs this code in its own process with your user privileges (not a sandbox). Review it first.',
  `To install: /plugins install --confirm ${p.token}   (valid until ${p.expiresAt}, one use)`,
].join('\n')

/** Copy a plugin's sources (excluding .git, node_modules, .env*, symlinks) to a new directory. */
export async function exportPluginSources(modulePath: string, loadedFiles: readonly string[], destination: string): Promise<string[]> {
  const target = resolve(destination), folder = dirname(modulePath), prefix = folder.endsWith(sep) ? folder : folder + sep
  if (await lstat(target).then(() => true, () => false)) throw new Error(`${target} already exists; export needs a new directory`)
  if (target === folder || target.startsWith(prefix)) throw new Error('Export the plugin outside its own folder')
  const selected: string[] = []
  if (/^index\.(?:[cm]?js|ts)$/.test(basename(modulePath))) {
    const walk = async (dir: string): Promise<void> => {
      for (const e of await readdir(dir, { withFileTypes: true })) {
        if (EXPORT_SKIP.has(e.name) || e.name.startsWith('.env')) continue
        const p = join(dir, e.name); if (e.isDirectory()) await walk(p); else if (e.isFile()) selected.push(p)
      }
    }
    await walk(folder)
  } else {
    const stem = basename(modulePath).replace(/\.(?:[cm]?js|ts)$/, '')
    for (const p of [modulePath, ...loadedFiles, join(folder, `${stem}.test.ts`), join(folder, `${stem}.test.js`)]) {
      if (p.startsWith(prefix) && !selected.includes(p) && (await lstat(p).catch(() => undefined))?.isFile()) selected.push(p)
    }
  }
  await mkdir(dirname(target), { recursive: true }); await mkdir(target)
  const copied: string[] = []
  for (const path of selected.sort()) {
    const name = relative(folder, path)
    await mkdir(dirname(join(target, name)), { recursive: true }); await copyFile(path, join(target, name), constants.COPYFILE_EXCL); copied.push(name)
  }
  return copied
}
