// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { readdir, realpath, stat } from 'node:fs/promises'
import { extname, isAbsolute, join, relative, resolve, sep } from 'node:path'
import { parseLspConfig, type LspServerConfig } from './config.js'

export interface WorkspaceLspDiscoveryOptions { readonly existingServers?: readonly LspServerConfig[]; readonly allowLocalBinaries?: boolean; readonly allowSystemPath?: boolean; readonly which?: (binary: string) => string | null | undefined; readonly timeoutMs?: number }
const BIN_EXT = process.platform === 'win32' ? '.cmd' : '', VENV_DIR = process.platform === 'win32' ? 'Scripts' : 'bin', VENV_EXT = process.platform === 'win32' ? '.exe' : ''
const CANDIDATES: readonly (readonly [string, string, readonly string[], readonly string[], readonly string[], readonly string[]])[] = [
  ['typescript-language-server', 'typescript', ['.ts', '.tsx', '.mts', '.cts', '.js', '.jsx', '.mjs', '.cjs'], ['tsconfig.json', 'jsconfig.json', 'package.json'], ['--stdio'], [join('node_modules', '.bin', `typescript-language-server${BIN_EXT}`)]],
  ['pyright-langserver', 'python', ['.py', '.pyi'], ['pyproject.toml', 'pyrightconfig.json', 'requirements.txt', 'setup.py', 'setup.cfg', 'Pipfile'], ['--stdio'], [join('node_modules', '.bin', `pyright-langserver${BIN_EXT}`), join('.venv', VENV_DIR, `pyright-langserver${VENV_EXT}`), join('venv', VENV_DIR, `pyright-langserver${VENV_EXT}`)]],
  ['gopls', 'go', ['.go'], ['go.mod', 'go.work'], ['serve'], [join('bin', `gopls${VENV_EXT}`)]],
  ['rust-analyzer', 'rust', ['.rs'], ['Cargo.toml', 'rust-project.json'], [], []],
]
const SKIP_DIRS = new Set(['.git', '.hg', '.svn', 'node_modules', 'dist', 'build', 'target', '.venv', 'venv', '__pycache__'])
const indexExisting = (servers: readonly LspServerConfig[]) => ({ names: new Set(servers.map(s => s.name)), claimed: new Set(servers.filter(s => s.enabled).flatMap(s => s.extensions.map(e => e.toLowerCase()))) })
const cloneServer = (s: LspServerConfig): Record<string, unknown> => ({ name: s.name, command: s.command, languageId: s.languageId, extensions: [...s.extensions], enabled: s.enabled, ...(s.args !== undefined ? { args: [...s.args] } : {}), ...(s.env !== undefined ? { env: { ...s.env } } : {}), ...(s.timeoutMs !== undefined ? { timeoutMs: s.timeoutMs } : {}) })

/** Opt-in, non-blocking workspace LSP server auto-discovery. Never reads untrusted `.lsp.json`. */
export async function discoverWorkspaceLspServers(workspaceRoot: string, options: WorkspaceLspDiscoveryOptions = {}): Promise<readonly LspServerConfig[]> {
  if (!workspaceRoot.trim() || workspaceRoot.includes('\0')) return []
  let root: string
  try { root = await realpath(resolve(workspaceRoot)); if (!(await stat(root)).isDirectory()) return [] } catch { return [] }
  const { names, claimed } = indexExisting(options.existingServers ?? []), whichFn = options.which ?? (b => Bun.which(b))
  const files = new Set<string>(), exts = new Set<string>(), subdirs: string[] = []
  const scan = async (dir: string, collect: boolean) => {
    let entries; try { entries = await readdir(dir, { withFileTypes: true }) } catch { return }
    for (const e of entries) {
      if (e.isSymbolicLink()) continue
      if (e.isFile()) { files.add(e.name); const ext = extname(e.name.toLowerCase()); if (ext) exts.add(ext) }
      else if (collect && e.isDirectory() && !e.name.startsWith('.') && !SKIP_DIRS.has(e.name)) subdirs.push(join(dir, e.name))
    }
  }
  await scan(root, true)
  const bounded = subdirs.slice(0, 24)
  for (const sub of bounded) await scan(sub, false)
  const discovered: Record<string, unknown>[] = []
  for (const [name, languageId, extensions, markers, args, localBins] of CANDIDATES) {
    const available = names.has(name) ? [] : extensions.filter(e => !claimed.has(e.toLowerCase()))
    if (!available.length) continue
    let localCmd: string | undefined
    if (options.allowLocalBinaries ?? true) outer: for (const base of [root, ...bounded]) for (const relBin of localBins) {
      const c = join(base, relBin)
      try { const r = await realpath(c), rel = relative(root, r); if ((rel === '' || (!rel.startsWith(`..${sep}`) && rel !== '..' && !isAbsolute(rel))) && (await stat(r)).isFile()) { localCmd = c; break outer } } catch {}
    }
    if (!localCmd && !markers.some(m => files.has(m)) && !extensions.some(e => exts.has(e))) continue
    const command = (localCmd ?? ((options.allowSystemPath ?? true) ? whichFn(name) ?? undefined : undefined))?.trim()
    if (!command || command.includes('\0')) continue
    for (const e of available) claimed.add(e.toLowerCase())
    discovered.push({ name, command, languageId, extensions: available, enabled: true, ...(args.length ? { args: [...args] } : {}), ...(options.timeoutMs !== undefined ? { timeoutMs: options.timeoutMs } : {}) })
  }
  return discovered.length ? parseLspConfig({ servers: discovered }) : []
}
/** Pure non-mutating merge; explicit user configs always take priority over discovered servers. */
export function mergeDiscoveredLspServers(existingServers: readonly LspServerConfig[], discoveredServers: readonly LspServerConfig[]): readonly LspServerConfig[] {
  const { names, claimed } = indexExisting(existingServers), merged = existingServers.map(cloneServer)
  for (const c of discoveredServers) {
    const unclaimed = names.has(c.name) ? [] : c.extensions.filter(e => !c.enabled || !claimed.has(e.toLowerCase()))
    if (!unclaimed.length) continue
    names.add(c.name); if (c.enabled) for (const e of unclaimed) claimed.add(e.toLowerCase())
    merged.push({ ...cloneServer(c), extensions: unclaimed })
  }
  return parseLspConfig({ servers: merged })
}
