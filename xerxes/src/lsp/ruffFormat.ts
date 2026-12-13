// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { stat } from 'node:fs/promises'
import { join } from 'node:path'
import { WorkspacePathResolver } from '../tools/pathSafety.js'

export interface FormatRequest { readonly filePath: string; readonly text: string }
export interface FormatResult { readonly text: string; readonly formatter: string }
export const isRegularFile = async (p: string): Promise<boolean> => { try { return (await stat(p)).isFile() } catch { return false } }
export async function findVenvBin(root: string, name: string): Promise<string | undefined> {
  for (const c of [`.venv/bin/${name}`, `venv/bin/${name}`, `.venv/Scripts/${name}.exe`, `venv/Scripts/${name}.exe`]) { const p = join(root, c); if (await isRegularFile(p)) return p }
  return undefined
}
export async function findRuff(root: string, which: (name: string) => string | null = Bun.which): Promise<string | undefined> {
  const local = await findVenvBin(root, 'ruff'); if (local) return local
  const user = process.env.HOME ? join(process.env.HOME, '.local', 'bin', 'ruff') : undefined
  return user && await isRegularFile(user) ? user : which('ruff') ?? undefined
}
export async function ruffFormat(root: string, request: FormatRequest, signal?: AbortSignal, ruffPath?: string): Promise<FormatResult> {
  if (typeof request.text !== 'string' || request.text.length > 1_048_576) throw new Error('Text to format must be at most 1 MiB')
  const path = await new WorkspacePathResolver(root).resolve(request.filePath)
  if (!/\.pyi?$/i.test(path)) throw new Error('Ruff formats Python files only')
  const ruff = ruffPath ?? await findRuff(root)
  if (!ruff) throw new Error('Ruff is not installed for this project. Install it in the project venv (pip install ruff) or on PATH, then format again.')
  signal?.throwIfAborted()
  const child = Bun.spawn([ruff, 'format', '--stdin-filename', path, '-'], { cwd: root, stdin: new Blob([request.text]), stdout: 'pipe', stderr: 'pipe', env: { PATH: process.env.PATH ?? '/usr/bin:/bin', HOME: process.env.HOME ?? '' } })
  const kill = () => child.kill(), timer = setTimeout(kill, 20_000); signal?.addEventListener('abort', kill, { once: true })
  try {
    const [stdout, stderr, code] = await Promise.all([new Response(child.stdout).text(), new Response(child.stderr).text(), child.exited])
    signal?.throwIfAborted()
    if (code !== 0) throw new Error(`Ruff could not format this file: ${(stderr.trim().split('\n').filter(Boolean).at(-1) ?? `exit ${code}`).slice(0, 400)}`)
    if (stdout.length > 4 * 1024 * 1024) throw new Error('Ruff output is too large')
    return { text: stdout, formatter: ruff }
  } finally { clearTimeout(timer); signal?.removeEventListener('abort', kill) }
}
