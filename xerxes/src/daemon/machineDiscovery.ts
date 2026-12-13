// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { spawn, type ChildProcess, type SpawnOptions } from 'node:child_process'
import { mkdtemp, readFile, rm } from 'node:fs/promises'
import { homedir, tmpdir } from 'node:os'
import { join, resolve } from 'node:path'
import { writeSshConnectionConfig } from '../security/sshConnectionConfig.js'
import { sshFailure } from '../security/sshDiagnostics.js'
import { isSshTarget, sshDestination } from './sshTarget.js'

export interface RemoteFolders { path: string; directories: string[]; truncated: boolean }
export interface MachineDiscovery { hosts(): Promise<string[]>; browse(target: string, path: string): Promise<RemoteFolders> }
export type SshConfigScan = (pattern: string) => AsyncIterable<string>

const scanSshConfig: SshConfigScan = pattern => new Bun.Glob(pattern).scan({ absolute: true, onlyFiles: true })
const SSH_FLAGS = ['-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ForwardAgent=no', '-o', 'ForwardX11=no', '-o', 'ConnectTimeout=10'] as const

function sshWords(line: string): string[] {
  const words: string[] = []
  let word = '', quote = '', escaped = false
  for (const ch of line) {
    if (escaped) { word += ch; escaped = false }
    else if (ch === '\\') escaped = true
    else if (quote) { if (ch === quote) quote = ''; else word += ch }
    else if (ch === '"' || ch === "'") quote = ch
    else if (ch === '#') break
    else if (/\s/.test(ch) || (ch === '=' && words.length === 0)) { if (word) { words.push(word); word = '' } }
    else word += ch
  }
  if (word) words.push(word)
  return words.filter(t => t !== '=')
}

export async function readSshHosts(home = homedir(), scan: SshConfigScan = scanSshConfig): Promise<string[]> {
  const names = new Set<string>(), visited = new Set<string>(), base = join(home, '.ssh')
  async function read(file: string): Promise<void> {
    file = resolve(file)
    if (visited.has(file)) return
    if (visited.size >= 64) throw new Error('SSH config has too many included files (limit 64)')
    visited.add(file)
    let content: string
    try { content = await readFile(file, 'utf8') } catch (e) { if ((e as NodeJS.ErrnoException).code === 'ENOENT') return; throw e }
    if (content.length > 1024 * 1024) throw new Error('SSH config is too large')
    for (const line of content.split(/\r?\n/)) {
      const [rawKey, ...rest] = sshWords(line), key = rawKey?.toLowerCase()
      if (key === 'host') for (const name of rest) if (/^[a-zA-Z0-9_][a-zA-Z0-9_.-]*$/.test(name)) names.add(name)
      if (key === 'include') for (const pattern of rest) {
        const matches: string[] = []
        for await (const m of scan(pattern.startsWith('~/') ? join(home, pattern.slice(2)) : resolve(base, pattern))) {
          if (matches.push(m) > 64) throw new Error('SSH Include matches too many files (limit 64)')
        }
        for (const m of matches.sort()) await read(m)
      }
    }
  }
  await read(join(base, 'config'))
  return [...names].sort((a, b) => a.localeCompare(b))
}

export function remoteFolderCommand(path: string): string {
  if (path && (!path.startsWith('/') || path.length > 4096 || /[\x00-\x1f\x7f]/.test(path))) throw new Error('Choose an absolute remote folder')
  const quoted = path ? `'${path.replaceAll("'", "'\\''")}'` : '"$HOME"'
  const script = `cd ${quoted} || exit 1; printf '%s\\0' "$PWD"; n=0; for d in ./* ./.[!.]* ./..?*; do [ -d "$d" ] || continue; n=$((n+1)); if [ "$n" -gt 1000 ]; then printf '%s\\0' '__XERXES_TRUNCATED__'; break; fi; printf '%s\\0' "$d"; done`
  return `exec sh -c '${script.replaceAll("'", "'\\''")}'`
}

export async function browseSshFolders(target: string, path: string, options: { signal?: AbortSignal; spawnProcess?: (file: string, args: readonly string[], options: SpawnOptions) => ChildProcess; timeoutMs?: number } = {}): Promise<RemoteFolders> {
  if (!isSshTarget(target)) return Promise.reject(new Error('Choose an SSH alias, user@hostname or user@hostname:port'))
  const command = remoteFolderCommand(path), primaryTmp = tmpdir()
  let dir: string
  try { dir = await mkdtemp(join(primaryTmp, 'xr-browse-')) }
  catch (e) { if ((e as NodeJS.ErrnoException | undefined)?.code !== 'ENOENT' || process.platform === 'win32' || primaryTmp === '/tmp') throw e; dir = await mkdtemp(join('/tmp', 'xr-browse-')) }
  try {
    const config = await writeSshConnectionConfig(dir)
    return await new Promise<RemoteFolders>((accept, reject) => {
      if (options.signal?.aborted) { reject(new Error('Folder browse cancelled')); return }
      const child = (options.spawnProcess ?? spawn)('ssh', ['-F', config, ...SSH_FLAGS, '--', sshDestination(target), command], { stdio: ['ignore', 'pipe', 'pipe'] })
      const output: Buffer[] = [], errors: Buffer[] = []
      let bytes = 0, settled = false
      const finish = (error?: Error, value?: RemoteFolders) => {
        if (settled) return
        settled = true; clearTimeout(timer); options.signal?.removeEventListener('abort', cancel)
        if (error) { child.kill('SIGKILL'); reject(error) } else accept(value!)
      }
      const cancel = () => finish(new Error('Folder browse cancelled'))
      const timer = setTimeout(() => finish(new Error('SSH folder browse timed out. Check the host and SSH connection.')), options.timeoutMs ?? 15000)
      options.signal?.addEventListener('abort', cancel, { once: true })
      for (const [stream, chunks] of [[child.stdout, output], [child.stderr, errors]] as const) {
        stream?.on('data', (d: Buffer) => { if ((bytes += d.length) > 1024 * 1024) finish(new Error('SSH folder response is too large; enter a more specific path')); else chunks.push(d) })
      }
      child.on('error', () => finish(new Error('Could not start SSH. Check that the SSH client is installed and executable.')))
      child.on('close', code => {
        if (settled) return
        if (code !== 0) { finish(sshFailure('browse', Buffer.concat(errors).toString('utf8'))); return }
        const fields = Buffer.concat(output).toString('utf8').split('\0'), cwd = fields.shift() ?? ''
        if (!cwd.startsWith('/') || /[\x00-\x1f\x7f]/.test(cwd)) { finish(new Error('SSH returned an invalid folder listing')); return }
        finish(undefined, { path: cwd, directories: fields.filter(e => e.startsWith('./') && !/[\x00-\x1f\x7f]/.test(e)).map(e => e.slice(2)).sort((a, b) => a.localeCompare(b)), truncated: fields.includes('__XERXES_TRUNCATED__') })
      })
    })
  } finally { await rm(dir, { recursive: true, force: true }) }
}

export const machineDiscovery: MachineDiscovery = { hosts: readSshHosts, browse: browseSshFolders }
