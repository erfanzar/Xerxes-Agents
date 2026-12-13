// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { WorkspaceProviderRegistry, createLocalWorkspaceProvider } from '../src/runtime/workspaceProvider.js'

const noopSpawn = async () => ({ exitCode: 0, stdout: '', stderr: '' })

test('workspace registry returns registered providers and rejects unknown kinds', () => {
  const registry = new WorkspaceProviderRegistry()
  const local = createLocalWorkspaceProvider({ spawn: noopSpawn, readFile: async p => `read ${p}`, writeFile: async () => {}, mkdir: async () => {} })
  registry.register(local)
  expect(registry.has('local')).toBeTrue()
  expect(registry.get('local')).toBe(local)
  expect(() => registry.get('docker')).toThrow('workspace provider docker is not registered')
})

test('local workspace provider prepares, runs, and files through the host port', async () => {
  const spawns: Array<{ command: readonly string[]; cwd: string }> = [], files: Record<string, string> = {}
  const provider = createLocalWorkspaceProvider({
    spawn: async (command, options) => { spawns.push({ command, cwd: options.cwd }); return { exitCode: 0, stdout: 'ok', stderr: '' } },
    readFile: async p => files[p] ?? '', writeFile: async (p, c) => { files[p] = c }, mkdir: async () => {},
  })
  const conn = await provider.prepare({ id: 'ws-1', kind: 'local' })
  expect(conn.workingDir).toContain('ws-1')
  const result = await provider.exec(conn, ['echo', 'hello'])
  expect(result.exitCode).toBe(0)
  expect(result.stdout).toBe('ok')
  expect(spawns).toEqual([{ command: ['echo', 'hello'], cwd: conn.workingDir }])
  await provider.writeFile(conn, 'notes.md', '# hello')
  expect(await provider.readFile(conn, 'notes.md')).toBe('# hello')
})

test('workspace paths cannot escape the workspace', async () => {
  const reads: string[] = [], writes: string[] = [], made: string[] = []
  const provider = createLocalWorkspaceProvider({
    mkdir: async p => { made.push(p) }, readFile: async p => { reads.push(p); return 'content' },
    writeFile: async p => { writes.push(p) }, spawn: noopSpawn,
  })
  const conn = await provider.prepare({ id: 'ws', kind: 'local', workingDir: '/tmp/ws-root' })
  await expect(provider.readFile(conn, '../../../../etc/passwd')).rejects.toThrow('escapes workspace')
  await expect(provider.writeFile(conn, '../../.ssh/authorized_keys', 'k')).rejects.toThrow('escapes workspace')
  await expect(provider.readFile(conn, 'a/../../outside.txt')).rejects.toThrow('escapes workspace')
  expect(reads).toEqual([])
  expect(writes).toEqual([])
  await provider.readFile(conn, 'notes.md')
  await provider.writeFile(conn, 'deep/nested/out.txt', 'x')
  expect(reads).toEqual(['/tmp/ws-root/notes.md'])
  expect(writes).toEqual(['/tmp/ws-root/deep/nested/out.txt'])
  expect(made).toContain('/tmp/ws-root/deep/nested')
})
