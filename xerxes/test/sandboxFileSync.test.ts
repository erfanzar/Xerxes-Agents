// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { realpathSync } from 'node:fs'
import { symlink } from 'node:fs/promises'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import {
  CredentialFileRegistry,
  CredentialPathError,
  selectCredentialEnvironment,
  syncPull,
  syncPush,
  type FileSyncCopyRequest,
  type FileSyncPorts,
  type FileSyncStatRequest,
} from '../src/security/index.js'
import { withTempDir } from './support/tempWorkspace.js'

test('credential files stay inside caller-supplied roots and environment selection is explicit', () => withTempDir(raw => {
  const sandbox = realpathSync(raw); const credentials = join(sandbox, 'host/credentials'); const home = join(sandbox, 'home/agent')
  const reg = new CredentialFileRegistry({ allowedRoots: [credentials, join(home, '.config')], baseDirectory: credentials, homeDirectory: home })
  expect(reg.register('aws/credentials')).toBe(join(credentials, 'aws/credentials'))
  expect(reg.register('~/.config/service/token')).toBe(join(home, '.config/service/token'))
  expect(reg.allowedPaths()).toEqual([join(credentials, 'aws/credentials'), join(home, '.config/service/token')].sort())
  expect(reg.isAllowed(join(credentials, 'aws/credentials'))).toBeTrue(); expect(reg.isAllowed('../outside')).toBeFalse()
  expect(reg.unregister('aws/credentials')).toBeTrue(); expect(reg.isAllowed('aws/credentials')).toBeFalse()
  expect(() => reg.register('/etc/shadow')).toThrow(CredentialPathError)
  expect(() => new CredentialFileRegistry({ allowedRoots: [credentials], baseDirectory: credentials }).register('~/secret')).toThrow(CredentialPathError)
  reg.clear(); expect(reg.allowedPaths()).toEqual([])

  const inherited = Object.create({ INHERITED_TOKEN: 'must-not-leak' }) as Record<string, string>
  inherited.EXPLICIT_TOKEN = 'visible'
  const selected = selectCredentialEnvironment(['EXPLICIT_TOKEN', 'INHERITED_TOKEN', 'MISSING_TOKEN'], inherited)
  expect(selected).toEqual({ EXPLICIT_TOKEN: 'visible' }); expect(Object.isFrozen(selected)).toBeTrue()
}, 'xerxes-credential-roots-'))

test('credential registry rejects symlink escapes from an allowed root', () => withTempDir(root => withTempDir(async outside => {
  await symlink(outside, join(root, 'escape'))
  expect(() => new CredentialFileRegistry({ allowedRoots: [root], baseDirectory: root }).register('escape/token')).toThrow(CredentialPathError)
}, 'xerxes-credentials-outside-'), 'xerxes-credentials-'))

test('push sync reports byte caps, missing, failed, and escaped files without aborting the batch', async () => {
  const copyReqs: FileSyncCopyRequest[] = []; const statReqs: FileSyncStatRequest[] = []
  const sizes = new Map<string, number>([['/host/workspace/small.txt', 4], ['/host/workspace/big.bin', 32], ['/host/workspace/broken.txt', 5]])
  const ports: FileSyncPorts = {
    copy: async r => { copyReqs.push(r); if (r.source.endsWith('/broken.txt')) throw new Error('transfer unavailable') },
    resolveRemotePath: p => p,
    stat: async r => { statReqs.push(r); const size = sizes.get(r.path); return size === undefined ? undefined : { size } },
  }
  const results = await syncPush([
    { localPath: 'small.txt', remotePath: 'input/small.txt', metadata: { request: 'small' } },
    { localPath: 'big.bin', remotePath: 'input/big.bin' },
    { localPath: 'missing.txt', remotePath: 'input/missing.txt' },
    { localPath: 'broken.txt', remotePath: 'input/broken.txt' },
    { localPath: '../secret.txt', remotePath: 'input/secret.txt' },
    { localPath: 'small.txt', remotePath: '/outside/secret.txt' },
  ], ports, { localRoot: '/host/workspace', maxBytes: 10, remoteRoot: '/sandbox/workspace' })

  expect(results).toEqual([
    { bytes: 4, direction: 'push', localPath: '/host/workspace/small.txt', metadata: { request: 'small' }, remotePath: '/sandbox/workspace/input/small.txt', status: 'copied' },
    { bytes: 32, direction: 'push', localPath: '/host/workspace/big.bin', metadata: {}, reason: 'max_bytes_exceeded', remotePath: '/sandbox/workspace/input/big.bin', status: 'skipped' },
    { bytes: 0, direction: 'push', localPath: '/host/workspace/missing.txt', metadata: {}, reason: 'missing', remotePath: '/sandbox/workspace/input/missing.txt', status: 'skipped' },
    { direction: 'push', error: expect.stringContaining('copy failed: transfer unavailable'), localPath: '/host/workspace/broken.txt', metadata: {}, remotePath: '/sandbox/workspace/input/broken.txt', status: 'failed' },
    { direction: 'push', error: expect.stringContaining('path validation failed'), localPath: '../secret.txt', metadata: {}, remotePath: 'input/secret.txt', status: 'failed' },
    { direction: 'push', error: expect.stringContaining('path validation failed'), localPath: 'small.txt', metadata: {}, remotePath: '/outside/secret.txt', status: 'failed' },
  ])
  expect(statReqs.map(r => r.path)).toEqual(['/host/workspace/small.txt', '/host/workspace/big.bin', '/host/workspace/missing.txt', '/host/workspace/broken.txt'])
  expect(copyReqs).toEqual([
    { destination: '/sandbox/workspace/input/small.txt', destinationLocation: 'remote', direction: 'push', source: '/host/workspace/small.txt', sourceLocation: 'local' },
    { destination: '/sandbox/workspace/input/broken.txt', destinationLocation: 'remote', direction: 'push', source: '/host/workspace/broken.txt', sourceLocation: 'local' },
  ])
})

test('file sync rejects local symlink escapes before invoking a port', () => withTempDir(root => withTempDir(async outside => {
  await symlink(outside, join(root, 'escape'))
  const reqs: FileSyncStatRequest[] = []
  const ports: FileSyncPorts = { copy: () => undefined, resolveRemotePath: p => p, stat: r => { reqs.push(r); return { size: 1 } } }
  const results = await syncPush([{ localPath: 'escape/secret.txt', remotePath: 'secret.txt' }], ports, { localRoot: root, remoteRoot: '/sandbox/workspace' })
  expect(results).toEqual([expect.objectContaining({ error: expect.stringContaining('path validation failed'), status: 'failed' })])
  expect(reqs).toEqual([])
}, 'xerxes-sync-outside-'), 'xerxes-sync-'))

test('file sync fails explicitly when remote symlink containment cannot be guaranteed', async () => {
  const reqs: FileSyncStatRequest[] = []
  const results = await syncPush([{ localPath: 'small.txt', remotePath: 'input/small.txt' }], { copy: () => undefined, stat: r => { reqs.push(r); return { size: 1 } } }, { localRoot: '/host/workspace', remoteRoot: '/sandbox/workspace' })
  expect(results).toEqual([expect.objectContaining({ error: expect.stringContaining('resolveRemotePath port'), status: 'failed' })])
  expect(reqs).toEqual([])
})

test('file sync rejects remote symlink escapes reported by the transport', async () => {
  const reqs: FileSyncStatRequest[] = []
  const ports: FileSyncPorts = { copy: () => undefined, resolveRemotePath: p => p.endsWith('/escape/secret.txt') ? '/outside/secret.txt' : p, stat: r => { reqs.push(r); return { size: 1 } } }
  const results = await syncPull([{ localPath: 'secret.txt', remotePath: 'escape/secret.txt' }], ports, { localRoot: '/host/output', remoteRoot: '/sandbox/workspace' })
  expect(results).toEqual([expect.objectContaining({ error: expect.stringContaining('path validation failed'), status: 'failed' })])
  expect(reqs).toEqual([])
})

test('pull sync uses remote source paths and continues after a transfer failure', async () => {
  const copyReqs: FileSyncCopyRequest[] = []
  const sizes: Readonly<Record<string, number>> = { '/sandbox/workspace/exports/bad.json': 3, '/sandbox/workspace/exports/good.json': 7, '/sandbox/workspace/exports/large.json': 20 }
  const ports: FileSyncPorts = {
    copy: async r => { copyReqs.push(r); if (r.source.endsWith('/bad.json')) throw new Error('remote read denied') },
    resolveRemotePath: p => p,
    stat: async r => { const size = sizes[r.path]; return size === undefined ? undefined : { size } },
  }
  const results = await syncPull([
    { localPath: 'downloads/good.json', remotePath: 'exports/good.json' },
    { localPath: 'downloads/bad.json', remotePath: 'exports/bad.json' },
    { localPath: 'downloads/large.json', remotePath: 'exports/large.json' },
  ], ports, { localRoot: '/host/output', maxBytes: 10, remoteRoot: '/sandbox/workspace' })

  expect(results.map(r => r.status)).toEqual(['copied', 'failed', 'skipped'])
  expect(results[1]).toMatchObject({ error: expect.stringContaining('copy failed: remote read denied') })
  expect(results[2]).toMatchObject({ bytes: 20, reason: 'max_bytes_exceeded' })
  expect(copyReqs).toEqual([
    { destination: '/host/output/downloads/good.json', destinationLocation: 'local', direction: 'pull', source: '/sandbox/workspace/exports/good.json', sourceLocation: 'remote' },
    { destination: '/host/output/downloads/bad.json', destinationLocation: 'local', direction: 'pull', source: '/sandbox/workspace/exports/bad.json', sourceLocation: 'remote' },
  ])
})
