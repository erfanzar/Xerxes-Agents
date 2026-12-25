// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, expect, test } from 'bun:test'
import { existsSync } from 'node:fs'
import { mkdir, readdir, rm, stat } from 'node:fs/promises'
import { join } from 'node:path'

import { freeDiskBytes, unpackTarGz } from '../src/local/disk.js'
import type { FetchPort } from '../src/local/download.js'
import { canInstallLlamaCpp, installLlamaCpp, managedLlamaServer, MANAGED_LLAMA_CPP } from '../src/local/engineInstall.js'
import { MODEL_CARDS } from '../src/llms/modelCards.js'
import { makeTempDir } from './support/tempWorkspace.js'

let home: string
beforeEach(async () => { home = await makeTempDir('xerxes-engine-') })
afterEach(async () => { await rm(home, { recursive: true, force: true }) })

const mac = { platform: 'darwin', arch: 'arm64' } as const

async function archiveOf(entry: string): Promise<Uint8Array<ArrayBuffer>> {
  const root = join(home, 'src'), file = join(root, entry)
  await mkdir(join(file, '..'), { recursive: true }); await Bun.write(file, '#!/bin/sh\necho version: 1.0.0\n')
  const out = join(home, 'fixture.tar.gz')
  expect(await Bun.spawn(['/usr/bin/tar', '-czf', out, '-C', root, '.']).exited).toBe(0)
  return new Uint8Array(await Bun.file(out).arrayBuffer())
}
const pinned = (bytes: Uint8Array) => ({ sha256: new Bun.CryptoHasher('sha256').update(bytes).digest('hex'), bytes: bytes.byteLength })

test('installs a pinned llama.cpp into the Xerxes folder, ready to run, and downloads it once', async () => {
  const bytes = await archiveOf('build/bin/llama-server'), urls: string[] = []
  const fetch: FetchPort = async url => { urls.push(url); return new Response(bytes, { status: 200 }) }
  const options = { machine: mac, fetch, home, unpack: unpackTarGz, archive: pinned(bytes) }
  const path = await installLlamaCpp(options)
  expect(path).toBe(managedLlamaServer(home)!)
  expect((await stat(path)).mode & 0o111).not.toBe(0)
  expect(urls).toEqual([`https://github.com/ggml-org/llama.cpp/releases/download/b${MANAGED_LLAMA_CPP.build}/llama-b${MANAGED_LLAMA_CPP.build}-bin-macos-arm64.tar.gz`])
  expect(await readdir(join(home, 'local', 'engines'))).toEqual([`llama.cpp-b${MANAGED_LLAMA_CPP.build}`])
  await installLlamaCpp(options)
  expect(urls).toHaveLength(1)
})

test('an archive that is not the pinned one, or holds no engine, installs nothing', async () => {
  const bytes = await archiveOf('README.txt'), fetch: FetchPort = async () => new Response(bytes, { status: 200 })
  await expect(installLlamaCpp({ machine: mac, fetch, home, unpack: unpackTarGz, archive: { ...pinned(bytes), sha256: 'a'.repeat(64) } })).rejects.toMatchObject({ code: 'HASH_MISMATCH' })
  await expect(installLlamaCpp({ machine: mac, fetch, home, unpack: unpackTarGz, archive: pinned(bytes) })).rejects.toMatchObject({ code: 'FILE_NOT_FOUND' })
  expect(managedLlamaServer(home)).toBeUndefined()
  expect(await readdir(join(home, 'local', 'engines'))).toEqual([])
})

test('the pinned build runs every model setup can pick, on both kinds of Mac', () => {
  expect(canInstallLlamaCpp(mac)).toBe(true)
  expect(canInstallLlamaCpp({ platform: 'darwin', arch: 'x64' })).toBe(true)
  expect(canInstallLlamaCpp({ platform: 'linux', arch: 'x64' })).toBe(false)
  for (const card of MODEL_CARDS) expect(MANAGED_LLAMA_CPP.build).toBeGreaterThanOrEqual(card.llamaServer?.minLlamaCpp?.build ?? 0)
})

test('free disk space is read for a folder that does not exist yet', async () => {
  expect(existsSync(join(home, 'a/b/c'))).toBe(false)
  expect(await freeDiskBytes(join(home, 'a/b/c'))).toBeGreaterThan(0)
})
