// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { AGY_TERMS_URL, cliSearchDirectories, ensureLocalProviderClis, installLocalAgyCli, probeLocalProviderClis } from '../src/desktop/main/localProviderSetup.js'
import { withTempDir } from './support/tempWorkspace.js'

test('a CLI installed in ~/.bun/bin or ~/.local/bin counts even when PATH omits it', () => withTempDir(async home => {
  expect(await probeLocalProviderClis({ PATH: '/nonexistent' }, home)).toEqual({ claude: false, codex: false, agy: false })
  await Promise.all([mkdir(join(home, '.bun', 'bin'), { recursive: true }), mkdir(join(home, '.local', 'bin'), { recursive: true })])
  await Promise.all([writeFile(join(home, '.bun', 'bin', 'claude'), '#!/bin/sh\n', { mode: 0o755 }), writeFile(join(home, '.local', 'bin', 'agy'), '#!/bin/sh\n', { mode: 0o755 })])
  expect(await probeLocalProviderClis({ PATH: '/nonexistent' }, home)).toEqual({ claude: true, codex: false, agy: true })
  expect(cliSearchDirectories(home)[0]).toBe(join(home, '.bun', 'bin'))
  expect(cliSearchDirectories(home)[1]).toBe(join(home, '.local', 'bin'))
}, 'local-cli-home-'))

test('only missing automatic CLIs (claude, codex) are installed by default; agy is strictly opt-in', async () => {
  const installed: string[] = [], status = { claude: false, codex: true, agy: false }
  const after = await ensureLocalProviderClis({ probe: async () => ({ ...status }), install: async n => { installed.push(n); status[n] = true } })
  expect(installed).toEqual(['claude']); expect(after).toEqual({ claude: true, codex: true, agy: false })
  installed.length = 0
  await expect(ensureLocalProviderClis({ probe: async () => ({ claude: false, codex: false, agy: false }), install: async n => { installed.push(n); throw new Error('network down') } })).rejects.toThrow('did not finish')
  expect(installed).toEqual(['claude', 'codex'])
})

test('explicit installLocalAgyCli installs agy with Terms notice and verifies PATH', async () => {
  const installed: string[] = [], progress: string[] = [], status = { claude: false, codex: false, agy: false }
  const after = await installLocalAgyCli({ probe: async () => ({ ...status }), install: async n => { installed.push(n); status[n] = true }, onProgress: m => progress.push(m) })
  expect(installed).toEqual(['agy']); expect(after).toEqual({ claude: false, codex: false, agy: true })
  expect(progress.join('\n')).toContain(AGY_TERMS_URL)
  await expect(installLocalAgyCli({ probe: async () => ({ claude: false, codex: false, agy: false }), install: async () => {} })).rejects.toThrow(AGY_TERMS_URL)
})

test('an already-complete computer installs nothing', async () => {
  const installed: string[] = []
  expect(await ensureLocalProviderClis({ probe: async () => ({ claude: true, codex: true, agy: true }), install: async n => { installed.push(n) } })).toEqual({ claude: true, codex: true, agy: true })
  expect(installed).toEqual([])
})
