// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { homedir, tmpdir } from 'node:os'
import { join } from 'node:path'

import { expect, test } from 'bun:test'

import { xerxesHome } from '../src/daemon/paths.js'
import { ensureDaemonCompanionClis } from '../src/runtime/companionInstall.js'

test('test runs never resolve to the developer\'s real Xerxes home', () => {
  // bunfig.toml preloads test/support/isolatedHome.ts. Without it, a runtime
  // built with no session directory writes fixture chats into ~/.xerxes.
  expect(xerxesHome()).not.toBe(join(homedir(), '.xerxes'))
  expect(xerxesHome().startsWith(tmpdir()) || xerxesHome().startsWith('/private' + tmpdir())).toBe(true)
})

test('test daemons cannot install missing global companion CLIs', async () => {
  const installs: string[][] = []
  const result = await ensureDaemonCompanionClis({ find: () => undefined, run: async argv => {
    installs.push([...argv]); return { code: 1, output: 'unexpected installation' }
  } })
  expect(installs).toEqual([])
  expect(result.codex.status).toBe('skipped')
  expect(result.claude.status).toBe('skipped')
})
