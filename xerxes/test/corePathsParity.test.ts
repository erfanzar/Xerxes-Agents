// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { homedir, tmpdir } from 'node:os'
import { join } from 'node:path'
import { expect, test } from 'bun:test'

import { agentsHome, agentsSubdirFor, xerxesHome, xerxesSubdirFor } from '../src/core/paths.js'

test('core home helpers honor default, blank, and tilde XERXES_HOME values without creating paths', () => {
  const def = join(homedir(), '.xerxes'), notCreated = join(tmpdir(), 'xerxes-core-path-parity-' + crypto.randomUUID())
  for (const [env, want] of [[{}, def], [{ XERXES_HOME: '' }, def], [{ XERXES_HOME: '   ' }, def], [{ XERXES_HOME: '~' }, homedir()], [{ XERXES_HOME: '~/custom-xerxes' }, join(homedir(), 'custom-xerxes')], [{ XERXES_HOME: notCreated }, notCreated]] as const) {
    expect(xerxesHome(env)).toBe(want)
  }
  expect(existsSync(notCreated)).toBe(false)
})

test('core subdirectory helpers retain independent Xerxes and agents homes', () => {
  expect(xerxesSubdirFor({ XERXES_HOME: '/tmp/custom-xerxes' })).toBe('/tmp/custom-xerxes')
  expect(xerxesSubdirFor({ XERXES_HOME: '/tmp/custom-xerxes' }, 'daemon', 'logs')).toBe('/tmp/custom-xerxes/daemon/logs')
  expect(agentsHome('/tmp/home')).toBe('/tmp/home/.agents')
  expect(agentsSubdirFor('/tmp/home', 'skills')).toBe('/tmp/home/.agents/skills')
})
