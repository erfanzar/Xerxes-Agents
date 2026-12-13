// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, beforeEach, expect, test } from 'bun:test'
import { createHash } from 'node:crypto'
import { homedir } from 'node:os'
import { join } from 'node:path'
import { daemonPaths as runtimePaths } from '../src/daemon/paths.js'
import { daemonAddress } from '../src/desktop/main/spawn.js'
import { daemonPaths as gatewayPaths } from '../src/ui/gatewayClient.js'

const PROJECT = '/fixture/some-project', PLATFORMS = ['darwin', 'linux', 'win32'] as const
const DIGEST = 'global-' + createHash('sha256').update(join(homedir(), '.xerxes'), 'utf8').digest('hex').slice(0, 16)
let savedSocket: string | undefined, savedHome: string | undefined

beforeEach(() => { savedSocket = process.env.XERXES_DAEMON_SOCKET; savedHome = process.env.XERXES_HOME; delete process.env.XERXES_DAEMON_SOCKET; delete process.env.XERXES_HOME })
afterEach(() => {
  if (savedSocket === undefined) delete process.env.XERXES_DAEMON_SOCKET; else process.env.XERXES_DAEMON_SOCKET = savedSocket
  if (savedHome === undefined) delete process.env.XERXES_HOME; else process.env.XERXES_HOME = savedHome
})

test('posix default lands beside the pid file under ~/.xerxes/daemon', () => {
  const a = daemonAddress(PROJECT)
  expect(a.socketPath).toBe(join(homedir(), '.xerxes', 'daemon', `${DIGEST}.sock`))
  expect(a.pidPath).toBe(join(homedir(), '.xerxes', 'daemon', `${DIGEST}.pid`))
})

test('desktop derivation equals the TUI gateway client on every platform', () => {
  for (const platform of PLATFORMS) expect({ platform, ...daemonAddress(PROJECT, undefined, platform) }).toEqual({ platform, ...gatewayPaths(PROJECT, platform) })
})

test('windows resolves a named pipe; the pid file stays on disk', () => {
  const a = daemonAddress(PROJECT, undefined, 'win32')
  expect(a.socketPath).toBe(`\\\\.\\pipe\\xerxes-${DIGEST}`); expect(a.pidPath.endsWith(`${DIGEST}.pid`)).toBe(true)
})

test('XERXES_HOME and XERXES_DAEMON_SOCKET behave identically on both sides', () => {
  process.env.XERXES_HOME = '/tmp/alt-home'; process.env.XERXES_DAEMON_SOCKET = '  /tmp/override.sock  '
  for (const platform of PLATFORMS) expect({ platform, ...daemonAddress(PROJECT, undefined, platform) }).toEqual({ platform, ...gatewayPaths(PROJECT, platform) })
  expect(daemonAddress(PROJECT).socketPath).toBe('/tmp/override.sock')
  expect(daemonAddress(PROJECT).pidPath).toBe(join('/tmp/alt-home', 'daemon', `global-${createHash('sha256').update('/tmp/alt-home').digest('hex').slice(0, 16)}.pid`))
})

test('two projects use the same daemon; different user homes do not', () => {
  expect(daemonAddress('/a')).toEqual(daemonAddress('/b'))
  expect(daemonAddress('/a', { XERXES_HOME: '/one' }, 'win32')).not.toEqual(daemonAddress('/a', { XERXES_HOME: '/two' }, 'win32'))
})

test('runtime, desktop and TUI normalize configured home identically', () => {
  for (const home of ['~', '~/.xerxes', '/tmp/another-home']) {
    process.env.XERXES_HOME = home
    for (const platform of PLATFORMS) {
      const expected = runtimePaths('/first', process.env, platform)
      expect(daemonAddress('/second', process.env, platform)).toEqual(expected)
      expect(gatewayPaths('/third', platform)).toEqual(expected)
    }
  }
})
