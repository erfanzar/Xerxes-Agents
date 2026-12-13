// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { withTempDir } from './support/tempWorkspace.js'

const CLI = join(import.meta.dir, '../src/cli.ts')

async function runCli(args: readonly string[], cwd: string, env: Record<string, string | undefined>) {
  const child = Bun.spawn([process.execPath, CLI, ...args], { cwd, env: { ...process.env, ...env }, stderr: 'pipe', stdout: 'pipe' })
  const [stderr, exitCode] = await Promise.all([new Response(child.stderr).text(), child.exited])
  return { stderr, exitCode }
}

async function probeCli(args: readonly string[], cwd: string, env: Record<string, string | undefined>, waitMs = 600) {
  const child = Bun.spawn([process.execPath, CLI, ...args], { cwd, env: { ...process.env, ...env }, stderr: 'pipe', stdout: 'pipe' })
  try {
    const exitedEarly = await Promise.race([child.exited.then(() => true), Bun.sleep(waitMs).then(() => false)])
    if (!exitedEarly) child.kill()
    const stderr = await new Response(child.stderr).text()
    await child.exited
    return stderr
  } finally { child.kill() }
}

test('telegram CLI rejects a non-numeric or out-of-range --port before starting', () => withTempDir(async root => {
  for (const port of ['not-a-port', '70000']) {
    const { stderr, exitCode } = await runCli(['telegram', '--token', 'test-token', '--port', port], root, { XERXES_HOME: join(root, 'home') })
    expect(exitCode).not.toBe(0); expect(stderr).toContain('telegram --port must be an integer between 0 and 65535')
  }
}, 'xerxes-bun-cli-telegram-port-'))

test('telegram CLI accepts a numeric --port and proceeds past validation', () => withTempDir(async root => {
  const stderr = await probeCli(['telegram', '--token', 'test-token', '--port', '47321'], root, { XERXES_HOME: join(root, 'home') }, 800)
  expect(stderr).not.toContain('telegram --port must be')
}, 'xerxes-bun-cli-telegram-valid-'))

test('telegram CLI rejects non-loopback --host without auth_token and allows loopback or authenticated binds', () => withTempDir(async root => {
  const rejected = await Promise.all(['0.0.0.0', '192.0.2.10', '127.999.999.999'].map((host, idx) =>
    runCli(['telegram', '--token', 'test-token', '--host', host], root, { XERXES_HOME: join(root, `home-${idx}`), XERXES_DAEMON_TOKEN: '' }),
  ))
  for (const item of rejected) {
    expect(item.exitCode).not.toBe(0); expect(item.stderr).toContain('non-loopback WebSocket listeners require control.auth_token')
  }
  await Promise.all([
    { name: 'home-loopback', host: '127.0.0.1', token: '' },
    { name: 'home-authed', host: '0.0.0.0', token: 'synthetic-test-ws-token' },
  ].map(async cfg => {
    const stderr = await probeCli(['telegram', '--token', 'test-token', '--host', cfg.host, '--port', '0'], root, { XERXES_HOME: join(root, cfg.name), XERXES_DAEMON_TOKEN: cfg.token })
    expect(stderr).not.toContain('non-loopback WebSocket listeners require')
  }))
}, 'xerxes-bun-cli-telegram-host-'), 15_000)

test('daemon CLI fails closed on non-loopback websocket_host without auth_token and accepts websocket_auth_token', () => withTempDir(async root => {
  const envRes = await runCli(['daemon', '--project-dir', root], root, { XERXES_HOME: join(root, 'home-env'), XERXES_DAEMON_HOST: '0.0.0.0', XERXES_DAEMON_TOKEN: '' })
  expect(envRes.exitCode).not.toBe(0); expect(envRes.stderr).toContain('non-loopback WebSocket listeners require control.auth_token')

  const writeCfg = async (name: string, control: Record<string, unknown>) => {
    const home = join(root, name)
    await mkdir(join(home, 'daemon'), { recursive: true })
    await writeFile(join(home, 'daemon', 'config.json'), JSON.stringify({ control }), 'utf8')
    return home
  }
  const cfgHome = await writeCfg('home-cfg', { websocket_host: '192.0.2.10', websocket_port: 0 })
  const cfgRes = await runCli(['daemon', '--project-dir', root], root, { XERXES_HOME: cfgHome, XERXES_DAEMON_TOKEN: '' })
  expect(cfgRes.exitCode).not.toBe(0); expect(cfgRes.stderr).toContain('non-loopback WebSocket listeners require control.auth_token')

  const authedHome = await writeCfg('home-cfg-authed', { websocket_host: '0.0.0.0', websocket_port: 0, websocket_auth_token: 'synthetic-ws-config-token' })
  const stderr = await probeCli(['daemon', '--project-dir', root], root, { XERXES_HOME: authedHome, XERXES_DAEMON_TOKEN: '' })
  expect(stderr).not.toContain('non-loopback WebSocket listeners require')
}, 'xerxes-bun-cli-daemon-host-'), 15_000)
