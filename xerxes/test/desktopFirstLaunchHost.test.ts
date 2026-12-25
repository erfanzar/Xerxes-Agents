// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** What the app prepares by itself before the first message, and what it leaves alone until it is asked for. */

import { expect, test } from 'bun:test'
import { existsSync } from 'node:fs'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { isPreviewFrameUrl } from '../src/desktop/main/previewFrames.js'
import { runBunProviderAccountLogin, SIGN_IN_CANCELLED } from '../src/desktop/main/providerAccountLogin.js'
import { defaultWorkspaceDirectory, loadDesktopWorkspace, openDesktopWorkspace, saveDesktopWorkspace } from '../src/desktop/main/workspaceSettings.js'
import { NO_UPDATES_MESSAGE, UPDATE_REPOSITORY } from '../src/desktop/main/appUpdate.js'
import { InMemoryDaemonRuntime } from '../src/daemon/runtime.js'
import { DaemonServer } from '../src/daemon/server.js'
import { ensureDaemonCompanionClis } from '../src/runtime/companionInstall.js'
import { SCREEN_CONTROL_FILE, screenControlOn } from '../src/runtime/cuaDriverConfig.js'
import { InMemoryDaemonClient } from './support/daemonHarness.js'
import { withTempDir } from './support/tempWorkspace.js'

test('a first launch opens a folder of its own; a saved folder is kept', () => withTempDir(async root => {
  const file = join(root, 'workspaces.json'), folder = join(root, 'Xerxes')
  expect(defaultWorkspaceDirectory({}, root)).toBe(folder)
  expect(defaultWorkspaceDirectory({ XERXES_DEFAULT_WORKSPACE: 'not/absolute' }, root)).toBe(folder)
  expect(openDesktopWorkspace(file, folder)).toBe(folder)
  expect(existsSync(folder)).toBe(true)
  const mine = join(root, 'mine'); await mkdir(mine); saveDesktopWorkspace(file, mine)
  expect(openDesktopWorkspace(file, folder)).toBe(mine)
  expect(loadDesktopWorkspace(file)).toBe(mine)
}, 'xerxes-first-folder-'))

test('nothing about screen control is set up until the owner turns it on', () => withTempDir(async home => {
  expect(screenControlOn(home)).toBe(false)
  for (const [saved, on] of [['{"enabled":false}', false], ['not json', false], ['{"enabled":true}', true]] as const) {
    await writeFile(join(home, SCREEN_CONTROL_FILE), saved); expect(screenControlOn(home)).toBe(on)
  }
}, 'xerxes-screen-control-'))

test('another company’s program is installed only when the chosen source needs it', async () => {
  const ran: string[] = []
  const install = (only: readonly ('claude' | 'codex')[]) => ensureDaemonCompanionClis({
    environment: { HOME: '/nowhere' }, home: '/nowhere', find: () => undefined, autoInstall: true, only,
    run: async argv => { ran.push(argv.join(' ')); return { code: 1, output: 'offline' } },
  })
  expect(await install([])).toMatchObject({ claude: { status: 'skipped' }, codex: { status: 'skipped' }, agy: { status: 'skipped' } })
  expect(ran).toEqual([])
  expect(await install(['claude'])).toMatchObject({ claude: { status: 'failed' }, codex: { status: 'skipped' } })
  expect(ran.length).toBeGreaterThan(0); expect(ran.join('\n')).not.toContain('codex')
})

test('a cancelled sign-in stops its helper at once and says so', () => withTempDir(async root => {
  const entry = join(root, 'helper.ts'), stop = new AbortController()
  await writeFile(entry, 'console.log(JSON.stringify({ type: "authorization_url", url: "https://example.com/sign-in" })); setInterval(() => {}, 1000)\n')
  const login = runBunProviderAccountLogin('account-1', { entry, env: { ...process.env, XERXES_BUN: process.execPath }, signal: stop.signal, onAuthorizationUrl: () => stop.abort() })
  await expect(login).rejects.toThrow(SIGN_IN_CANCELLED)
  await expect(runBunProviderAccountLogin('account-1', { entry, signal: stop.signal })).rejects.toThrow(SIGN_IN_CANCELLED)
}, 'xerxes-login-cancel-'))

test('a preview frame may show offline content and the built-in PDF viewer, and go nowhere else', () => {
  for (const url of ['blob:file:///6f0c', 'about:blank', 'about:srcdoc', 'chrome-extension://mhjfbmdgcfjbbpaeojofohoefgiehjai/index.html']) expect({ url, allowed: isPreviewFrameUrl(url) }).toEqual({ url, allowed: true })
  for (const url of ['https://example.com', 'file:///etc/passwd', 'data:text/html,x', 'about:blank#x', 'chrome-extension://aaaabbbbccccddddeeeeffffgggghhhh/index.html', 'https://chrome-extension://mhjfbmdgcfjbbpaeojofohoefgiehjai/']) expect({ url, allowed: isPreviewFrameUrl(url) }).toEqual({ url, allowed: false })
})

test('this build says it does not update itself, and names no project to update from', () => {
  expect(UPDATE_REPOSITORY).toBeNull()
  expect(NO_UPDATES_MESSAGE).toContain('Install a newer build')
})

test('the model list for a first launch comes without an account', () => withTempDir(async root => {
  const server = new DaemonServer({ runtime: new InMemoryDaemonRuntime(undefined, { currentProjectDirectory: root, sessionDirectory: join(root, 'sessions') }), socketPath: join(root, 'daemon.sock') })
  const client = new InMemoryDaemonClient(server, 'first')
  try {
    const { ok, makers } = await client.call('model.featured') as { ok: boolean; makers: { name: string; models: { id: string; name: string }[] }[] }
    expect(ok).toBe(true)
    expect(makers.map(m => m.name)).toEqual(expect.arrayContaining(['Anthropic', 'OpenAI', 'Google']))
    for (const maker of makers) expect(maker.models.length).toBeGreaterThan(0)
  } finally { client.close(); await server.stop() }
}, 'xerxes-featured-'))
