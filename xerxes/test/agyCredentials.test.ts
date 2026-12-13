// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { EventEmitter } from 'node:events'
import { mkdir, stat, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { Readable, Writable } from 'node:stream'

import { expect, test } from 'bun:test'

import { loadAgyRuntimeEnv } from '../src/auth/agyRuntimeEnv.js'
import { ProviderAccountRegistry } from '../src/auth/providerAccountRegistry.js'
import { createBridge } from '../src/desktop/bridgeApi.js'
import {
  AgyCredentialTransfer, adcCredentialsPath, agyOauthTokenPath, inspectLocalAgyCredentials,
  remoteAgyReceipt, remoteAgyReceiverSource, spawnAgySecretWriter, type AgyRemoteSyncPayload,
} from '../src/desktop/main/agyCredentials.js'
import { CODEX_PACKAGE, ensureAgyCli, ensureCodexCli, ensureDaemonCompanionClis, runInstallCommand } from '../src/runtime/companionInstall.js'
import { withTempDir } from './support/tempWorkspace.js'

const target = { alias: 'gpu', target: 'user@example.com', workspacePath: '/work/repo' }

async function runReceiver(home: string, payload: unknown, extraEnv: Record<string, string> = {}) {
  const proc = Bun.spawn([process.execPath, '-e', remoteAgyReceiverSource()], {
    stdin: new TextEncoder().encode(JSON.stringify(payload)),
    stdout: 'pipe', stderr: 'pipe',
    env: { ...process.env, HOME: home, ...extraEnv },
  })
  const [stdout, stderr, code] = await Promise.all([new Response(proc.stdout).text(), new Response(proc.stderr).text(), proc.exited])
  return { stdout, stderr, code }
}

test('inspectLocalAgyCredentials reports available modes without ever exposing secrets or offering the agy sign-in for transfer', () => withTempDir(async home => {
  const adcSecret = 'super-secret-adc-refresh-token'
  const geminiSecret = 'AIzaSy-secret-gemini-key'
  await mkdir(join(home, '.local', 'bin'), { recursive: true })
  await writeFile(join(home, '.local', 'bin', 'agy'), '#!/bin/sh\n', { mode: 0o755 })
  await mkdir(join(home, '.config', 'gcloud'), { recursive: true })
  await writeFile(adcCredentialsPath(home), JSON.stringify({
    type: 'authorized_user', quota_project_id: 'demo-proj', refresh_token: adcSecret, client_secret: 'client-secret-value',
  }), { mode: 0o600 })

  const registry = new ProviderAccountRegistry(join(home, 'accounts'), join(home, 'profiles.json'))
  await registry.createGemini('Work', geminiSecret, 'gemini-2.5-flash')
  const status = await inspectLocalAgyCredentials({ home, env: { PATH: '/nonexistent' }, registry, hasKeyringEntry: async () => true }, { destination: target.target })

  expect(status.agyInstalled).toBe(true)
  expect(status.canSync).toBe(true)
  expect(status.recommendedMode).toBe('adc')
  expect(status.sources.map(s => [s.mode, s.available, s.headlessSafe, s.transferable])).toEqual([
    ['keyring', true, false, false], ['adc', true, true, true], ['gemini_api_key', true, true, true],
  ])
  const serialized = JSON.stringify(status)
  expect(serialized).not.toContain(adcSecret)
  expect(serialized).not.toContain(geminiSecret)
  expect(serialized).not.toContain('client-secret-value')
}))

test('the remote receiver refuses an Antigravity sign-in payload and writes no token file', () => withTempDir(async remoteHome => {
  const { stdout, code } = await runReceiver(remoteHome, {
    kind: 'agy', mode: 'keyring', secret: 'go-keyring-base64:secret', oauthToken: { token: { access_token: 'secret-access' } },
  }, { DBUS_SESSION_BUS_ADDRESS: '' })
  expect(code).not.toBe(0)
  expect(() => remoteAgyReceipt(stdout)).toThrow('not acknowledged')
  expect(await Bun.file(agyOauthTokenPath(remoteHome)).exists()).toBe(false)
  expect(remoteAgyReceiverSource()).not.toContain('antigravity-oauth-token')
  expect(remoteAgyReceiverSource()).not.toContain('add-generic-password')
}))

test('agy SSH writer sends credentials over stdin only and receiver writes mode 0600 files cleanly', async () => {
  const secret = 'AIzaSy-never-in-argv-secret'
  let argv = ''
  let stdin = ''
  const child = new EventEmitter() as EventEmitter & { stdin: Writable; stdout: Readable; kill: () => void }
  child.stdin = new Writable({
    write(chunk, _enc, cb) {
      stdin += String(chunk)
      cb()
      queueMicrotask(() => {
        child.stdout.push(`${JSON.stringify({ ok: true, provider: 'agy', mode: 'gemini_api_key' })}\n`)
        child.emit('close', 0)
      })
    },
  })
  child.stdout = new Readable({ read() {} })
  child.kill = () => {}

  const output = await spawnAgySecretWriter(
    target, { kind: 'agy', mode: 'gemini_api_key', apiKey: secret }, new AbortController().signal, 1000,
    (_bin, args) => { argv = args.join(' '); return child as never },
  )
  expect(remoteAgyReceipt(output)).toBe('gemini_api_key')
  expect(argv).not.toContain(secret)
  expect(stdin).toContain(secret)
  expect(remoteAgyReceiverSource()).not.toContain(secret)

  await withTempDir(async remoteHome => {
    await Bun.write(join(remoteHome, '.gemini', 'config', 'config.json'), JSON.stringify({ theme: 'dark', userSettings: { existingFlag: true } }))
    await Bun.write(join(remoteHome, '.gemini', 'antigravity-cli', 'settings.json'), JSON.stringify({ customOption: 'keep-me' }))

    const adcRes = await runReceiver(remoteHome, {
      kind: 'agy', mode: 'adc',
      adc: { type: 'authorized_user', refresh_token: 'adc-secret-tok', quota_project_id: 'proj-1' }, quotaProject: 'proj-1',
    } satisfies AgyRemoteSyncPayload)
    expect(adcRes.code).toBe(0)
    expect(remoteAgyReceipt(adcRes.stdout)).toBe('adc')
    expect(adcRes.stdout).not.toContain('adc-secret-tok')

    const adcFile = join(remoteHome, '.config', 'gcloud', 'application_default_credentials.json')
    expect((await stat(adcFile)).mode & 0o777).toBe(0o600)
    expect(await Bun.file(adcFile).json()).toMatchObject({ type: 'authorized_user', refresh_token: 'adc-secret-tok' })
    expect(await Bun.file(join(remoteHome, '.gemini', 'config', 'config.json')).json()).toEqual({ theme: 'dark', userSettings: { existingFlag: true, enableAdc: true } })

    const keyRes = await runReceiver(remoteHome, { kind: 'agy', mode: 'gemini_api_key', apiKey: secret } satisfies AgyRemoteSyncPayload)
    expect(keyRes.code).toBe(0)
    expect(remoteAgyReceipt(keyRes.stdout)).toBe('gemini_api_key')
    expect(keyRes.stdout).not.toContain(secret)
    expect(await Bun.file(join(remoteHome, '.gemini', 'antigravity-cli', 'settings.json')).json()).toEqual({ customOption: 'keep-me', modelProvider: 'gemini' })

    expect(await loadAgyRuntimeEnv(remoteHome)).toEqual({ AGY_ADC_AUTH: 'true', GOOGLE_CLOUD_QUOTA_PROJECT: 'proj-1', GEMINI_API_KEY: secret })
    expect((await stat(join(remoteHome, '.xerxes', 'provider-accounts', 'agy', 'env.json'))).mode & 0o777).toBe(0o600)
  })
})

test('AgyCredentialTransfer enforces one-use unexpired reviews and never transfers the Antigravity sign-in', () => withTempDir(async home => {
  await mkdir(join(home, '.config', 'gcloud'), { recursive: true })
  await writeFile(adcCredentialsPath(home), JSON.stringify({ type: 'authorized_user', refresh_token: 'secret-tok' }), { mode: 0o600 })
  let now = 10_000
  const sent: AgyRemoteSyncPayload[] = []
  const manager = new AgyCredentialTransfer(
    target, { home, env: { PATH: '/nonexistent' }, hasKeyringEntry: async () => true }, () => now,
    async payload => { sent.push(payload); return JSON.stringify({ ok: true, provider: 'agy', mode: payload.mode }) },
  )

  const review = await manager.reviewSync('adc') as { review: string; expires_at: number }
  expect(await manager.confirmSync(review.review, true)).toEqual({ ok: true, provider: 'agy', mode: 'adc', destination: target.target })
  expect(sent).toHaveLength(1)
  await expect(manager.confirmSync(review.review, true)).rejects.toThrow('expired')

  const expiring = await manager.reviewSync('adc') as { review: string; expires_at: number }
  now = expiring.expires_at + 1
  await expect(manager.confirmSync(expiring.review, true)).rejects.toThrow('expired')

  await expect(manager.reviewSync('keyring')).rejects.toThrow('agy acp --login')
  expect(sent).toHaveLength(1)
}))

test('companion installer supports explicit --agy with Terms notice and never auto-installs agy without opt-in', async () => {
  const dryRunLines: string[] = []
  const dryRun = await runInstallCommand(['--agy', '--dry-run'], {
    findExecutable: () => null, run: async () => { throw new Error('dry-run must not spawn') }, write: l => dryRunLines.push(l),
  })
  expect(dryRun.status).toBe('dry-run')
  expect(dryRunLines[0]).toContain('https://antigravity.google/cli/install.sh')
  expect(dryRunLines[0]).not.toContain('--skip-aliases')
  expect(dryRunLines[0]).not.toContain('--skip-path')
  expect(dryRunLines.join('\n')).toContain('https://antigravity.google/terms/')

  const installLines: string[] = []
  const installRan: string[][] = []
  const explicit = await runInstallCommand(['--agy'], {
    findExecutable: () => null, run: async argv => { installRan.push([...argv]); return 0 }, write: l => installLines.push(l),
  })
  expect(explicit.status).toBe('installed')
  expect(installRan).toHaveLength(1)
  expect(installLines.join('\n')).toContain('https://antigravity.google/terms/')

  await expect(ensureAgyCli({
    environment: {}, find: () => undefined, run: async () => { throw new Error('must not auto-install agy without explicit opt-in') },
  })).rejects.toThrow('https://antigravity.google/terms/')
  await expect(ensureAgyCli({
    environment: { XERXES_AUTO_INSTALL_AGY: '0' }, find: () => undefined, run: async () => { throw new Error('must not run') },
  })).rejects.toThrow('automatic install is off')

  let installed: string | undefined
  const runs: string[][] = []
  const host = {
    explicitOptIn: true, find: () => installed,
    run: async (argv: readonly string[]) => { runs.push([...argv]); await Bun.sleep(10); installed = '/tmp/me/.local/bin/agy'; return { code: 0, output: '' } },
  }
  const [first, second] = await Promise.all([ensureAgyCli(host), ensureAgyCli(host)])
  expect(first).toEqual({ path: '/tmp/me/.local/bin/agy', status: 'installed' })
  expect(second).toEqual(first)
  expect(runs).toHaveLength(1)
})

test('ensureCodexCli and ensureDaemonCompanionClis install claude/codex independently and never auto-install agy', async () => {
  let codexBin: string | undefined
  const codexRuns: string[][] = []
  const codexHost = {
    autoInstall: true, bunExecutable: '/opt/bun', find: () => codexBin,
    run: async (argv: readonly string[]) => { codexRuns.push([...argv]); await Bun.sleep(10); codexBin = '/tmp/me/.bun/bin/codex'; return { code: 0, output: '' } },
  }
  const [c1, c2] = await Promise.all([ensureCodexCli(codexHost), ensureCodexCli(codexHost)])
  expect(c1).toEqual({ path: '/tmp/me/.bun/bin/codex', status: 'installed' })
  expect(c2).toEqual(c1)
  expect(codexRuns).toEqual([['/opt/bun', 'add', '--global', CODEX_PACKAGE]])

  const bins: Partial<Record<'claude' | 'codex' | 'agy', string>> = { claude: '/usr/local/bin/claude' }
  const seenCommands: string[] = []
  const result = await ensureDaemonCompanionClis({
    autoInstall: true, bunExecutable: '/opt/bun', find: name => bins[name],
    run: async argv => {
      const joined = argv.join(' ')
      seenCommands.push(joined)
      if (joined.includes(CODEX_PACKAGE)) return { code: 1, output: 'registry temporarily unreachable' }
      if (joined.includes('antigravity.google')) throw new Error('daemon startup must never auto-install agy')
      return { code: 0, output: '' }
    },
  })
  expect(result.claude).toEqual({ status: 'present', path: '/usr/local/bin/claude' })
  expect(result.codex.status).toBe('failed')
  expect(result.agy.status).toBe('skipped')
  if (result.agy.status === 'skipped') {
    expect(result.agy.reason).toContain('xerxes install --agy')
    expect(result.agy.reason).toContain('https://antigravity.google/terms/')
  }
  expect(seenCommands.some(c => c.includes(CODEX_PACKAGE))).toBe(true)
  expect(seenCommands.some(c => c.includes('antigravity.google'))).toBe(false)

  const presentAgy = await ensureDaemonCompanionClis({
    autoInstall: false, find: name => (name === 'agy' ? '/tmp/me/.local/bin/agy' : undefined),
    run: async () => { throw new Error('must not run') },
  })
  expect(presentAgy.agy).toEqual({ status: 'present', path: '/tmp/me/.local/bin/agy' })

  const skipped = await ensureDaemonCompanionClis({
    environment: { XERXES_AUTO_INSTALL_COMPANIONS: '0' }, find: () => undefined,
    run: async () => { throw new Error('must not run when disabled') },
  })
  expect(skipped.claude.status).toBe('skipped')
  expect(skipped.codex.status).toBe('skipped')
  expect(skipped.agy.status).toBe('skipped')
})

test('desktop bridge forwards agy credential transfer and provider-setup actions, and has no in-app agy sign-in', async () => {
  const calls: unknown[][] = []
  const bridge = createBridge({ invoke: async (...args) => { calls.push(args); return { ok: true } }, on: () => () => {}, setZoomFactor: () => {} })
  await bridge.accounts('agy-status', {})
  await bridge.accounts('agy-sync-review', { mode: 'adc' })
  await bridge.accounts('agy-sync', { review: 'rev-1', confirm: true })
  await bridge.remote('provider-setup', {})
  expect(calls.map(c => [c[0], c[1]])).toEqual([
    ['desktop:accounts', 'agy-status'], ['desktop:accounts', 'agy-sync-review'], ['desktop:accounts', 'agy-sync'], ['desktop:remote', 'provider-setup'],
  ])
  for (const removed of ['agy-login-start', 'agy-login-complete', 'agy-login-cancel']) {
    await expect(Promise.resolve().then(() => bridge.accounts(removed as never, {}))).rejects.toThrow()
  }
  expect(calls).toHaveLength(4)
})

test('agyCredentials never reads Antigravity keyring secrets on Linux via secret-tool lookup or search', async () => {
  const source = await Bun.file(new URL('../src/desktop/main/agyCredentials.ts', import.meta.url)).text()
  expect(source).not.toContain("'lookup'")
  expect(source).not.toContain("'secret-tool'")
  expect(source).not.toContain("'-w'")
  expect(source).toContain('org.freedesktop.Secret.Service.SearchItems')
})
