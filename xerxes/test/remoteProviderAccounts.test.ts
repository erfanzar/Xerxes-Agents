// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { EventEmitter } from 'node:events'
import { stat, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { Readable, Writable } from 'node:stream'
import { expect, test } from 'bun:test'

import { ProviderAccountRegistry } from '../src/auth/providerAccountRegistry.js'
import { ProviderAccountDirectory } from '../src/desktop/main/providerAccounts.js'
import { remoteProfileReceipt, remoteProfileReceiverSource, spawnSecretWriter } from '../src/desktop/main/remoteCredentials.js'
import { AGY_TERMS_URL, ensureRemoteProviderClis, installRemoteAgyCli, parseProviderCliProbe } from '../src/desktop/main/remoteProviderSetup.js'
import { withTempDir } from './support/tempWorkspace.js'

const target = { alias: 'host', target: 'user@example.com', workspacePath: '/work/repo' }

async function runReceiver(home: string, payload: unknown): Promise<{ code: number; stdout: string }> {
  const child = Bun.spawn([process.execPath, '-e', remoteProfileReceiverSource()], {
    stdin: new TextEncoder().encode(JSON.stringify(payload)), stdout: 'pipe', stderr: 'pipe', env: { ...process.env, HOME: home },
  })
  const stdout = await new Response(child.stdout).text()
  return { code: await child.exited, stdout }
}

test('missing Claude and Codex are installed on the SSH host while agy is strictly opt-in', async () => {
  const calls: string[][] = [], out = ['XERXES_PROVIDER_CLIS {"claude":false,"codex":false,"agy":false}', 'XERXES_PROVIDER_CLIS {"claude":true,"codex":true,"agy":false}']
  const status = await ensureRemoteProviderClis(target, new AbortController().signal, async (_b, args) => { calls.push(args); return calls.length === 1 ? out[0]! : out[1]! })
  expect(status).toEqual({ claude: true, codex: true, agy: false })
  expect(calls).toHaveLength(4)
  expect(calls[1]!.join(' ')).toContain('@anthropic-ai/claude-code')
  expect(calls[2]!.join(' ')).toContain('@openai/codex')
  expect(calls.some(a => a.join(' ').includes('antigravity.google'))).toBe(false)
  expect(parseProviderCliProbe(out[1]!)).toEqual(status)
})

test('explicit installRemoteAgyCli installs only agy on the SSH host and references Terms on failure', async () => {
  const calls: string[][] = [], out = ['XERXES_PROVIDER_CLIS {"claude":false,"codex":false,"agy":false}', 'XERXES_PROVIDER_CLIS {"claude":false,"codex":false,"agy":true}']
  const status = await installRemoteAgyCli(target, new AbortController().signal, async (_b, args) => { calls.push(args); return calls.length === 1 ? out[0]! : out[1]! })
  expect(status).toEqual({ claude: false, codex: false, agy: true })
  expect(calls).toHaveLength(3)
  expect(calls[1]!.join(' ')).toContain('https://antigravity.google/cli/install.sh')
  expect(calls[1]!.join(' ')).toContain('bash "$tmp"')
  expect(calls[1]!.join(' ')).not.toContain('--skip-aliases')
  expect(calls[1]!.join(' ')).not.toContain('--skip-path')
  await expect(installRemoteAgyCli(target, new AbortController().signal, async () => out[0]!)).rejects.toThrow(AGY_TERMS_URL)
})

test('credential payloads use stdin only and receiver output contains no secret', async () => {
  const secret = 'sk-test-never-in-argv', profile = { name: 'work', base_url: 'https://provider.test/v1', api_key: secret, model: 'model-a' }
  let argv = '', stdin = ''
  const child = new EventEmitter() as EventEmitter & { stdin: Writable; stdout: Readable; kill: () => void }
  child.stdin = new Writable({ write(chunk, _enc, cb) { stdin += String(chunk); cb(); queueMicrotask(() => { child.stdout.push(JSON.stringify({ ok: true, profile: 'work' }) + '\n'); child.emit('close', 0) }) } })
  child.stdout = new Readable({ read() {} }); child.kill = () => {}
  const output = await spawnSecretWriter(target, profile, new AbortController().signal, 1000, (_b, args) => { argv = args.join(' '); return child as never })
  expect(remoteProfileReceipt(output)).toBe('work')
  expect(argv).not.toContain(secret)
  expect(stdin).toContain(secret)
  expect(remoteProfileReceiverSource()).not.toContain(secret)
  expect(remoteProfileReceiverSource()).toContain('mode: 0o600')
})

test('an already cancelled transfer never starts a credential writer', async () => {
  const controller = new AbortController(); controller.abort(); let started = false
  await expect(spawnSecretWriter(target, { name: 'work', base_url: 'https://provider.test/v1', api_key: 'fixture-key', model: 'fixture' }, controller.signal, 1000, () => { started = true; throw new Error('Must not spawn') })).rejects.toThrow('cancelled')
  expect(started).toBe(false)
})

test('the remote receiver preserves other profiles and writes mode 0600 atomically', () => withTempDir(async dir => {
  const home = join(dir, '.xerxes')
  await Bun.write(join(home, 'profiles.json'), JSON.stringify({ active: 'other', profiles: { other: { base_url: 'https://other.test', api_key: 'other-secret', model: 'other-model' } } }))
  const { code, stdout } = await runReceiver(dir, { name: 'work', base_url: 'https://provider.test/v1', api_key: 'secret', model: 'model-a' })
  expect(code).toBe(0); expect(stdout).toContain('"profile":"work"'); expect(stdout).not.toContain('secret')
  const doc = await Bun.file(join(home, 'profiles.json')).json() as { active: string; profiles: Record<string, { api_key: string }> }
  expect(doc.active).toBe('other'); expect(doc.profiles.other?.api_key).toBe('other-secret'); expect(doc.profiles.work?.api_key).toBe('secret')
  expect((await stat(join(home, 'profiles.json'))).mode & 0o777).toBe(0o600)
}, 'xerxes-profile-receiver-'))

test('the receiver stores an isolated OAuth account and linked profile without echoing tokens', () => withTempDir(async dir => {
  const accountId = '11111111-1111-4111-8111-111111111111'
  const { code, stdout } = await runReceiver(dir, {
    kind: 'claude', accountId, label: 'work', credential: { access: 'oauth-access', refresh: 'oauth-refresh', expires: 4102444800 },
    profile: { name: 'claude-work', base_url: 'https://api.anthropic.com', api_key: '', model: 'claude-sonnet-4-5', provider: 'anthropic', oauth_account_id: accountId },
  })
  expect(code).toBe(0); expect(stdout).toContain('"profile":"claude-work"'); expect(stdout).not.toContain('oauth-access')
  const root = join(dir, '.xerxes')
  expect((await Bun.file(join(root, 'provider-accounts', accountId, 'auth', 'anthropic-oauth.json')).json() as { access: string }).access).toBe('oauth-access')
  expect((await Bun.file(join(root, 'profiles.json')).json() as { profiles: Record<string, { oauth_account_id?: string }> }).profiles['claude-work']?.oauth_account_id).toBe(accountId)
}, 'xerxes-oauth-receiver-'))

test('synced OAuth accounts retain identity, readable quota, and remote settings', () => withTempDir(async dir => {
  const registry = new ProviderAccountRegistry(join(dir, 'source-accounts'), join(dir, 'source-profiles.json'))
  const remoteHome = join(dir, 'remote'), remoteRoot = join(remoteHome, '.xerxes')
  const remoteRegistry = new ProviderAccountRegistry(join(remoteRoot, 'provider-accounts'), join(remoteRoot, 'profiles.json'))
  await Bun.write(join(remoteRoot, 'profiles.json'), JSON.stringify({ active: 'existing', retained_setting: { enabled: true }, profiles: { existing: { name: 'existing', base_url: 'http://localhost:8080/v1', provider: 'openai', api_key: '', model: 'local-fixture', sampling: {}, data_trust: 'local', prompt_profile: 'lean' } } }))
  for (const kind of ['claude', 'claude-code', 'codex'] as const) {
    const account = await registry.create(kind, kind)
    const credential = kind === 'codex' ? { tokens: { access_token: 'fixture-codex', refresh_token: 'fixture-refresh', token_type: 'Bearer', expires_at: 4102444800, scopes: [] } } : { access: 'fixture-claude', refresh: 'fixture-refresh', expires: 4102444800 }
    await Bun.write(join(dir, 'source-accounts', account.id, ...(kind === 'codex' ? ['.codex', 'auth.json'] : ['auth', 'anthropic-oauth.json'])), JSON.stringify(credential))
    const { code, stdout } = await runReceiver(remoteHome, await registry.syncPayload(account.id))
    expect(code).toBe(0); expect(remoteProfileReceipt(stdout)).toBe(account.profileName)
    expect((await remoteRegistry.list()).find(r => r.id === account.id)?.kind).toBe(kind)
    const report = await remoteRegistry.subscriptionUsage(account.id, { fetchImplementation: async () => new Response(JSON.stringify(kind === 'codex' ? { rate_limit: { primary_window: { used_percent: 25 } } } : { five_hour: { utilization: 25 } })) })
    expect(report.windows[0]?.usedPercent).toBe(25)
    if (kind !== 'codex') expect((await remoteRegistry.sessionOptions(account.id).anthropicOAuthSession.stored())?.access).toBe('fixture-claude')
  }
  const doc = await Bun.file(join(remoteRoot, 'profiles.json')).json() as Record<string, unknown>
  expect(doc.active).toBe('existing'); expect(doc.retained_setting).toEqual({ enabled: true })
  expect(doc.profiles).toMatchObject({ existing: { data_trust: 'local', prompt_profile: 'lean' } })
}, 'xerxes-synced-account-'))

test('per-host binding is reviewed, writes once, switches session and reads quota', () => withTempDir(async dir => {
  const file = join(dir, 'profiles.json')
  await writeFile(file, JSON.stringify({ active: 'work', profiles: { work: { base_url: 'https://provider.test/v1', api_key: 'secret', model: 'model-a', provider: 'openai' } } }))
  const writes: unknown[] = [], calls: { method: string; params: Record<string, unknown> }[] = []
  let now = 1000
  const accounts = new ProviderAccountDirectory(target, file, async (method, params) => { calls.push({ method, params }); return { ok: true } }, async p => { writes.push(p); return p.name }, () => now)
  const review = await accounts.reviewBind('work')
  expect((await accounts.confirmBind(review.review, true, new AbortController().signal)).profile).toBe('work')
  expect(writes).toHaveLength(1); expect(calls.map(c => c.method)).toEqual(['runtime.reload'])
  expect((await accounts.list()).profiles).toEqual([{ name: 'work', model: 'model-a', provider: 'openai', bound: true }])
  await accounts.activate('session-1'); expect(calls.at(-1)).toEqual({ method: 'provider_select', params: { name: 'work', session_key: 'session-1' } })
  await accounts.quota(); expect(calls.at(-1)).toEqual({ method: 'usage.report', params: { refresh: false } })
  const second = await accounts.reviewBind('work')
  now = second.expires_at + 1
  await expect(accounts.confirmBind(second.review, true, new AbortController().signal)).rejects.toThrow('expired')
  expect(writes).toHaveLength(1)
}, 'xerxes-provider-accounts-'))
