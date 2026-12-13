// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, expect, test } from 'bun:test'
import { readdir, stat } from 'node:fs/promises'
import { join } from 'node:path'

import { createSupervisorSlackClient, SLACK_USER_SCOPES, slackAppManifest } from '../src/client/supervisorSlack.js'
import { parseSlackJson, SLACK_CLIENT_CHECK_CODE, SlackHttp } from '../src/hub/slack/http.js'
import { createHubSlackIntegration, SLACK_CALLBACK_PATH } from '../src/hub/slack/integration.js'
import { USER_SCOPES } from '../src/hub/slack/oauth.js'
import { SlackTransportError } from '../src/hub/slack/types.js'
import { disposeAll, FakeIdentity, registerCleanup, standardUsers, startFixture, tempDir } from './hubHarness.js'

afterEach(disposeAll)

const origin = 'https://hub.example.test', redirect = `${origin}${SLACK_CALLBACK_PATH}`, account = { team_id: 'TEAM1', user_id: 'UOWNER' }, app = { client_id: '1234.5678', client_secret: 'abcdef0123456789' }
const userToken = 'xoxp-signed-in-test-only', configToken = 'xoxe.xoxp-1-config-test-only', scope = 'users:read,users:read.email,im:write,im:read,im:history,chat:write'

async function setup(dir?: string, publicOrigins: readonly string[] = [origin]) {
  const stateDir = dir ?? await tempDir(), identity = standardUsers(new FakeIdentity()), calls: string[] = [], live = { secret: app.client_secret, create: 'ok' as 'ok' | 'expired' | 'refused' }
  const integration = createHubSlackIntegration({
    databasePath: join(stateDir, 'hub.sqlite'), stateDir, identity, publicOrigins, isHubOwner: id => id === 'owner',
    fetch: async (url, init) => {
      const method = new URL(url).pathname.split('/').at(-1)!; expect(init.redirect).toBe('error')
      if (method === 'oauth.v2.access') {
        const body = new URLSearchParams(String(init.body)); calls.push(body.get('code') === SLACK_CLIENT_CHECK_CODE ? 'check' : 'exchange'); expect(body.get('redirect_uri')).toBe(redirect)
        if (new Headers(init.headers).get('authorization') !== `Basic ${Buffer.from(`${app.client_id}:${live.secret}`).toString('base64')}`) return Response.json({ ok: false, error: 'bad_client_secret' })
        return body.get('code') === SLACK_CLIENT_CHECK_CODE ? Response.json({ ok: false, error: 'invalid_code' }) : Response.json({ ok: true, team: { id: 'TEAM1' }, authed_user: { id: 'UOWNER', token_type: 'user', access_token: userToken, scope } })
      }
      calls.push(method)
      if (method === 'apps.manifest.create') {
        const body = new URLSearchParams(String(init.body)); expect(body.get('token')).toBe(configToken); expect(JSON.parse(body.get('manifest') ?? '{}').oauth_config).toEqual({ redirect_urls: [redirect], scopes: { user: [...USER_SCOPES] } })
        if (live.create === 'expired') return Response.json({ ok: false, error: 'token_expired' })
        if (live.create === 'refused') return Response.json({ ok: false, error: 'invalid_manifest' })
        return Response.json({ ok: true, app_id: 'A01XERXES', credentials: { ...app, verification_token: 'v', signing_secret: 's' } })
      }
      if (method === 'auth.test') return Response.json({ ok: true, ...account })
      throw new Error('Unexpected outbound request')
    },
  })
  registerCleanup(() => integration.close())
  const f = await startFixture({ server: { slack: integration } }), client = await f.client('owner')
  const callback = (state: string) => integration.callback(new Request(`${redirect}?code=real-code&state=${encodeURIComponent(state)}`, { headers: { host: 'hub.example.test' } }))
  const signIn = async () => {
    const auth = new URL(String((await client.ok('supervisor.slack.connect')).authorize_url))
    expect(auth.origin + auth.pathname).toBe('https://slack.com/oauth/v2/authorize'); expect(auth.searchParams.get('client_id')).toBe(app.client_id)
    expect(auth.searchParams.get('redirect_uri')).toBe(redirect); expect(auth.searchParams.get('user_scope')).toBe(USER_SCOPES.join(',')); expect(auth.searchParams.get('scope')).toBeNull()
    expect((await callback(auth.searchParams.get('state')!)).status).toBe(200)
  }
  return { stateDir, identity, f, integration, live, calls, client, callback, signIn }
}

test('the manifest asks for exactly the user scopes the Hub requests, with no bot', () => {
  expect([...SLACK_USER_SCOPES]).toEqual([...USER_SCOPES]); const manifest = JSON.parse(slackAppManifest(redirect))
  expect(manifest.oauth_config).toEqual({ redirect_urls: [redirect], scopes: { user: [...USER_SCOPES] } }); expect(manifest.features).toBeUndefined()
})
test('an unconfigured Hub: save the app once, then Sign in with Slack and confirm, all as the owner', async () => {
  const s = await setup()
  expect(await s.client.ok('supervisor.slack.status')).toEqual({ configured: true, browser_sign_in: false, app: 'none', redirect_url: redirect, connection: null, pending_identity: null, contacts: [] })
  expect(await s.client.fails('supervisor.slack.connect')).toBe('unconfigured')
  const saved = await s.client.ok('supervisor.slack.app.save', { client_id: ` ${app.client_id} `, client_secret: `${app.client_secret}\n` })
  expect(saved).toMatchObject({ browser_sign_in: true, app: 'saved', connection: null }); expect(JSON.stringify(saved)).not.toContain(app.client_secret)
  expect(s.calls).toEqual(['check']); expect((await stat(join(s.stateDir, 'slack-app.json'))).mode & 0o777).toBe(0o600)
  await s.signIn(); expect(s.calls).toEqual(['check', 'exchange', 'auth.test'])
  expect(await s.client.ok('supervisor.slack.status')).toMatchObject({ connection: null, pending_identity: account }); expect(await s.client.fails('supervisor.slack.app.remove')).toBe('conflict')
  expect(await s.client.ok('supervisor.slack.confirm_connection', account)).toMatchObject({ connection: account, pending_identity: null })
  expect(s.integration.tools?.isOwner('owner')).toBe(true); expect(await s.client.fails('supervisor.slack.app.remove')).toBe('conflict')
  await s.client.ok('supervisor.slack.disconnect', account); await s.signIn(); expect(await s.client.ok('supervisor.slack.confirm_connection', account)).toMatchObject({ connection: account })
  const audits = JSON.stringify(s.identity.audits); expect(audits).not.toContain(app.client_secret); expect(audits).not.toContain(userToken)
})
test('automatic setup creates the XERXES app from one configuration token, stores only the app, then signs in', async () => {
  const s = await setup()
  for (const bad of ['xoxp-not-config', 'xoxe-refresh-token', '']) expect(await s.client.fails('supervisor.slack.app.create', { config_token: bad })).toBe('invalid_request')
  expect(s.calls).toEqual([])
  s.live.create = 'expired'; expect(await s.client.fails('supervisor.slack.app.create', { config_token: configToken })).toBe('invalid_request')
  s.live.create = 'refused'; expect(await s.client.fails('supervisor.slack.app.create', { config_token: configToken })).toBe('unavailable')
  expect(await readdir(s.stateDir)).not.toContain('slack-app.json')
  for (const who of ['alice', 'robot']) expect(await (await s.f.client(who)).fails('supervisor.slack.app.create', { config_token: configToken })).toBe('forbidden')
  s.live.create = 'ok'; const created = await s.client.ok('supervisor.slack.app.create', { config_token: ` ${configToken}\n` })
  expect(created).toMatchObject({ browser_sign_in: true, app: 'saved', connection: null }); expect(JSON.stringify(created)).not.toContain(app.client_secret); expect(JSON.stringify(created)).not.toContain(configToken)
  const stored = await Bun.file(join(s.stateDir, 'slack-app.json')).text(); expect(stored).toContain(app.client_id); expect(stored).not.toContain(configToken)
  await s.signIn(); expect(await s.client.ok('supervisor.slack.confirm_connection', account)).toMatchObject({ connection: account })
  const audits = JSON.stringify(s.identity.audits); expect(audits).not.toContain(configToken); expect(audits).not.toContain(app.client_secret); expect(s.calls.filter(c => c === 'apps.manifest.create')).toHaveLength(3)
})
test('the saved app survives a Hub restart and can be removed while disconnected', async () => {
  const first = await setup(); await first.client.ok('supervisor.slack.app.save', app); await first.integration.close()
  const second = await setup(first.stateDir); expect(await second.client.ok('supervisor.slack.status')).toMatchObject({ browser_sign_in: true, app: 'saved' })
  expect(await second.client.ok('supervisor.slack.app.remove')).toMatchObject({ browser_sign_in: false, app: 'none' })
  expect(await readdir(second.stateDir)).not.toContain('slack-app.json'); expect(await second.client.fails('supervisor.slack.connect')).toBe('unconfigured')
})
test('a wrong secret, bad input, non-owners and a Hub without HTTPS all fail closed and save nothing', async () => {
  const s = await setup(); s.live.secret = 'the-real-secret'; expect(await s.client.fails('supervisor.slack.app.save', app)).toBe('invalid_request')
  for (const bad of [{ client_id: '', client_secret: 'x' }, { client_id: '1.2', client_secret: 'has space' }, { ...app, extra: 1 }]) expect(await s.client.fails('supervisor.slack.app.save', bad)).toBe('invalid_request')
  for (const who of ['alice', 'robot']) expect(await (await s.f.client(who)).fails('supervisor.slack.app.save', app)).toBe('forbidden')
  expect(s.calls).toEqual(['check']); expect(await readdir(s.stateDir)).not.toContain('slack-app.json'); expect(await s.client.ok('supervisor.slack.status')).toMatchObject({ browser_sign_in: false, app: 'none' })
  const plain = await setup(undefined, []); expect(await plain.client.ok('supervisor.slack.status')).toMatchObject({ browser_sign_in: false, app: 'none', redirect_url: null })
  expect(await plain.client.fails('supervisor.slack.app.save', app)).toBe('unconfigured'); expect(plain.calls).toEqual([])
})
test('trailing-slash publicOrigins normalize redirect_url and skip path-bearing entries', async () => {
  const s = await setup(undefined, ['http://127.0.0.1:4000', 'https://bad.example.test/subpath', `${origin}/`]), desktop = createSupervisorSlackClient({ allowed: () => true, request: (m, p) => s.client.ok(m, p) })
  expect((await desktop.status()).redirect_url).toBe(redirect); expect((await desktop.createApp(configToken)).redirect_url).toBe(redirect)
  await s.signIn(); expect(await s.client.ok('supervisor.slack.confirm_connection', account)).toMatchObject({ connection: account, redirect_url: redirect })
})
test('same owner/device/session can retry an unopened self-hosted connect flow while other devices still conflict', async () => {
  const s = await setup(); await s.client.ok('supervisor.slack.app.save', app)
  const firstState = new URL(String((await s.client.ok('supervisor.slack.connect')).authorize_url)).searchParams.get('state')!, ownerCtx = s.identity.context('owner')
  if (ownerCtx.principal.kind !== 'user') throw new Error('expected user principal')
  for (const context of [{ ...ownerCtx, principal: { ...ownerCtx.principal, deviceId: 'other-device' } }, { ...ownerCtx, browserSessionId: 'other-session' }]) {
    await expect(Promise.resolve(s.integration.handlers['supervisor.slack.connect']({ context, grants: [] }, {}))).rejects.toMatchObject({ code: 'conflict' })
    await expect(Promise.resolve(s.integration.handlers['supervisor.slack.app.remove']({ context, grants: [] }, {}))).rejects.toMatchObject({ code: 'conflict' })
  }
  const secondState = new URL(String((await s.client.ok('supervisor.slack.connect')).authorize_url)).searchParams.get('state')!
  expect(secondState).not.toBe(firstState); expect((await s.callback(firstState)).status).toBe(400); expect((await s.callback(secondState)).status).toBe(200)
  expect(await s.client.ok('supervisor.slack.confirm_connection', account)).toMatchObject({ connection: account })
})
test('connected accounts reject app.create and app.save before Slack HTTP, and in-flight app setup blocks connect', async () => {
  const s = await setup(); await s.client.ok('supervisor.slack.app.save', app); await s.signIn(); await s.client.ok('supervisor.slack.confirm_connection', account); const before = s.calls.length
  expect(await s.client.fails('supervisor.slack.app.create', { config_token: configToken })).toBe('conflict'); expect(await s.client.fails('supervisor.slack.app.save', app)).toBe('conflict'); expect(s.calls).toHaveLength(before)
  const stateDir = await tempDir(), identity = standardUsers(new FakeIdentity()), gate = Promise.withResolvers<void>(), entered = Promise.withResolvers<void>()
  const integration = createHubSlackIntegration({
    databasePath: join(stateDir, 'hub.sqlite'), stateDir, identity, publicOrigins: [origin], isHubOwner: id => id === 'owner',
    fetch: async url => { const m = new URL(url).pathname.split('/').at(-1)!; if (m === 'apps.manifest.create') { entered.resolve(); await gate.promise; return Response.json({ ok: true, app_id: 'A01XERXES', credentials: app }) } if (m === 'oauth.v2.access') return Response.json({ ok: false, error: 'invalid_code' }); throw new Error(`Unexpected ${m}`) },
  })
  registerCleanup(() => integration.close()); const client = await (await startFixture({ server: { slack: integration } })).client('owner')
  await client.ok('supervisor.slack.app.save', app); const creating = client.ok('supervisor.slack.app.create', { config_token: configToken })
  await entered.promise; expect(await client.fails('supervisor.slack.connect')).toBe('conflict'); gate.resolve(); expect(await creating).toMatchObject({ browser_sign_in: true, app: 'saved' })
})
test('mid-body abort and timeout in parseSlackJson and SlackHttp preserve aborted and timeout error codes', async () => {
  const stalled = () => new Response(new ReadableStream<Uint8Array>({ start(c) { c.enqueue(new TextEncoder().encode('{"ok":true')) } }), { status: 200, headers: { 'content-type': 'application/json' } })
  const callerAbort = new AbortController(), directRead = parseSlackJson(stalled(), callerAbort.signal); callerAbort.abort(); await expect(directRead).rejects.toEqual(new SlackTransportError('aborted'))
  const fastTimeoutHttp = new SlackHttp(async () => stalled(), 25)
  await expect(fastTimeoutHttp.createAppFromManifest(configToken, '{}')).rejects.toEqual(new SlackTransportError('timeout'))
  await expect(fastTimeoutHttp.checkClient(app.client_id, app.client_secret, redirect)).rejects.toEqual(new SlackTransportError('timeout'))
  const cancelCreate = new AbortController(), pending = new SlackHttp(async () => stalled(), 5_000).createAppFromManifest(configToken, '{}', cancelCreate.signal)
  setTimeout(() => cancelCreate.abort(), 10); await expect(pending).rejects.toEqual(new SlackTransportError('aborted'))
})
