// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { connectorSignInPage, type ConnectorSignInResult } from '../src/auth/signInPage.js'
import { mcpConnector } from '../src/client/mcpConnectorCatalog.js'
import { authorizeConnector, parseConnectorGrant, refreshConnector, type ConnectorOAuthSpec } from '../src/mcp/connectorOAuth.js'
import { pkceChallenge, type OAuthFetch } from '../src/mcp/oauth.js'

const origin = 'https://mcp.linear.app', resource = `${origin}/mcp`
const protectedPath = `${origin}/.well-known/oauth-protected-resource`
const asPath = `${origin}/.well-known/oauth-authorization-server`
const spec = { url: resource, scopes: ['read'] }
const signal = () => new AbortController().signal
const metadata = {
  issuer: origin, registration_endpoint: `${origin}/register`, authorization_endpoint: `${origin}/authorize`,
  token_endpoint: `${origin}/token`, code_challenge_methods_supported: ['S256'], authorization_response_iss_parameter_supported: true,
  token_endpoint_auth_methods_supported: ['client_secret_basic', 'client_secret_post', 'none'],
}
const prm = { resource, authorization_servers: [origin], scopes_supported: ['read', 'write'] }
const token = { access_token: 'private-access', refresh_token: 'private-refresh', token_type: 'Bearer', expires_in: 3600 }
const challenge = (value: string) => new Response(null, { status: 401, headers: { 'WWW-Authenticate': value } })
const missing = () => new Response(null, { status: 404 })

// Only the freshly bound loopback listener uses real HTTP. All provider and DNS traffic is injected.
function fixture() {
  const calls: { url: string; init: RequestInit }[] = [], browser: URL[] = []
  const routes = new Map<string, () => Response>([
    [resource, () => challenge(`Bearer resource_metadata="${protectedPath}/mcp"`)],
    [`${protectedPath}/mcp`, () => Response.json(prm)], [asPath, () => Response.json(metadata)],
    [metadata.registration_endpoint, () => Response.json({ client_id: 'native', token_endpoint_auth_method: 'none' }, { status: 201 })],
    [metadata.token_endpoint, () => Response.json(token)],
  ])
  const fake: OAuthFetch = async (input, init = {}) => {
    calls.push({ url: String(input), init })
    return routes.get(String(input))?.() ?? missing()
  }
  const callback = (url: string) => {
    const auth = new URL(url), query = auth.searchParams
    browser.push(auth)
    const target = new URL(query.get('redirect_uri') ?? '')
    if (target.protocol !== 'http:' || target.hostname !== '127.0.0.1' || !target.port) throw new Error('not loopback')
    target.search = new URLSearchParams({ state: query.get('state') ?? '', code: 'private-code', iss: origin }).toString()
    return target
  }
  const ports = {
    fetch: fake, dnsLookup: async () => ['8.8.8.8'],
    async open(url: string) { await fetch(callback(url), { redirect: 'error' }) },
  }
  const posts = () => calls.filter(c => c.init.method === 'POST')
  return { ports, routes, calls, posts, browser, callback }
}

test('Linear: public native DCR, read-only S256, state/loopback checks, resource-bound code and rotating refresh', async () => {
  const f = fixture(), statuses: number[] = []
  f.ports.open = async url => {
    const target = f.callback(url), wrong = new URL(target)
    wrong.searchParams.set('state', 'wrong')
    for (const candidate of [wrong, `${target}&state=duplicate`, target, target]) {
      const response = await fetch(candidate, { redirect: 'error' })
      statuses.push(response.status)
      expect(await response.text()).not.toContain('private-code')
    }
  }
  const grant = await authorizeConnector({ url: resource }, f.ports, signal())
  expect(statuses).toEqual([400, 400, 200, 400])
  expect(f.calls.map(c => c.url)).toEqual([resource, `${protectedPath}/mcp`, asPath, metadata.registration_endpoint, metadata.token_endpoint])
  const auth = f.browser[0]!, query = auth.searchParams
  expect(auth.origin + auth.pathname).toBe(metadata.authorization_endpoint)
  expect(query.get('state')?.length).toBeGreaterThanOrEqual(32)
  expect(query.get('client_id')).toBe('native')
  expect(query.get('response_type')).toBe('code')
  expect(query.get('resource')).toBe(resource)
  expect(query.get('scope')).toBe('read')
  expect(query.get('code_challenge_method')).toBe('S256')
  const registration = JSON.parse(String(f.posts()[0]?.init.body))
  expect(registration).toMatchObject({
    client_name: 'Xerxes',
    redirect_uris: [query.get('redirect_uri')], application_type: 'native', token_endpoint_auth_method: 'none',
    grant_types: ['authorization_code', 'refresh_token'], response_types: ['code'], scope: 'read',
  })
  // Consent pages load the logo from the public repository, so the file it names has to stay there.
  const published = 'https://raw.githubusercontent.com/erfanzar/Xerxes-Agents/main/'
  expect(registration.logo_uri).toStartWith(published)
  expect(await Bun.file(new URL(`../../${registration.logo_uri.slice(published.length)}`, import.meta.url)).exists()).toBeTrue()
  const form = new URLSearchParams(String(f.posts()[1]?.init.body))
  expect(query.get('code_challenge')).toEqual(pkceChallenge(form.get('code_verifier') ?? ''))
  expect(Object.fromEntries(form)).toMatchObject({ code: 'private-code', client_id: 'native', grant_type: 'authorization_code', resource, redirect_uri: query.get('redirect_uri') })
  expect(grant.token).toMatchObject({ access_token: token.access_token, refresh_token: token.refresh_token, scopes: ['read'] })
  expect(JSON.stringify(grant)).not.toContain('private-code')
  f.routes.set(metadata.token_endpoint, () => Response.json({ ...token, access_token: 'new-access', refresh_token: 'rotated' }))
  const updated = await refreshConnector(spec, JSON.parse(JSON.stringify(grant)), f.ports, signal())
  expect(updated.token).toMatchObject({ access_token: 'new-access', refresh_token: 'rotated', scopes: ['read'] })
  expect(Object.fromEntries(new URLSearchParams(String(f.posts()[2]?.init.body)))).toEqual({ grant_type: 'refresh_token', refresh_token: 'private-refresh', client_id: 'native', resource })
  f.routes.set(metadata.token_endpoint, () => Response.json({ access_token: 'third-access', token_type: 'bearer' }))
  const third = await refreshConnector(spec, updated, f.ports, signal())
  expect(third.token).toMatchObject({ access_token: 'third-access', refresh_token: 'rotated', scopes: ['read'] })
  expect(f.browser).toHaveLength(1)
  for (const c of f.calls) {
    expect(c.init.redirect).toBe('error')
    expect(c.init.signal).toBeDefined()
    expect(new Headers(c.init.headers).has('authorization')).toBeFalse()
    if (c.url !== metadata.token_endpoint) expect(String(c.init.body)).not.toContain('private-')
  }
})

test('RFC 9728 path then root, RFC 8414 then both OIDC paths, exact pinned tenant, optional iss', async () => {
  const f = fixture(), url = 'https://service.example/team/mcp', issuer = 'https://auth.example/org'
  const discovery = 'https://service.example/.well-known/oauth-protected-resource'
  f.routes.set(url, () => new Response(null, { status: 405 }))
  f.routes.set(discovery, () => Response.json({ resource: url, authorization_servers: [issuer], scopes_supported: ['list'] }))
  f.routes.set(`${issuer}/.well-known/openid-configuration`, () => Response.json({ ...metadata, issuer, authorization_response_iss_parameter_supported: false }))
  f.ports.open = async value => { const target = f.callback(value); target.searchParams.delete('iss'); await fetch(target) }
  const grant = await authorizeConnector({ url, authOrigins: ['https://auth.example', origin] }, f.ports, signal())
  expect(grant.token.scopes).toEqual(['list'])
  expect(f.calls.slice(0, 6).map(c => c.url)).toEqual([url, `${discovery}/team/mcp`, discovery,
    'https://auth.example/.well-known/oauth-authorization-server/org', 'https://auth.example/.well-known/openid-configuration/org', `${issuer}/.well-known/openid-configuration`])
})

test('Bearer challenge selects explicit metadata location and scope, ignoring unrelated challenges', async () => {
  const f = fixture(), url = 'https://service.example/other'
  f.routes.set(url, () => challenge(`Basic realm="one,two", Bearer scope="list", resource_metadata="${origin}/custom"`))
  f.routes.set(`${origin}/custom`, () => Response.json({ ...prm, resource: url }))
  const grant = await authorizeConnector({ url, authOrigins: [origin] }, f.ports, signal())
  expect(f.calls[1]?.url).toBe(`${origin}/custom`)
  expect(grant.token.scopes).toEqual(['list'])
})

test('private addresses, DNS, unsafe URLs and malformed origin pins fail before transport', async () => {
  const f = fixture()
  const invalid: ConnectorOAuthSpec[] = [
    ...['http://service.example', 'https://user@service.example', 'https://localhost', 'https://[::1]', 'https://0x7f000001', 'https://10.0.0.1', `${resource}#bad`].map(url => ({ url })),
    { ...spec, authOrigins: ['https://bad.example/path'] }, { ...spec, scopes: ['read write'] },
  ]
  for (const s of invalid) await expect(authorizeConnector(s, f.ports, signal())).rejects.toThrow()
  f.ports.dnsLookup = async () => ['8.8.8.8', '192.168.0.1']
  await expect(authorizeConnector(spec, f.ports, signal())).rejects.toThrow()
  expect(f.calls).toEqual([])
})

test('untrusted discovery, redirect, missing S256, wrong resource or issuer never reach registration', async () => {
  for (const [url, response] of [
    [resource, challenge('Bearer resource_metadata="https://evil.example/x"')],
    [`${protectedPath}/mcp`, Response.json({ ...prm, resource: `${resource}/other` })],
    [`${protectedPath}/mcp`, Response.json({ ...prm, authorization_servers: ['https://evil.example'] })],
    [asPath, Response.redirect('https://evil.example')], [asPath, Response.json({ ...metadata, issuer: `${origin}/` })],
    [asPath, Response.json({ ...metadata, token_endpoint: 'https://mcp.linear.app.evil.example/token' })],
    [asPath, Response.json({ ...metadata, authorization_endpoint: 'https://user@mcp.linear.app/authorize' })],
    [asPath, Response.json({ ...metadata, authorization_endpoint: `${origin}/authorize?request_uri=https://evil.example` })],
    [asPath, Response.json({ ...metadata, registration_endpoint: 'https://mcp.linear.app:444/register' })],
    [asPath, Response.json({ ...metadata, code_challenge_methods_supported: ['plain'] })],
    [asPath, Response.json({ ...metadata, code_challenge_methods_supported: undefined })],
    [asPath, Response.json({ ...metadata, extra: 'x'.repeat(300_000) })],
  ] as const) {
    const f = fixture()
    f.routes.set(url, () => response)
    await expect(authorizeConnector(spec, f.ports, signal())).rejects.toThrow()
    expect(f.posts()).toEqual([])
    expect(f.browser).toEqual([])
    expect(f.calls.every(c => new URL(c.url).origin === origin)).toBeTrue()
  }
})

test('issuer mix-up, duplicate code and denial never reach token endpoint or disclose callback details', async () => {
  for (const field of ['wrong', 'absent', 'duplicate', 'denied']) {
    const f = fixture()
    f.ports.open = async value => {
      const target = f.callback(value), q = target.searchParams
      if (field === 'wrong') q.set('iss', origin + '/')
      if (field === 'absent') q.delete('iss')
      if (field === 'duplicate') q.append('code', 'private-duplicate')
      if (field === 'denied') q.set('error', 'private-detail')
      await fetch(target)
    }
    await expect(authorizeConnector(spec, f.ports, signal())).rejects.toThrow(/^(?!.*private-).+$/)
    expect(f.posts().map(c => c.url)).toEqual([metadata.registration_endpoint])
  }
})

test('parseConnectorGrant validates opaque vault data synchronously, copies only trusted fields and permits non-refreshable access', () => {
  const record = { access_token: 'private-access', refresh_token: null, expires_at: null, token_type: 'Bearer', scopes: ['read'] }
  const grant = { token: record, resource, clientId: 'native', tokenUrl: metadata.token_endpoint, issuer: origin }
  const parsed = parseConnectorGrant(spec, { ...grant, extra: true, token: { ...record, client_secret: 'private' } })
  expect(parsed).toEqual(grant)
  expect(parsed.token.scopes).not.toBe(record.scopes)
  for (const raw of [null, [], JSON.stringify(grant), { ...grant, clientId: 7 }, { ...grant, resource: `${resource}/readonly` },
    { ...grant, issuer: `${origin}?tenant=other` }, { ...grant, issuer: 'https://other.example' }, { ...grant, tokenUrl: 'https://other.example/token' },
    { ...grant, tokenUrl: 'https://private@mcp.linear.app/token' }, { ...grant, issuer: 'https://[private' }, { ...grant, token: null },
    ...[{ access_token: 'private\r\nheader' }, { token_type: undefined }, { refresh_token: 7 }, { expires_at: '1' }, { scopes: ['write'] }]
      .map(overrides => ({ ...grant, token: { ...record, ...overrides } })),
  ]) expect(() => parseConnectorGrant(spec, raw)).toThrow(/^(?!.*private).+$/)
  expect(() => parseConnectorGrant({ url: `${resource}/readonly` }, grant)).toThrow()
})

test('Linear path-specific PRM binds read-only and standard grants despite the shared server metadata pointing to /mcp', async () => {
  for (const [path, scopes] of [['/mcp/readonly', ['read']], ['/mcp', ['read', 'write']]] as const) {
    const url = origin + path, f = fixture()
    f.routes.set(url, () => challenge('Bearer'))
    f.routes.set(protectedPath, () => Response.json({ ...prm, resource: origin }))
    f.routes.set(protectedPath + path, () => Response.json({ ...prm, resource: url, scopes_supported: scopes }))
    f.routes.set(asPath, () => Response.json({ ...metadata, resource, resource_metadata: `${protectedPath}/mcp` }))
    const grant = await authorizeConnector({ url, scopes }, f.ports, signal())
    expect(f.calls[1]?.url).toBe(protectedPath + path)
    expect(f.browser[0]?.searchParams.get('resource')).toBe(url)
    expect(f.browser[0]?.searchParams.get('scope')).toBe(scopes.join(' '))
    expect(grant.resource).toBe(url)
    expect(parseConnectorGrant({ url, scopes }, grant).token.scopes).toEqual(scopes)
  }
})

test.each(['/mcp', '/mcp/readonly'])('Linear %s: a generic challenge must still bind the exact resource, never the origin', async path => {
  const url = origin + path, scopes = path === '/mcp' ? ['read', 'write'] : ['read']
  for (const exact of [false, true]) {
    const f = fixture()
    f.routes.set(url, () => challenge(`Bearer resource_metadata="${protectedPath}"`))
    f.routes.set(protectedPath, () => Response.json({ ...prm, resource: origin }))
    f.routes.set(protectedPath + path, () => Response.json({ ...prm, resource: exact ? url : origin }))
    const grant = authorizeConnector({ url, scopes }, f.ports, signal())
    if (!exact) {
      await expect(grant).rejects.toThrow(/resource|endpoint/i)
      expect(f.posts()).toEqual([])
      continue
    }
    expect((await grant).resource).toBe(url)
    expect(f.browser[0]?.searchParams.get('resource')).toBe(url)
    expect(f.browser[0]?.searchParams.get('scope')).toBe(scopes.join(' '))
    expect(f.posts()).toHaveLength(2)
    expect(new URLSearchParams(String(f.posts()[1]?.init.body)).get('resource')).toBe(url)
  }
})

test('only an explicit denial from the expected issuer is a denial, never reflected provider text', async () => {
  for (const validIssuer of [true, false]) {
    const f = fixture(), page = Promise.withResolvers<Response>()
    f.ports.open = async url => {
      const target = f.callback(url), q = target.searchParams
      q.delete('code'); q.set('error', 'access_denied'); q.set('error_description', 'private-detail<script>')
      if (!validIssuer) q.set('iss', 'https://other.example')
      page.resolve(await fetch(target))
    }
    await expect(authorizeConnector(spec, f.ports, signal())).rejects.toThrow(validIssuer ? /denied/i : /verify|verified/i)
    const response = await page.promise, html = await response.text()
    expect(response.status).toBe(400)
    expect(response.headers.get('content-type')).toContain('text/html')
    expect(html).toMatch(validIssuer ? /wasn.t granted/ : /couldn.t verify/)
    expect(html).not.toMatch(/private-detail|<script|https:\/\/other|access_denied/)
    expect(f.posts()).toHaveLength(1)
  }
})

test('a bare-origin resource keeps its exact audience and a path-bearing issuer is not reduced to its origin', async () => {
  const f = fixture(), url = 'https://mcp.stripe.com', auth = 'https://access.stripe.com', issuer = `${auth}/mcp`
  const tokenUrl = `${issuer}/oauth2/token`, registerUrl = `${issuer}/oauth2/register`
  f.routes.set(`${url}/.well-known/oauth-protected-resource`, () => Response.json({ resource: url, authorization_servers: [issuer], scopes_supported: ['mcp'] }))
  f.routes.set(`${auth}/.well-known/oauth-authorization-server/mcp`, () => Response.json({
    issuer, token_endpoint: tokenUrl, authorization_endpoint: `${issuer}/oauth2/authorize`, registration_endpoint: registerUrl,
    token_endpoint_auth_methods_supported: ['none'], code_challenge_methods_supported: ['S256'],
  }))
  f.routes.set(registerUrl, () => Response.json({ client_id: 'native' }))
  f.routes.set(tokenUrl, () => Response.json(token))
  f.ports.open = async value => { const target = f.callback(value); target.searchParams.delete('iss'); await fetch(target) }
  const grant = await authorizeConnector({ url, authOrigins: [auth] }, f.ports, signal())
  expect(grant.issuer).toBe(issuer)
  expect(grant.resource).toBe(url)
  expect(f.browser[0]?.searchParams.get('resource')).toBe(url)
  expect(new URLSearchParams(String(f.posts()[1]?.init.body)).get('resource')).toBe(url)
})

test('untrusted stored grant is validated before network IO; issuer or endpoint drift blocks refresh', async () => {
  const f = fixture(), grant = await authorizeConnector(spec, f.ports, signal())
  f.calls.length = 0
  for (const bad of [
    { ...grant, resource: `${resource}/other` }, { ...grant, clientId: '' }, { ...grant, issuer: 'https://evil.example' },
    { ...grant, tokenUrl: 'https://evil.example' }, { ...grant, token: { ...grant.token, token_type: 'Basic' } },
    { ...grant, token: { ...grant.token, scopes: ['write'] } }, { ...grant, token: { ...grant.token, scopes: [] } },
    { ...grant, token: { ...grant.token, refresh_token: null } },
  ]) await expect(refreshConnector(spec, bad, f.ports, signal())).rejects.toThrow()
  expect(f.calls).toEqual([])
  f.routes.set(asPath, () => Response.json({ ...metadata, token_endpoint: `${origin}/new` }))
  await expect(refreshConnector(spec, grant, f.ports, signal())).rejects.toThrow()
  expect(f.posts()).toEqual([])
})

test('provider errors, oversized responses, token type and scope escalation fail closed without retries', async () => {
  for (const reply of [new Response('private-detail', { status: 400 }), Response.json({ ...token, token_type: 'Basic' }),
    Response.json({ ...token, token_type: null }), Response.json({ ...token, resource: `${resource}/elsewhere` }),
    Response.json({ ...token, scope: 'read write' }), Response.json({ ...token, extra: 'x'.repeat(300_000) })]) {
    const f = fixture()
    f.routes.set(metadata.token_endpoint, () => reply)
    await expect(authorizeConnector(spec, f.ports, signal())).rejects.toThrow(/^(?!.*private-).+$/)
    expect(f.posts()).toHaveLength(2)
  }
})

test('structured access tokens with colons complete sign-in, reload from the vault and refresh', async () => {
  // Cloudflare's workers-oauth-provider, which hosted MCP servers use, issues `user:grant:secret`.
  const issued = { access_token: 'user-1:grant2:AbC-_123', refresh_token: 'user-1:grant2:ReF-_456', token_type: 'bearer', expires_in: 3600, scope: 'read', resource }
  const f = fixture()
  f.routes.set(metadata.token_endpoint, () => Response.json(issued))
  const grant = await authorizeConnector(spec, f.ports, signal())
  expect(grant.token).toMatchObject({ access_token: issued.access_token, refresh_token: issued.refresh_token, scopes: ['read'] })
  const saved = parseConnectorGrant(spec, JSON.parse(JSON.stringify(grant)))
  f.routes.set(metadata.token_endpoint, () => Response.json({ ...issued, access_token: 'user-1:grant2:NeXt' }))
  expect((await refreshConnector(spec, saved, f.ports, signal())).token.access_token).toBe('user-1:grant2:NeXt')
  for (const access_token of ['has space', 'has"quote', 'has,comma', 'a\r\nb', '']) {
    f.routes.set(metadata.token_endpoint, () => Response.json({ ...issued, access_token }))
    await expect(authorizeConnector(spec, f.ports, signal())).rejects.toThrow(/exchange/)
  }
})

test('registration cannot substitute credentials or a different callback, and errors stay local', async () => {
  for (const reply of [new Response('private-detail', { status: 400 }), Response.json({ client_id: 'native', token_endpoint_auth_method: 'client_secret_post' }),
    Response.json({ client_id: 'native', redirect_uris: ['https://unrelated.example/callback'] })]) {
    const f = fixture()
    f.routes.set(metadata.registration_endpoint, () => reply)
    await expect(authorizeConnector(spec, f.ports, signal())).rejects.toThrow(/registration/i)
    expect(f.browser).toEqual([])
    expect(f.posts()).toHaveLength(1)
  }
})

test('cancellation interrupts a stalled token body and does not retry the exchange', async () => {
  const f = fixture(), controller = new AbortController()
  let cancelled = false
  f.routes.set(metadata.token_endpoint, () => new Response(new ReadableStream({
    start(stream) { stream.enqueue(new TextEncoder().encode('{')); setTimeout(() => controller.abort('private'), 5) },
    cancel() { cancelled = true },
  })))
  await expect(authorizeConnector(spec, f.ports, controller.signal)).rejects.toThrow(/cancel|abort/i)
  expect(cancelled).toBeTrue()
  expect(f.posts()).toHaveLength(2)
})

test('a late installation cannot change the neutral browser fallback or be cancelled by it', async () => {
  const outcome = Promise.withResolvers<ConnectorSignInResult>()
  const page = connectorSignInPage('Linear', outcome.promise, 15)
  const html = await page.text()
  expect(html.match(/<h1>.*?<\/h1>/g)).toEqual(['<h1>Checking Linear access</h1>', '<h1>Sign-in not confirmed</h1>'])
  expect(html).toContain('Check Linear in Plugins')
  expect(html).not.toMatch(/Linear is connected|access denied|<script/)
  outcome.resolve('connected')
  expect(await outcome.promise).toBe('connected')
})

test('a sign-in deadline is not a denial or a cancellation and closes the unused listener', async () => {
  const f = fixture()
  f.ports.open = async url => { f.callback(url) }
  const ports = { ...f.ports, consentTimeoutMs: 30 }
  await expect(authorizeConnector(spec, ports, AbortSignal.timeout(500))).rejects.toThrow(/timed out/i)
  expect(f.browser).toHaveLength(1)
  expect(f.posts()).toHaveLength(1)
  await expect(fetch(f.browser[0]!.searchParams.get('redirect_uri')!)).rejects.toThrow()
}, 700)

test('abort handles preflight, stalled network and stalled browser, closes listener and masks port errors', async () => {
  const f = fixture(), controller = new AbortController()
  controller.abort('private-reason')
  await expect(authorizeConnector(spec, f.ports, controller.signal)).rejects.toThrow(/cancel|abort/i)
  expect(f.calls).toEqual([])
  for (const port of ['open', 'fetch'] as const) {
    const g = fixture(), c = new AbortController()
    g.ports[port] = async () => { c.abort('private-abort'); return new Promise<never>(() => {}) }
    await expect(authorizeConnector(spec, g.ports, c.signal)).rejects.toThrow(/cancel|abort/i)
    expect(g.calls.some(item => item.url === metadata.token_endpoint)).toBeFalse()
  }
  f.ports.open = async url => { f.callback(url); throw new Error('private-error') }
  await expect(authorizeConnector(spec, f.ports, signal())).rejects.toThrow(/^(?!.*private-).+$/)
  await expect(fetch(f.browser[0]!.searchParams.get('redirect_uri')!)).rejects.toThrow()
})

test('Slack: signs in with the user\'s own public app, no secret, no registration, and only the scopes asked for', async () => {
  const slack = mcpConnector('slack')!, app = slack.app!, clientId = '2141029472.691202649728'
  const calls: { url: string; body: URLSearchParams }[] = [], pages: URL[] = []
  let reply: Record<string, unknown> = { ok: true, access_token: 'xoxp-private', token_type: 'Bearer', scope: [...slack.scopes!, 'chat:write', 'identify'].join(','), user_id: 'U1', enterprise: null }
  const ports = {
    fetch: (async (input, init = {}) => { calls.push({ url: String(input), body: new URLSearchParams(String(init.body)) }); return Response.json(reply) }) satisfies OAuthFetch as OAuthFetch,
    dnsLookup: async () => ['8.8.8.8'],
    async open(url: string) {
      const page = new URL(url), back = new URL(page.searchParams.get('redirect_uri')!); pages.push(page)
      back.search = new URLSearchParams({ state: page.searchParams.get('state')!, code: 'private-code' }).toString()
      // The same listener under another name is not the registered callback.
      expect((await fetch(back.href.replace('localhost', '127.0.0.1'))).status).toBe(400)
      expect((await fetch(back, { redirect: 'error' })).status).toBe(200)
    },
  }
  const grant = await authorizeConnector(slack, ports, signal(), clientId)
  const page = pages[0]!, query = page.searchParams
  expect(page.origin + page.pathname).toBe(app.authorizeUrl)
  expect(Object.fromEntries(query)).toMatchObject({ client_id: clientId, redirect_uri: `http://localhost:${app.port}/callback`, scope: slack.scopes!.join(','), code_challenge_method: 'S256' })
  expect(query.has('resource')).toBeFalse()
  expect(calls.map(call => call.url)).toEqual([app.tokenUrl])
  const body = calls[0]!.body
  expect([...body.keys()].sort()).toEqual(['client_id', 'code', 'code_verifier', 'grant_type', 'redirect_uri'])
  expect(query.get('code_challenge')).toBe(pkceChallenge(body.get('code_verifier')!))
  expect(grant).toMatchObject({ clientId, tokenUrl: app.tokenUrl, token: { access_token: 'xoxp-private', expires_at: null, refresh_token: null, scopes: [...slack.scopes!] } })
  expect(parseConnectorGrant(slack, JSON.parse(JSON.stringify(grant)))).toEqual(grant)
  expect(() => parseConnectorGrant(slack, { ...grant, tokenUrl: 'https://slack.example/api' })).toThrow()

  // Token rotation is off in the form we fill in, but an app that turns it on still renews without a secret.
  reply = { ok: true, access_token: 'xoxe-next', refresh_token: 'rotated', token_type: 'Bearer', expires_in: 43_200, scope: 'users:read' }
  const renewed = await refreshConnector(slack, { ...grant, token: { ...grant.token, refresh_token: 'first' } }, ports, signal())
  expect(Object.fromEntries(calls[1]!.body)).toEqual({ grant_type: 'refresh_token', refresh_token: 'first', client_id: clientId })
  expect(renewed.token).toMatchObject({ access_token: 'xoxe-next', refresh_token: 'rotated' })

  // Slack reports failure in a 200 response.
  reply = { ok: false, error: 'invalid_code private-detail' }
  await expect(authorizeConnector(slack, ports, signal(), clientId)).rejects.toMatchObject({ reason: 'exchange' })
  await expect(authorizeConnector(slack, ports, signal())).rejects.toThrow()
  await expect(authorizeConnector({ url: resource }, ports, signal(), clientId)).rejects.toThrow()
  expect(pages).toHaveLength(2)
})
