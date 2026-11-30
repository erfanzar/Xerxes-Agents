// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { stat } from 'node:fs/promises'
import { join } from 'node:path'

import { HubConnection } from '../src/client/hubConnection.js'
import { RelayClient, type RelayKeyValueStorage } from '../src/client/relayClient.js'
import { randomBase64url } from '../src/client/relayCrypto.js'
import { relayHostWsUrl } from '../src/client/relayProtocol.js'
import { runHubCli } from '../src/hub/cli.js'
import { runHubSetup } from '../src/hub/hubSetup.js'
import { createHubIdentity } from '../src/hub/identity/index.js'
import { startLocalRelayServer, type LocalRelayWireEvent } from '../src/hub/localRelayServer.js'
import { hubPaths } from '../src/hub/paths.js'
import { runRcCli, type RcStartedInfo } from '../src/hub/rc.js'
import { HubRelayConnector } from '../src/hub/relayConnector.js'
import { loadOrCreateRelayCredentials, loadRelayCredentials, relayCredentialsPath } from '../src/hub/relayState.js'
import { createHubService } from '../src/hub/service.js'
import { loadHubSettings, saveHubSettings } from '../src/hub/settings.js'
import { loadOrCreateHubSigner } from '../src/hub/signer.js'
import { createHubHttp } from '../src/mobile/api.js'
import { parsePairFragment } from '../src/mobile/pairing.js'
import { disposeAll, registerCleanup, tempDir, until } from './hubHarness.js'

afterEach(disposeAll)

function memoryStorage(): RelayKeyValueStorage {
  const map = new Map<string, string>()
  return {
    getItem: key => map.get(key) ?? null,
    setItem: (key, value) => { map.set(key, value) },
    removeItem: key => { map.delete(key) },
  }
}

describe('E2EE Cloudflare Worker relay: full end-to-end integration', () => {
  test('pairs a phone over E2EE, runs Hub v1 RPCs, keeps wire zero-knowledge, and enforces revocation', async () => {
    const dir = await tempDir('xh-relay-e2e-')
    const paths = hubPaths({ XERXES_HOME: dir })
    const wireEvents: LocalRelayWireEvent[] = []
    const relayServer = startLocalRelayServer({
      hostname: '127.0.0.1',
      port: 0,
      onWireMessage: event => wireEvents.push(event),
    })
    registerCleanup(() => relayServer.stop())

    const signer = await loadOrCreateHubSigner({ paths })
    const identity = await createHubIdentity({
      paths,
      signerFingerprint: signer.fingerprint,
      publicOrigin: relayServer.origin,
      revocationPollMs: 0,
    })
    registerCleanup(() => identity.close())
    const owner = identity.admin.bootstrapOwner({ name: 'Erfan Owner' })
    const creds = await loadOrCreateRelayCredentials(paths, relayServer.origin)

    const service = createHubService({
      paths,
      signer,
      identity,
      exposure: { host: '127.0.0.1', port: 0 },
      relay: {
        relayOrigin: creds.relayOrigin,
        roomId: creds.roomId,
        hostSecret: creds.hostSecret,
        roomKey: creds.roomKey,
      },
      registryPollMs: 0,
    })
    registerCleanup(() => service.stop())
    await service.start()
    await service.relayConnector!.waitReady(5_000)

    // 1. Issue compact E2EE QR pairing link.
    const pairing = identity.admin.createPairing({
      userId: owner.userId,
      label: 'Test iPhone',
      confirm: true,
      relay: { roomId: creds.roomId, roomKey: creds.roomKey },
    })
    expect(pairing.url.startsWith(`${relayServer.origin}/pair#r1.`)).toBe(true)
    expect(pairing.qrSvg).not.toBeNull()
    expect(pairing.qrTerminal).not.toBeNull()

    // 2. Phone parses QR fragment and connects strictly through E2EE RelayClient.
    const parsed = parsePairFragment(new URL(pairing.url).hash)
    expect(parsed?.relay).toEqual({ roomId: creds.roomId, roomKey: creds.roomKey })

    const phoneStorage = memoryStorage()
    const phoneRelay = new RelayClient({
      config: { origin: relayServer.origin, roomId: parsed!.relay!.roomId, roomKey: parsed!.relay!.roomKey },
      storage: phoneStorage,
    })
    registerCleanup(() => phoneRelay.close())
    const http = createHubHttp(phoneRelay.fetch)

    // 3. Phone consumes the one-time ticket inside E2EE tunnel.
    const consumed = await http.consumePairing({
      pairing_id: parsed!.pairingId,
      code: parsed!.code,
      device_label: 'Test iPhone',
    })
    expect(consumed).toEqual({ status: 'accepted', active: false, comparisonCode: pairing.comparisonCode })

    // Pending device cannot refresh yet (returns 202 pending).
    expect(await http.refresh()).toEqual({ status: 'pending' })

    // 4. Owner confirms comparison code locally.
    const confirmed = identity.admin.confirmPairing(pairing.pairingId, pairing.comparisonCode)
    const refreshed = await http.refresh()
    expect(refreshed.status).toBe('ok')

    // 5. Phone opens real HubConnection over the E2EE tunnel and executes Hub v1 RPCs.
    const connection = new HubConnection({
      url: `${relayServer.origin.replace(/^http/, 'ws')}/api/hub/v1/ws`,
      socketFactory: phoneRelay.socketFactory,
      ensureSession: async () => {
        const outcome = await http.refresh()
        return outcome.status === 'ok' ? 'ok' : outcome.status === 'denied' ? 'denied' : 'unavailable'
      },
    })
    registerCleanup(() => connection.close())
    connection.connect()
    await until(() => connection.status().state === 'live', 5_000)

    const hello = await connection.request('hub.hello', {})
    expect(hello.protocol_version).toBe(1)
    expect(hello.hub_id).toBe(signer.hubId)
    expect((hello.principal as { display_name?: string }).display_name).toBe('Erfan Owner')

    const devicesResult = await connection.request('hub.devices.list', {})
    const devices = devicesResult.devices as Array<{ id: string; label: string; status: string }>
    expect(devices.some(d => d.id === confirmed.deviceId && d.label === 'Test iPhone' && d.status === 'active')).toBe(true)

    // Non-allowlisted HTTP path fails closed with 404 inside the tunnel.
    const blocked = await phoneRelay.fetch('/api/hub/v1/not-allowlisted', { method: 'GET' })
    expect(blocked.status).toBe(404)

    // 6. Zero-Knowledge Wire Audit: relay NEVER saw plaintext secrets, tokens, or Hub RPCs.
    expect(wireEvents.some(event => event.kind === 'binary')).toBe(true)
    const allWireText = wireEvents
      .map(event => (typeof event.payload === 'string' ? event.payload : Buffer.from(event.payload).toString('latin1')))
      .join('\n')
    for (const secret of [
      creds.roomKey,
      parsed!.code,
      '__Host-xerxes_session',
      '__Host-xerxes_refresh',
      'xs1.',
      'xr1.',
      'hub.hello',
      'hub.devices.list',
      'Erfan Owner',
      'Test iPhone',
    ]) {
      expect(allWireText).not.toContain(secret)
    }

    // 7. Revoking the device immediately cuts off the phone over the relay.
    identity.admin.revokeDevice(confirmed.deviceId, 'lost phone')
    await until(() => connection.status().state === 'revoked', 5_000)
    expect((await http.refresh()).status).toBe('denied')
  })

  test('pins hostSecret SHA-256 on first connect and rejects hijack attempts and wrong room keys', async () => {
    const relayServer = startLocalRelayServer({ hostname: '127.0.0.1', port: 0 })
    registerCleanup(() => relayServer.stop())

    const health = await fetch(`${relayServer.origin}/healthz`)
    expect(health.status).toBe(200)
    expect(await health.json()).toEqual({ status: 'ok', mode: 'e2ee-relay', version: 1 })
    expect(health.headers.get('content-security-policy')).toContain("object-src 'none'")
    expect(health.headers.get('x-frame-options')).toBe('DENY')

    // Unpaired browser landing directly on `/api/hub/v1/session/refresh` gets 401 no_session.
    const unpaired = await fetch(`${relayServer.origin}/api/hub/v1/session/refresh`, { method: 'POST' })
    expect(unpaired.status).toBe(401)
    expect(((await unpaired.json()) as { error?: { reason?: string } }).error?.reason).toBe('no_session')

    // Unmatched /relay/* and /api/* routes return 404 (never SPA index.html).
    expect((await fetch(`${relayServer.origin}/relay/v1/unknown`)).status).toBe(404)
    expect((await fetch(`${relayServer.origin}/api/other`)).status).toBe(404)

    const roomId = `rm_${randomBase64url(16)}`
    const realSecret = randomBase64url(32)
    const wrongSecret = randomBase64url(32)
    const hostUrl = `${relayServer.origin}/relay/v1/host/${roomId}`

    // Missing auth returns 401.
    const noAuth = await fetch(hostUrl, {
      headers: { upgrade: 'websocket', connection: 'Upgrade', 'sec-websocket-key': 'dGhlIHNhbXBsZSBub25jZQ==', 'sec-websocket-version': '13' },
    })
    expect(noAuth.status).toBe(401)

    // Pin room with real host.
    const BunWebSocket = WebSocket as unknown as new (url: string, options: { headers: Record<string, string> }) => WebSocket
    const hostWs = new BunWebSocket(relayHostWsUrl(relayServer.origin, roomId), {
      headers: { authorization: `Bearer ${realSecret}` },
    })
    registerCleanup(() => { try { hostWs.close() } catch { /* ignore */ } })
    let hostReady = false
    hostWs.addEventListener('message', event => {
      if (typeof event.data === 'string' && event.data.includes('"host_ready"')) hostReady = true
    })
    await until(() => hostReady, 3_000)

    // Attacker trying to hijack the room with a different hostSecret gets 403.
    const hijack = await fetch(hostUrl, {
      headers: {
        upgrade: 'websocket',
        connection: 'Upgrade',
        authorization: `Bearer ${wrongSecret}`,
        'sec-websocket-key': 'dGhlIHNhbXBsZSBub25jZQ==',
        'sec-websocket-version': '13',
      },
    })
    expect(hijack.status).toBe(403)
  })

  test('rejects a phone using the wrong E2EE roomKey during handshake', async () => {
    const dir = await tempDir('xh-relay-badkey-')
    const paths = hubPaths({ XERXES_HOME: dir })
    const relayServer = startLocalRelayServer({ hostname: '127.0.0.1', port: 0 })
    registerCleanup(() => relayServer.stop())

    const signer = await loadOrCreateHubSigner({ paths })
    const identity = await createHubIdentity({ paths, signerFingerprint: signer.fingerprint, publicOrigin: relayServer.origin, revocationPollMs: 0 })
    registerCleanup(() => identity.close())
    identity.admin.bootstrapOwner({ name: 'Owner' })
    const creds = await loadOrCreateRelayCredentials(paths, relayServer.origin)

    const service = createHubService({
      paths,
      signer,
      identity,
      exposure: { host: '127.0.0.1', port: 0 },
      relay: { relayOrigin: creds.relayOrigin, roomId: creds.roomId, hostSecret: creds.hostSecret, roomKey: creds.roomKey },
      registryPollMs: 0,
    })
    registerCleanup(() => service.stop())
    await service.start()
    await service.relayConnector!.waitReady(5_000)

    const badPhone = new RelayClient({
      config: { origin: relayServer.origin, roomId: creds.roomId, roomKey: randomBase64url(32) },
      readyWaitMs: 1_500,
    })
    registerCleanup(() => badPhone.close())
    await expect(badPhone.ensureReady()).rejects.toThrow(/Invalid room key|handshake|timed out/i)
  })

  test('persists relay credentials with 0600 permissions, reuses them, and rotates on request', async () => {
    const dir = await tempDir('xh-relay-state-')
    const paths = hubPaths({ XERXES_HOME: dir })

    const first = await loadOrCreateRelayCredentials(paths, 'https://rc.xerxes.dev')
    const again = await loadOrCreateRelayCredentials(paths, 'https://rc.xerxes.dev')
    expect(again).toEqual(first)

    const loaded = await loadRelayCredentials(paths)
    expect(loaded).toEqual(first)

    const info = await stat(relayCredentialsPath(paths))
    expect(info.mode & 0o777).toBe(0o600)

    const rotated = await loadOrCreateRelayCredentials(paths, 'https://rc.xerxes.dev', { rotate: true })
    expect(rotated.roomId).not.toBe(first.roomId)
    expect(rotated.roomKey).not.toBe(first.roomKey)
    expect(rotated.hostSecret).not.toBe(first.hostSecret)

    await saveHubSettings(paths, { relayOrigin: 'https://rc.xerxes.dev' })
    expect((await loadHubSettings(paths)).relayOrigin).toBe('https://rc.xerxes.dev')
  })

  test('xerxes rc --local-relay --no-confirm starts end-to-end, preserves saved relay.json, and activates a scanned phone immediately', async () => {
    const dir = await tempDir('xh-rc-cli-')
    const paths = hubPaths({ XERXES_HOME: dir })
    const savedProd = await loadOrCreateRelayCredentials(paths, 'https://rc.xerxes.dev')
    const abort = new AbortController()
    const lines: string[] = []
    let started: RcStartedInfo | undefined

    const exitPromise = runRcCli(['--local-relay', '--no-confirm', '--name', 'CLI Tester'], {
      paths,
      environment: { XERXES_HOME: dir, USER: 'cli-tester' },
      stdout: line => lines.push(line),
      stderr: line => lines.push(line),
      socketExists: () => false,
      signal: abort.signal,
      onReady: info => { started = info },
    })

    await until(() => started !== undefined, 5_000)
    // Production relay.json must remain untouched by --local-relay.
    expect(await loadRelayCredentials(paths)).toEqual(savedProd)
    expect(started!.pairingUrl).toContain('/pair#r1.')

    const parsed = parsePairFragment(new URL(started!.pairingUrl!).hash)!
    const phoneRelay = new RelayClient({
      config: { origin: started!.relayOrigin, roomId: parsed.relay!.roomId, roomKey: parsed.relay!.roomKey },
      storage: memoryStorage(),
    })
    registerCleanup(() => phoneRelay.close())
    const http = createHubHttp(phoneRelay.fetch)

    const consumed = await http.consumePairing({ pairing_id: parsed.pairingId, code: parsed.code, device_label: 'Phone' })
    expect(consumed.status).toBe('accepted')
    if (consumed.status === 'accepted') expect(consumed.active).toBe(true)

    const conn = new HubConnection({
      url: `${started!.relayOrigin.replace(/^http/, 'ws')}/api/hub/v1/ws`,
      socketFactory: phoneRelay.socketFactory,
      ensureSession: async () => ((await http.refresh()).status === 'ok' ? 'ok' : 'denied'),
    })
    registerCleanup(() => conn.close())
    conn.connect()
    await until(() => conn.status().state === 'live', 5_000)
    const hello = await conn.request('hub.hello', {})
    expect((hello.principal as { display_name?: string }).display_name).toBe('CLI Tester')

    conn.close()
    phoneRelay.close()
    abort.abort()
    expect(await exitPromise).toBe(0)
    expect(lines.some(line => line.includes('Xerxes Remote Control (E2EE) is live'))).toBe(true)
  })

  test('re-handshakes cleanly when a newer host supersedes the old host and evicts idle unauthenticated peers', async () => {
    const dir = await tempDir('xh-relay-supersede-')
    const paths = hubPaths({ XERXES_HOME: dir })
    const relayServer = startLocalRelayServer({ hostname: '127.0.0.1', port: 0 })
    registerCleanup(() => relayServer.stop())

    const signer = await loadOrCreateHubSigner({ paths })
    const identity = await createHubIdentity({ paths, signerFingerprint: signer.fingerprint, publicOrigin: relayServer.origin, revocationPollMs: 0 })
    registerCleanup(() => identity.close())
    const owner = identity.admin.bootstrapOwner({ name: 'Owner' })
    const creds = await loadOrCreateRelayCredentials(paths, relayServer.origin)

    const service = createHubService({
      paths,
      signer,
      identity,
      exposure: { host: '127.0.0.1', port: 0 },
      registryPollMs: 0,
    })
    registerCleanup(() => service.stop())
    const hubInfo = await service.start()
    const localHubOrigin = `http://127.0.0.1:${hubInfo.port}`

    const host1 = new HubRelayConnector({
      relayOrigin: creds.relayOrigin,
      roomId: creds.roomId,
      hostSecret: creds.hostSecret,
      roomKey: creds.roomKey,
      localHubOrigin,
      handshakeTimeoutMs: 150,
    })
    registerCleanup(() => host1.close())
    host1.start()
    await host1.waitReady(3_000)

    // 1. Idle unauthenticated client socket is evicted after handshakeTimeoutMs.
    const idleClient = new WebSocket(`${relayServer.origin.replace(/^http/, 'ws')}/relay/v1/client/${creds.roomId}`)
    registerCleanup(() => { try { idleClient.close() } catch { /* ignore */ } })
    let idleClosed = false
    idleClient.addEventListener('close', () => { idleClosed = true })
    await until(() => idleClosed && host1.peerCount === 0, 3_000)

    // 2. Pair a real phone against host1.
    const pairing = identity.admin.createPairing({
      userId: owner.userId,
      label: 'Phone',
      confirm: false,
      relay: { roomId: creds.roomId, roomKey: creds.roomKey },
    })
    const parsed = parsePairFragment(new URL(pairing.url).hash)!
    const phoneRelay = new RelayClient({
      config: { origin: relayServer.origin, roomId: creds.roomId, roomKey: creds.roomKey },
      storage: memoryStorage(),
    })
    registerCleanup(() => phoneRelay.close())
    const http = createHubHttp(phoneRelay.fetch)
    expect((await http.consumePairing({ pairing_id: parsed.pairingId, code: parsed.code, device_label: 'Phone' })).status).toBe('accepted')
    expect((await http.refresh()).status).toBe('ok')

    // 3. Connect host2 with the same hostSecret (superseding host1 without host_status:false).
    const host2 = new HubRelayConnector({
      relayOrigin: creds.relayOrigin,
      roomId: creds.roomId,
      hostSecret: creds.hostSecret,
      roomKey: creds.roomKey,
      localHubOrigin,
    })
    registerCleanup(() => host2.close())
    host2.start()
    await host2.waitReady(3_000)
    host1.close()

    // Phone receives host_status(online:true), tears down host1's cipher, re-handshakes with host2, and keeps working.
    await until(() => phoneRelay.state() === 'ready' && host2.readyPeerCount === 1, 4_000)
    expect(await phoneRelay.verifyLink(2_000)).toBe('ok')
    expect((await http.refresh()).status).toBe('ok')
  })

  test('supports Relay-only hub setup (no Tailscale), Dual mode (Tailscale + Relay together), hub relay CLI, and smart hub pair', async () => {
    // 1. Relay-only `runHubSetup`: Tailscale binary is never invoked.
    const relayOnlyDir = await tempDir('xh-setup-relay-only-')
    const relayOnlyPaths = hubPaths({ XERXES_HOME: relayOnlyDir })
    const relayOnlyCalls: string[][] = []
    const relayOnlyLines: string[] = []
    const relayOnlyResult = await runHubSetup({
      paths: relayOnlyPaths,
      environment: { USER: 'erfan' },
      executable: '/opt/bun',
      scriptPath: '/opt/xerxes/cli.js',
      relayOrigin: 'https://xerxes-rc.example.workers.dev',
      service: false,
    }, {
      platform: 'darwin',
      home: relayOnlyDir,
      tailscale: 'tailscale',
      run: async argv => { relayOnlyCalls.push([...argv]); return { code: 0, stdout: '', stderr: '', timedOut: false } },
      sleep: async () => undefined,
      fetchHealth: async () => true,
      out: line => relayOnlyLines.push(line),
      err: line => relayOnlyLines.push(line),
    })
    expect(relayOnlyCalls.some(argv => argv[0] === 'tailscale')).toBe(false)
    expect(relayOnlyResult.origin).toBe('https://xerxes-rc.example.workers.dev')
    expect(relayOnlyResult.relayOrigin).toBe('https://xerxes-rc.example.workers.dev')
    expect(relayOnlyLines.some(line => line.includes('https://xerxes-rc.example.workers.dev/pair#r1.'))).toBe(true)
    expect((await loadHubSettings(relayOnlyPaths)).relayOrigin).toBe('https://xerxes-rc.example.workers.dev')
    expect((await loadHubSettings(relayOnlyPaths)).publicOrigin).toBeUndefined()

    // On a Relay-only Hub, plain `hub pair --json` automatically issues an #r1. relay QR link.
    const autoPairOut: string[] = []
    expect(await runHubCli(['pair', '--json'], { paths: relayOnlyPaths, stdout: line => autoPairOut.push(line), stderr: () => undefined })).toBe(0)
    const autoPairJson = JSON.parse(autoPairOut.join('\n')) as { url: string }
    expect(autoPairJson.url.startsWith('https://xerxes-rc.example.workers.dev/pair#r1.')).toBe(true)

    // 2. Dual mode `runHubSetup`: BOTH Tailscale Serve AND E2EE Cloudflare relay enabled on one Hub.
    const dualDir = await tempDir('xh-setup-dual-')
    const dualPaths = hubPaths({ XERXES_HOME: dualDir })
    const dualLines: string[] = []
    const dualResult = await runHubSetup({
      paths: dualPaths,
      environment: { USER: 'erfan' },
      executable: '/opt/bun',
      scriptPath: '/opt/xerxes/cli.js',
      tailscale: true,
      relayOrigin: 'https://xerxes-rc.example.workers.dev',
      service: false,
    }, {
      platform: 'linux',
      home: dualDir,
      tailscale: 'tailscale',
      run: async argv => {
        if (argv[0] === 'tailscale' && argv[1] === 'status') {
          return { code: 0, stdout: JSON.stringify({ BackendState: 'Running', Self: { DNSName: 'hub.tail1.ts.net.' } }), stderr: '', timedOut: false }
        }
        return { code: 0, stdout: '', stderr: '', timedOut: false }
      },
      sleep: async () => undefined,
      fetchHealth: async () => true,
      out: line => dualLines.push(line),
      err: line => dualLines.push(line),
    })
    expect(dualResult.origin).toBe('https://hub.tail1.ts.net')
    expect(dualResult.relayOrigin).toBe('https://xerxes-rc.example.workers.dev')
    expect(dualResult.pairingId).toBeDefined()
    expect(dualResult.relayPairingId).toBeDefined()
    expect(dualLines.some(line => line.includes('https://hub.tail1.ts.net/pair#'))).toBe(true)
    expect(dualLines.some(line => line.includes('https://xerxes-rc.example.workers.dev/pair#r1.'))).toBe(true)

    // 3. `hub relay status / enable / rotate / disable` + dual `hub pair` vs `hub pair --relay`.
    const statusOut: string[] = []
    expect(await runHubCli(['relay', 'status', '--json'], { paths: dualPaths, stdout: line => statusOut.push(line), stderr: () => undefined })).toBe(0)
    expect(JSON.parse(statusOut.join('\n'))).toMatchObject({
      enabled: true,
      relay_origin: 'https://xerxes-rc.example.workers.dev',
      tailscale_origin: 'https://hub.tail1.ts.net',
      dual_mode: true,
    })

    const tsPairOut: string[] = []
    expect(await runHubCli(['pair', '--json'], { paths: dualPaths, stdout: line => tsPairOut.push(line), stderr: () => undefined })).toBe(0)
    expect((JSON.parse(tsPairOut.join('\n')) as { url: string }).url.startsWith('https://hub.tail1.ts.net/pair#')).toBe(true)

    const relayPairOut: string[] = []
    expect(await runHubCli(['pair', '--relay', '--json'], { paths: dualPaths, stdout: line => relayPairOut.push(line), stderr: () => undefined })).toBe(0)
    expect((JSON.parse(relayPairOut.join('\n')) as { url: string }).url.startsWith('https://xerxes-rc.example.workers.dev/pair#r1.')).toBe(true)

    const disableOut: string[] = []
    expect(await runHubCli(['relay', 'disable', '--json'], { paths: dualPaths, stdout: line => disableOut.push(line), stderr: () => undefined })).toBe(0)
    expect(JSON.parse(disableOut.join('\n'))).toEqual({ enabled: false, tailscale_origin: 'https://hub.tail1.ts.net' })
    expect(await loadHubSettings(dualPaths)).toMatchObject({ publicOrigin: 'https://hub.tail1.ts.net' })
    expect((await loadHubSettings(dualPaths)).relayOrigin).toBeUndefined()
  })

  test('dual mode serves a direct phone and an E2EE-relay phone simultaneously on the same Hub', async () => {
    const dir = await tempDir('xh-dual-live-')
    const paths = hubPaths({ XERXES_HOME: dir })
    const relayServer = startLocalRelayServer({ hostname: '127.0.0.1', port: 0 })
    registerCleanup(() => relayServer.stop())

    const signer = await loadOrCreateHubSigner({ paths })
    const creds = await loadOrCreateRelayCredentials(paths, relayServer.origin)
    const identity = await createHubIdentity({
      paths,
      signerFingerprint: signer.fingerprint,
      publicOrigin: relayServer.origin,
      revocationPollMs: 0,
    })
    registerCleanup(() => identity.close())
    const owner = identity.admin.bootstrapOwner({ name: 'Dual Owner' })

    const service = createHubService({
      paths,
      signer,
      identity,
      exposure: { host: '127.0.0.1', port: 0 },
      relay: { relayOrigin: creds.relayOrigin, roomId: creds.roomId, hostSecret: creds.hostSecret, roomKey: creds.roomKey },
      registryPollMs: 0,
    })
    registerCleanup(() => service.stop())
    const info = await service.start()
    await service.relayConnector!.waitReady(5_000)

    // Phone A: connects directly to the Hub (same path as Tailscale Serve).
    const directOrigin = `http://127.0.0.1:${info.port}`
    const directPair = identity.admin.createPairing({ userId: owner.userId, label: 'Direct Phone', confirm: false })
    const directParsed = parsePairFragment(new URL(directPair.url).hash)!
    const directConsume = await fetch(`${directOrigin}/api/hub/v1/pair/consume`, {
      method: 'POST',
      headers: { origin: directOrigin, 'content-type': 'application/json' },
      body: JSON.stringify({ pairing_id: directParsed.pairingId, code: directParsed.code, device_label: 'Direct Phone' }),
    })
    expect(directConsume.status).toBe(200)

    // Phone B: connects through the E2EE Cloudflare Worker relay to the exact same Hub.
    const relayPair = identity.admin.createPairing({
      userId: owner.userId,
      label: 'Relay Phone',
      confirm: false,
      relay: { roomId: creds.roomId, roomKey: creds.roomKey },
    })
    const relayParsed = parsePairFragment(new URL(relayPair.url).hash)!
    const phoneRelay = new RelayClient({
      config: { origin: relayServer.origin, roomId: creds.roomId, roomKey: creds.roomKey },
      storage: memoryStorage(),
    })
    registerCleanup(() => phoneRelay.close())
    const relayHttp = createHubHttp(phoneRelay.fetch)
    expect((await relayHttp.consumePairing({ pairing_id: relayParsed.pairingId, code: relayParsed.code, device_label: 'Relay Phone' })).status).toBe('accepted')

    const relayConn = new HubConnection({
      url: `${relayServer.origin.replace(/^http/, 'ws')}/api/hub/v1/ws`,
      socketFactory: phoneRelay.socketFactory,
      ensureSession: async () => ((await relayHttp.refresh()).status === 'ok' ? 'ok' : 'denied'),
    })
    registerCleanup(() => relayConn.close())
    relayConn.connect()
    await until(() => relayConn.status().state === 'live', 5_000)

    // Both the Direct/Tailscale phone and the E2EE Relay phone appear on the exact same Hub!
    const listed = (await relayConn.request('hub.devices.list', {})).devices as Array<{ label: string; status: string }>
    expect(listed.some(d => d.label === 'Direct Phone' && d.status === 'active')).toBe(true)
    expect(listed.some(d => d.label === 'Relay Phone' && d.status === 'active')).toBe(true)
  })

  test('xerxes hub local-init bootstraps owner, local machine and E2EE relay idempotently for Desktop Settings', async () => {
    const dir = await tempDir('xh-local-init-')
    const paths = hubPaths({ XERXES_HOME: dir })
    const run = async (args: string[]) => {
      const out: string[] = []
      const err: string[] = []
      const code = await runHubCli(args, { paths, stdout: line => out.push(line), stderr: line => err.push(line) })
      return { code, stdout: out.join('\n'), stderr: err.join('\n') }
    }

    const first = await run(['local-init', '--relay', 'https://xerxes-rc.example.workers.dev', '--name', 'Erfan', '--machine', 'My Mac', '--no-start', '--json'])
    expect(first.code, first.stderr).toBe(0)
    const parsed1 = JSON.parse(first.stdout) as {
      hub_id: string; local_origin: string; relay_origin: string; room_id: string; dual_mode: boolean; machine_id: string; running: boolean
    }
    expect(parsed1.local_origin).toBe('http://127.0.0.1:8737')
    expect(parsed1.relay_origin).toBe('https://xerxes-rc.example.workers.dev')
    expect(parsed1.room_id.length).toBeGreaterThan(8)
    expect(parsed1.dual_mode).toBe(false)
    expect(parsed1.machine_id).toBeTruthy()
    expect(parsed1.running).toBe(false)

    // Re-running local-init is safe and preserves owner, machine id, and E2EE room id.
    const second = await run(['local-init', '--relay', 'https://xerxes-rc.example.workers.dev', '--machine', 'My Mac', '--no-start', '--json'])
    expect(second.code, second.stderr).toBe(0)
    const parsed2 = JSON.parse(second.stdout) as typeof parsed1
    expect(parsed2.hub_id).toBe(parsed1.hub_id)
    expect(parsed2.room_id).toBe(parsed1.room_id)
    expect(parsed2.machine_id).toBe(parsed1.machine_id)

    // Direct loopback desktop pairing works alongside E2EE phone pairing on the same local Hub.
    const desktopPair = await run(['pair', '--no-confirm', '--direct', '--origin', parsed1.local_origin, '--label', 'Desktop', '--json'])
    expect(desktopPair.code, desktopPair.stderr).toBe(0)
    expect((JSON.parse(desktopPair.stdout) as { url: string }).url.startsWith('http://127.0.0.1:8737/pair#')).toBe(true)

    const phonePair = await run(['pair', '--relay', '--label', 'iPhone', '--json'])
    expect(phonePair.code, phonePair.stderr).toBe(0)
    expect((JSON.parse(phonePair.stdout) as { url: string }).url.startsWith('https://xerxes-rc.example.workers.dev/pair#r1.')).toBe(true)

    // `xerxes hub tailscale enable|disable --json` automates Tailscale discovery and Serve proxying.
    const tsCalls: string[][] = []
    const runTs = async (args: string[]) => {
      const out: string[] = []
      const err: string[] = []
      const code = await runHubCli(args, {
        paths,
        stdout: line => out.push(line),
        stderr: line => err.push(line),
        runCommand: async argv => {
          tsCalls.push([...argv])
          if (argv[1] === 'status') {
            return { code: 0, stdout: JSON.stringify({ BackendState: 'Running', Self: { DNSName: 'mac.tail1.ts.net.' } }), stderr: '', timedOut: false }
          }
          return { code: 0, stdout: 'Serve started', stderr: '', timedOut: false }
        },
      })
      return { code, stdout: out.join('\n'), stderr: err.join('\n') }
    }
    const tsOn = await runTs(['tailscale', 'enable', '--json'])
    expect(tsOn.code, tsOn.stderr).toBe(0)
    expect(JSON.parse(tsOn.stdout)).toMatchObject({ enabled: true, tailscale_origin: 'https://mac.tail1.ts.net', active: true, dual_mode: true })
    expect(tsCalls.some(argv => argv.includes('serve') && argv.includes('--bg') && argv.includes('http://127.0.0.1:8737'))).toBe(true)
    expect((await loadHubSettings(paths)).publicOrigin).toBe('https://mac.tail1.ts.net')

    const tsOff = await runTs(['tailscale', 'disable', '--json'])
    expect(tsOff.code, tsOff.stderr).toBe(0)
    expect(JSON.parse(tsOff.stdout)).toMatchObject({ enabled: false, tailscale_origin: null, active: false })
    expect(tsCalls.some(argv => argv.includes('serve') && argv.includes('off'))).toBe(true)
    expect((await loadHubSettings(paths)).publicOrigin).toBeUndefined()
    // Disabling Tailscale preserves the E2EE Cloudflare relay setting.
    expect((await loadHubSettings(paths)).relayOrigin).toBe('https://xerxes-rc.example.workers.dev')
  })

  test('hub machines sync-ssh discovers running remote SSH daemons from machines.json and enrolls local Hub key', async () => {
    const dir = await tempDir('xh-sync-ssh-')
    const paths = hubPaths({ XERXES_HOME: dir })
    await Bun.write(paths.machinesPath, JSON.stringify({
      machines: [
        { alias: 'TPU-workspace', target: 'n_server_spot_m', workspacePath: '/home/erfan/EasyDeL' },
        { alias: 'TPU-second-folder', target: 'n_server_spot_m', workspacePath: '/home/erfan/Other' },
        { alias: 'offline-host', target: 'dead-host', workspacePath: '/home/erfan/app' },
      ],
    }))
    const enrolledSockets: string[] = []
    const probedTargets: string[] = []
    const out: string[] = []
    const err: string[] = []
    const code = await runHubCli(['machines', 'sync-ssh', '--json'], {
      paths,
      stdout: line => out.push(line),
      stderr: line => err.push(line),
      runCommand: async argv => {
        const target = argv[argv.length - 2]!
        probedTargets.push(target)
        if (target === 'n_server_spot_m') {
          return { code: 0, stdout: 'Welcome banner\n/home/erfan/.xerxes/daemon/global-abc123.sock\n', stderr: '', timedOut: false }
        }
        return { code: 255, stdout: '', stderr: 'ssh: connect to host dead-host: Operation timed out', timedOut: false }
      },
      openTunnel: async opts => ({ socketPath: `/tmp/fake-tunnel-${opts.sshAlias}.sock`, close: async () => undefined }),
      enrollLocal: async ({ socketPath }) => { enrolledSockets.push(socketPath) },
    })
    expect(code, err.join('\n')).toBe(0)
    // Deduplicates duplicate targets from machines.json and probes each host once.
    expect(probedTargets).toEqual(['n_server_spot_m', 'dead-host'])
    const parsed = JSON.parse(out.join('\n')) as {
      total_saved: number
      synced_count: number
      synced: Array<{ machine_id: string; label: string; target: string; remote_socket: string; created: boolean; enrolled: boolean }>
      skipped: Array<{ label: string; target: string; reason: string }>
    }
    expect(parsed.total_saved).toBe(2)
    expect(parsed.synced_count).toBe(1)
    expect(parsed.synced[0]).toMatchObject({
      label: 'TPU-workspace',
      target: 'n_server_spot_m',
      remote_socket: '/home/erfan/.xerxes/daemon/global-abc123.sock',
      created: true,
      enrolled: true,
    })
    expect(parsed.skipped).toEqual([{ label: 'offline-host', target: 'dead-host', reason: 'ssh: connect to host dead-host: Operation timed out' }])
    expect(enrolledSockets).toEqual(['/tmp/fake-tunnel-n_server_spot_m.sock'])

    // `hub trust --local --socket <path> --json` pins the local Hub key without SSH.
    const fakeSocket = join(dir, 'local-forward.sock')
    await Bun.write(fakeSocket, '')
    const trustOut: string[] = []
    const trustCode = await runHubCli(['trust', '--local', '--socket', fakeSocket, '--json'], {
      paths,
      stdout: line => trustOut.push(line),
      stderr: () => undefined,
      enrollLocal: async ({ socketPath }) => { enrolledSockets.push(socketPath) },
    })
    expect(trustCode).toBe(0)
    expect(JSON.parse(trustOut.join('\n'))).toMatchObject({ enrolled: true })
    expect(enrolledSockets.at(-1)).toBe(fakeSocket)
  })
})
