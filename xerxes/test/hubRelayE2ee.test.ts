// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { afterEach, describe, expect, test } from 'bun:test'
import { stat } from 'node:fs/promises'
import { join } from 'node:path'

import { HubConnection } from '../src/client/hubConnection.js'
import { RelayClient, type RelayKeyValueStorage } from '../src/client/relayClient.js'
import { randomBase64url } from '../src/client/relayCrypto.js'
import { relayHostWsUrl } from '../src/client/relayProtocol.js'
import { runHubCli, type HubCliOptions } from '../src/hub/cli.js'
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

const RELAY_ORIGIN = 'https://xerxes-rc.example.workers.dev'
const memoryStorage = (): RelayKeyValueStorage => {
  const m = new Map<string, string>()
  return { getItem: k => m.get(k) ?? null, setItem: (k, v) => { m.set(k, v) }, removeItem: k => { m.delete(k) } }
}
async function startRelayHub(prefix: string, opts: { ownerName?: string; attachRelay?: boolean; onWire?: (e: LocalRelayWireEvent) => void } = {}) {
  const dir = await tempDir(prefix), paths = hubPaths({ XERXES_HOME: dir })
  const relayServer = startLocalRelayServer({ hostname: '127.0.0.1', port: 0, ...(opts.onWire ? { onWireMessage: opts.onWire } : {}) })
  registerCleanup(() => relayServer.stop())
  const signer = await loadOrCreateHubSigner({ paths })
  const identity = await createHubIdentity({ paths, signerFingerprint: signer.fingerprint, publicOrigin: relayServer.origin, revocationPollMs: 0 })
  registerCleanup(() => identity.close())
  const owner = identity.admin.bootstrapOwner({ name: opts.ownerName ?? 'Owner' }), creds = await loadOrCreateRelayCredentials(paths, relayServer.origin)
  const service = createHubService({
    paths, signer, identity, exposure: { host: '127.0.0.1', port: 0 }, registryPollMs: 0,
    ...(opts.attachRelay === false ? {} : { relay: { relayOrigin: creds.relayOrigin, roomId: creds.roomId, hostSecret: creds.hostSecret, roomKey: creds.roomKey } }),
  })
  registerCleanup(() => service.stop())
  const info = await service.start()
  if (opts.attachRelay !== false) await service.relayConnector!.waitReady(5_000)
  return { dir, paths, relayServer, signer, identity, owner, creds, service, info }
}
function makePhone(origin: string, roomId: string, roomKey: string) {
  const phoneRelay = new RelayClient({ config: { origin, roomId, roomKey }, storage: memoryStorage() })
  registerCleanup(() => phoneRelay.close())
  return { phoneRelay, http: createHubHttp(phoneRelay.fetch) }
}
function connectHubOverRelay(origin: string, phoneRelay: RelayClient, http: ReturnType<typeof createHubHttp>) {
  const conn = new HubConnection({
    url: `${origin.replace(/^http/, 'ws')}/api/hub/v1/ws`, socketFactory: phoneRelay.socketFactory,
    ensureSession: async () => { const o = await http.refresh(); return o.status === 'ok' ? 'ok' : o.status === 'denied' ? 'denied' : 'unavailable' },
  })
  registerCleanup(() => conn.close()); conn.connect(); return conn
}
async function runCli(paths: ReturnType<typeof hubPaths>, args: string[], extra: Partial<HubCliOptions> = {}) {
  const out: string[] = [], err: string[] = []
  const code = await runHubCli(args, { paths, stdout: l => out.push(l), stderr: l => err.push(l), ...extra })
  return { code, stdout: out.join('\n'), stderr: err.join('\n') }
}

describe('E2EE Cloudflare Worker relay: full end-to-end integration', () => {
  test('pairs a phone over E2EE, runs Hub v1 RPCs, keeps wire zero-knowledge, and enforces revocation', async () => {
    const wireEvents: LocalRelayWireEvent[] = []
    const { relayServer, signer, identity, owner, creds } = await startRelayHub('xh-relay-e2e-', { ownerName: 'Alice Owner', onWire: e => wireEvents.push(e) })
    const pairing = identity.admin.createPairing({ userId: owner.userId, label: 'Test iPhone', confirm: true, relay: { roomId: creds.roomId, roomKey: creds.roomKey } })
    expect(pairing.url.startsWith(`${relayServer.origin}/pair#r1.`)).toBe(true); expect(pairing.qrSvg).not.toBeNull(); expect(pairing.qrTerminal).not.toBeNull()
    const parsed = parsePairFragment(new URL(pairing.url).hash)
    expect(parsed?.relay).toEqual({ roomId: creds.roomId, roomKey: creds.roomKey })
    const { phoneRelay, http } = makePhone(relayServer.origin, parsed!.relay!.roomId, parsed!.relay!.roomKey)
    expect(await http.consumePairing({ pairing_id: parsed!.pairingId, code: parsed!.code, device_label: 'Test iPhone' })).toEqual({ status: 'accepted', active: false, comparisonCode: pairing.comparisonCode })
    expect(await http.refresh()).toEqual({ status: 'pending' })
    const confirmed = identity.admin.confirmPairing(pairing.pairingId, pairing.comparisonCode)
    expect((await http.refresh()).status).toBe('ok')
    const connection = connectHubOverRelay(relayServer.origin, phoneRelay, http)
    await until(() => connection.status().state === 'live', 5_000)
    const hello = await connection.request('hub.hello', {})
    expect(hello.protocol_version).toBe(1); expect(hello.hub_id).toBe(signer.hubId); expect((hello.principal as { display_name?: string }).display_name).toBe('Alice Owner')
    const devices = (await connection.request('hub.devices.list', {})).devices as Array<{ id: string; label: string; status: string }>
    expect(devices.some(d => d.id === confirmed.deviceId && d.label === 'Test iPhone' && d.status === 'active')).toBe(true)
    expect((await phoneRelay.fetch('/api/hub/v1/not-allowlisted', { method: 'GET' })).status).toBe(404)
    expect(wireEvents.some(e => e.kind === 'binary')).toBe(true)
    const allWireText = wireEvents.map(e => (typeof e.payload === 'string' ? e.payload : Buffer.from(e.payload).toString('latin1'))).join('\n')
    for (const secret of [creds.roomKey, parsed!.code, '__Host-xerxes_session', '__Host-xerxes_refresh', 'xs1.', 'xr1.', 'hub.hello', 'hub.devices.list', 'Alice Owner', 'Test iPhone']) expect(allWireText).not.toContain(secret)
    identity.admin.revokeDevice(confirmed.deviceId, 'lost phone')
    await until(() => connection.status().state === 'revoked', 5_000)
    expect((await http.refresh()).status).toBe('denied')
  })

  test('pins hostSecret SHA-256 on first connect and rejects hijack attempts and wrong room keys', async () => {
    const relayServer = startLocalRelayServer({ hostname: '127.0.0.1', port: 0 }); registerCleanup(() => relayServer.stop())
    const health = await fetch(`${relayServer.origin}/healthz`)
    expect(health.status).toBe(200); expect(await health.json()).toEqual({ status: 'ok', mode: 'e2ee-relay', version: 1 })
    expect(health.headers.get('content-security-policy')).toContain("object-src 'none'"); expect(health.headers.get('x-frame-options')).toBe('DENY')
    const unpaired = await fetch(`${relayServer.origin}/api/hub/v1/session/refresh`, { method: 'POST' })
    expect(unpaired.status).toBe(401); expect(((await unpaired.json()) as { error?: { reason?: string } }).error?.reason).toBe('no_session')
    expect((await fetch(`${relayServer.origin}/relay/v1/unknown`)).status).toBe(404); expect((await fetch(`${relayServer.origin}/api/other`)).status).toBe(404)
    const roomId = `rm_${randomBase64url(16)}`, realSecret = randomBase64url(32), hostUrl = `${relayServer.origin}/relay/v1/host/${roomId}`
    const wsHeaders = { upgrade: 'websocket', connection: 'Upgrade', 'sec-websocket-key': 'dGhlIHNhbXBsZSBub25jZQ==', 'sec-websocket-version': '13' }
    expect((await fetch(hostUrl, { headers: wsHeaders })).status).toBe(401)
    const BunWebSocket = WebSocket as unknown as new (url: string, options: { headers: Record<string, string> }) => WebSocket
    const hostWs = new BunWebSocket(relayHostWsUrl(relayServer.origin, roomId), { headers: { authorization: `Bearer ${realSecret}` } })
    registerCleanup(() => { try { hostWs.close() } catch { /* ignore */ } })
    let hostReady = false
    hostWs.addEventListener('message', e => { if (typeof e.data === 'string' && e.data.includes('"host_ready"')) hostReady = true })
    await until(() => hostReady, 3_000)
    expect((await fetch(hostUrl, { headers: { ...wsHeaders, authorization: `Bearer ${randomBase64url(32)}` } })).status).toBe(403)
  })

  test('rejects a phone using the wrong E2EE roomKey during handshake', async () => {
    const { relayServer, creds } = await startRelayHub('xh-relay-badkey-')
    const badPhone = new RelayClient({ config: { origin: relayServer.origin, roomId: creds.roomId, roomKey: randomBase64url(32) }, readyWaitMs: 1_500 })
    registerCleanup(() => badPhone.close())
    await expect(badPhone.ensureReady()).rejects.toThrow(/Invalid room key|handshake|timed out/i)
  })

  test('persists relay credentials with 0600 permissions, reuses them, and rotates on request', async () => {
    const paths = hubPaths({ XERXES_HOME: await tempDir('xh-relay-state-') })
    const first = await loadOrCreateRelayCredentials(paths, 'https://rc.xerxes.dev')
    expect(await loadOrCreateRelayCredentials(paths, 'https://rc.xerxes.dev')).toEqual(first); expect(await loadRelayCredentials(paths)).toEqual(first)
    expect((await stat(relayCredentialsPath(paths))).mode & 0o777).toBe(0o600)
    const rotated = await loadOrCreateRelayCredentials(paths, 'https://rc.xerxes.dev', { rotate: true })
    expect(rotated.roomId).not.toBe(first.roomId); expect(rotated.roomKey).not.toBe(first.roomKey); expect(rotated.hostSecret).not.toBe(first.hostSecret)
    await saveHubSettings(paths, { relayOrigin: 'https://rc.xerxes.dev' }); expect((await loadHubSettings(paths)).relayOrigin).toBe('https://rc.xerxes.dev')
  })

  test('xerxes rc --local-relay --no-confirm starts end-to-end, preserves saved relay.json, and activates a scanned phone immediately', async () => {
    const dir = await tempDir('xh-rc-cli-'), paths = hubPaths({ XERXES_HOME: dir }), savedProd = await loadOrCreateRelayCredentials(paths, 'https://rc.xerxes.dev')
    const abort = new AbortController(), lines: string[] = []; let started: RcStartedInfo | undefined
    const exitPromise = runRcCli(['--local-relay', '--no-confirm', '--name', 'CLI Tester'], {
      paths, environment: { XERXES_HOME: dir, USER: 'cli-tester' }, stdout: l => lines.push(l), stderr: l => lines.push(l), socketExists: () => false, signal: abort.signal, onReady: i => { started = i },
    })
    await until(() => started !== undefined, 5_000)
    expect(await loadRelayCredentials(paths)).toEqual(savedProd); expect(started!.pairingUrl).toContain('/pair#r1.')
    const parsed = parsePairFragment(new URL(started!.pairingUrl!).hash)!, { phoneRelay, http } = makePhone(started!.relayOrigin, parsed.relay!.roomId, parsed.relay!.roomKey)
    const consumed = await http.consumePairing({ pairing_id: parsed.pairingId, code: parsed.code, device_label: 'Phone' })
    expect(consumed.status).toBe('accepted'); if (consumed.status === 'accepted') expect(consumed.active).toBe(true)
    const conn = connectHubOverRelay(started!.relayOrigin, phoneRelay, http); await until(() => conn.status().state === 'live', 5_000)
    expect(((await conn.request('hub.hello', {})).principal as { display_name?: string }).display_name).toBe('CLI Tester')
    conn.close(); phoneRelay.close(); abort.abort(); expect(await exitPromise).toBe(0)
    expect(lines.some(l => l.includes('Xerxes Remote Control (E2EE) is live'))).toBe(true)
  })

  test('re-handshakes cleanly when a newer host supersedes the old host and evicts idle unauthenticated peers', async () => {
    const { relayServer, identity, owner, creds, info } = await startRelayHub('xh-relay-supersede-', { attachRelay: false })
    const mkHost = (handshakeTimeoutMs?: number) => {
      const h = new HubRelayConnector({ relayOrigin: creds.relayOrigin, roomId: creds.roomId, hostSecret: creds.hostSecret, roomKey: creds.roomKey, localHubOrigin: `http://127.0.0.1:${info.port}`, ...(handshakeTimeoutMs === undefined ? {} : { handshakeTimeoutMs }) })
      registerCleanup(() => h.close()); h.start(); return h
    }
    const host1 = mkHost(150); await host1.waitReady(3_000)
    const idleClient = new WebSocket(`${relayServer.origin.replace(/^http/, 'ws')}/relay/v1/client/${creds.roomId}`)
    registerCleanup(() => { try { idleClient.close() } catch { /* ignore */ } })
    let idleClosed = false; idleClient.addEventListener('close', () => { idleClosed = true })
    await until(() => idleClosed && host1.peerCount === 0, 3_000)
    const parsed = parsePairFragment(new URL(identity.admin.createPairing({ userId: owner.userId, label: 'Phone', confirm: false, relay: { roomId: creds.roomId, roomKey: creds.roomKey } }).url).hash)!
    const { phoneRelay, http } = makePhone(relayServer.origin, creds.roomId, creds.roomKey)
    expect((await http.consumePairing({ pairing_id: parsed.pairingId, code: parsed.code, device_label: 'Phone' })).status).toBe('accepted')
    expect((await http.refresh()).status).toBe('ok')
    const host2 = mkHost(); await host2.waitReady(3_000); host1.close()
    await until(() => phoneRelay.state() === 'ready' && host2.readyPeerCount === 1, 4_000)
    expect(await phoneRelay.verifyLink(2_000)).toBe('ok'); expect((await http.refresh()).status).toBe('ok')
  })

  test('supports Relay-only hub setup (no Tailscale), Dual mode (Tailscale + Relay together), hub relay CLI, and smart hub pair', async () => {
    const relayOnlyDir = await tempDir('xh-setup-relay-only-'), relayOnlyPaths = hubPaths({ XERXES_HOME: relayOnlyDir }), relayOnlyCalls: string[][] = [], relayOnlyLines: string[] = []
    const relayOnlyResult = await runHubSetup(
      { paths: relayOnlyPaths, environment: { USER: 'alice' }, executable: '/opt/bun', scriptPath: '/opt/xerxes/cli.js', relayOrigin: RELAY_ORIGIN, service: false },
      { platform: 'darwin', home: relayOnlyDir, tailscale: 'tailscale', run: async argv => (relayOnlyCalls.push([...argv]), { code: 0, stdout: '', stderr: '', timedOut: false }), sleep: async () => undefined, fetchHealth: async () => true, out: l => relayOnlyLines.push(l), err: l => relayOnlyLines.push(l) },
    )
    expect(relayOnlyCalls.some(a => a[0] === 'tailscale')).toBe(false); expect(relayOnlyResult.origin).toBe(RELAY_ORIGIN); expect(relayOnlyResult.relayOrigin).toBe(RELAY_ORIGIN)
    expect(relayOnlyLines.some(l => l.includes(`${RELAY_ORIGIN}/pair#r1.`))).toBe(true)
    expect((await loadHubSettings(relayOnlyPaths)).relayOrigin).toBe(RELAY_ORIGIN); expect((await loadHubSettings(relayOnlyPaths)).publicOrigin).toBeUndefined()
    const autoPair = await runCli(relayOnlyPaths, ['pair', '--json'])
    expect(autoPair.code).toBe(0); expect((JSON.parse(autoPair.stdout) as { url: string }).url.startsWith(`${RELAY_ORIGIN}/pair#r1.`)).toBe(true)

    const dualDir = await tempDir('xh-setup-dual-'), dualPaths = hubPaths({ XERXES_HOME: dualDir }), dualLines: string[] = []
    const dualResult = await runHubSetup(
      { paths: dualPaths, environment: { USER: 'alice' }, executable: '/opt/bun', scriptPath: '/opt/xerxes/cli.js', tailscale: true, relayOrigin: RELAY_ORIGIN, service: false },
      { platform: 'linux', home: dualDir, tailscale: 'tailscale', run: async argv => ({ code: 0, stdout: argv[0] === 'tailscale' && argv[1] === 'status' ? JSON.stringify({ BackendState: 'Running', Self: { DNSName: 'hub.tail1.ts.net.' } }) : '', stderr: '', timedOut: false }), sleep: async () => undefined, fetchHealth: async () => true, out: l => dualLines.push(l), err: l => dualLines.push(l) },
    )
    expect(dualResult).toMatchObject({ origin: 'https://hub.tail1.ts.net', relayOrigin: RELAY_ORIGIN }); expect(dualResult.pairingId).toBeDefined(); expect(dualResult.relayPairingId).toBeDefined()
    expect(dualLines.some(l => l.includes('https://hub.tail1.ts.net/pair#'))).toBe(true); expect(dualLines.some(l => l.includes(`${RELAY_ORIGIN}/pair#r1.`))).toBe(true)
    const statusRes = await runCli(dualPaths, ['relay', 'status', '--json'])
    expect(statusRes.code).toBe(0); expect(JSON.parse(statusRes.stdout)).toMatchObject({ enabled: true, relay_origin: RELAY_ORIGIN, tailscale_origin: 'https://hub.tail1.ts.net', dual_mode: true })
    const tsPair = await runCli(dualPaths, ['pair', '--json']), relayPair = await runCli(dualPaths, ['pair', '--relay', '--json']), disableRes = await runCli(dualPaths, ['relay', 'disable', '--json'])
    expect(tsPair.code).toBe(0); expect((JSON.parse(tsPair.stdout) as { url: string }).url.startsWith('https://hub.tail1.ts.net/pair#')).toBe(true)
    expect(relayPair.code).toBe(0); expect((JSON.parse(relayPair.stdout) as { url: string }).url.startsWith(`${RELAY_ORIGIN}/pair#r1.`)).toBe(true)
    expect(disableRes.code).toBe(0); expect(JSON.parse(disableRes.stdout)).toEqual({ enabled: false, tailscale_origin: 'https://hub.tail1.ts.net' })
    expect(await loadHubSettings(dualPaths)).toMatchObject({ publicOrigin: 'https://hub.tail1.ts.net' }); expect((await loadHubSettings(dualPaths)).relayOrigin).toBeUndefined()
  })

  test('dual mode serves a direct phone and an E2EE-relay phone simultaneously on the same Hub', async () => {
    const { relayServer, identity, owner, creds, info } = await startRelayHub('xh-dual-live-', { ownerName: 'Dual Owner' }), directOrigin = `http://127.0.0.1:${info.port}`
    const directParsed = parsePairFragment(new URL(identity.admin.createPairing({ userId: owner.userId, label: 'Direct Phone', confirm: false }).url).hash)!
    expect((await fetch(`${directOrigin}/api/hub/v1/pair/consume`, { method: 'POST', headers: { origin: directOrigin, 'content-type': 'application/json' }, body: JSON.stringify({ pairing_id: directParsed.pairingId, code: directParsed.code, device_label: 'Direct Phone' }) })).status).toBe(200)
    const relayParsed = parsePairFragment(new URL(identity.admin.createPairing({ userId: owner.userId, label: 'Relay Phone', confirm: false, relay: { roomId: creds.roomId, roomKey: creds.roomKey } }).url).hash)!
    const { phoneRelay, http: relayHttp } = makePhone(relayServer.origin, creds.roomId, creds.roomKey)
    expect((await relayHttp.consumePairing({ pairing_id: relayParsed.pairingId, code: relayParsed.code, device_label: 'Relay Phone' })).status).toBe('accepted')
    const relayConn = connectHubOverRelay(relayServer.origin, phoneRelay, relayHttp); await until(() => relayConn.status().state === 'live', 5_000)
    const listed = (await relayConn.request('hub.devices.list', {})).devices as Array<{ label: string; status: string }>
    expect(listed.some(d => d.label === 'Direct Phone' && d.status === 'active')).toBe(true); expect(listed.some(d => d.label === 'Relay Phone' && d.status === 'active')).toBe(true)
  })

  test('xerxes hub local-init bootstraps owner, local machine and E2EE relay idempotently for Desktop Settings', async () => {
    const paths = hubPaths({ XERXES_HOME: await tempDir('xh-local-init-') })
    const first = await runCli(paths, ['local-init', '--relay', RELAY_ORIGIN, '--name', 'Alice', '--machine', 'My Mac', '--no-start', '--json'])
    expect(first.code, first.stderr).toBe(0)
    const parsed1 = JSON.parse(first.stdout) as { hub_id: string; local_origin: string; relay_origin: string; room_id: string; dual_mode: boolean; machine_id: string; running: boolean }
    expect(parsed1).toMatchObject({ local_origin: 'http://127.0.0.1:8737', relay_origin: RELAY_ORIGIN, dual_mode: false, running: false })
    expect(parsed1.room_id.length).toBeGreaterThan(8); expect(parsed1.machine_id).toBeTruthy()
    const second = await runCli(paths, ['local-init', '--relay', RELAY_ORIGIN, '--machine', 'My Mac', '--no-start', '--json'])
    expect(second.code, second.stderr).toBe(0); const parsed2 = JSON.parse(second.stdout) as typeof parsed1
    expect({ hub_id: parsed2.hub_id, room_id: parsed2.room_id, machine_id: parsed2.machine_id }).toEqual({ hub_id: parsed1.hub_id, room_id: parsed1.room_id, machine_id: parsed1.machine_id })
    const desktopPair = await runCli(paths, ['pair', '--no-confirm', '--direct', '--origin', parsed1.local_origin, '--label', 'Desktop', '--json'])
    expect(desktopPair.code, desktopPair.stderr).toBe(0); expect((JSON.parse(desktopPair.stdout) as { url: string }).url.startsWith('http://127.0.0.1:8737/pair#')).toBe(true)
    const phonePair = await runCli(paths, ['pair', '--relay', '--label', 'iPhone', '--json'])
    expect(phonePair.code, phonePair.stderr).toBe(0); expect((JSON.parse(phonePair.stdout) as { url: string }).url.startsWith(`${RELAY_ORIGIN}/pair#r1.`)).toBe(true)
    const tsCalls: string[][] = []
    const runTs = (args: string[]) => runCli(paths, args, {
      runCommand: async argv => (tsCalls.push([...argv]), { code: 0, stdout: argv[1] === 'status' ? JSON.stringify({ BackendState: 'Running', Self: { DNSName: 'mac.tail1.ts.net.' } }) : 'Serve started', stderr: '', timedOut: false }),
    })
    const tsOn = await runTs(['tailscale', 'enable', '--json']), tsOff = await runTs(['tailscale', 'disable', '--json'])
    expect(tsOn.code, tsOn.stderr).toBe(0); expect(JSON.parse(tsOn.stdout)).toMatchObject({ enabled: true, tailscale_origin: 'https://mac.tail1.ts.net', active: true, dual_mode: true })
    expect(tsCalls.some(a => a.includes('serve') && a.includes('--bg') && a.includes('http://127.0.0.1:8737'))).toBe(true)
    expect(tsOff.code, tsOff.stderr).toBe(0); expect(JSON.parse(tsOff.stdout)).toMatchObject({ enabled: false, tailscale_origin: null, active: false })
    expect(tsCalls.some(a => a.includes('serve') && a.includes('off'))).toBe(true)
    expect((await loadHubSettings(paths)).publicOrigin).toBeUndefined(); expect((await loadHubSettings(paths)).relayOrigin).toBe(RELAY_ORIGIN)
  })

  test('hub machines sync-ssh discovers running remote SSH daemons from machines.json and enrolls local Hub key', async () => {
    const dir = await tempDir('xh-sync-ssh-'), paths = hubPaths({ XERXES_HOME: dir })
    await Bun.write(paths.machinesPath, JSON.stringify({
      machines: [
        { alias: 'GPU-workspace', target: 'build-box-1', workspacePath: '/srv/alice/proj-a' },
        { alias: 'GPU-second-folder', target: 'build-box-1', workspacePath: '/srv/alice/proj-b' },
        { alias: 'offline-host', target: 'dead-host', workspacePath: '/srv/alice/app' },
      ],
    }))
    const enrolledSockets: string[] = [], probedTargets: string[] = []
    const res = await runCli(paths, ['machines', 'sync-ssh', '--json'], {
      runCommand: async argv => {
        const target = argv[argv.length - 2]!; probedTargets.push(target)
        return target === 'build-box-1' ? { code: 0, stdout: 'Welcome banner\n/srv/alice/.xerxes/daemon/global-abc123.sock\n', stderr: '', timedOut: false } : { code: 255, stdout: '', stderr: 'ssh: connect to host dead-host: Operation timed out', timedOut: false }
      },
      openTunnel: async opts => ({ socketPath: `/tmp/fake-tunnel-${opts.sshAlias}.sock`, close: async () => undefined }),
      enrollLocal: async ({ socketPath }) => { enrolledSockets.push(socketPath) },
    })
    expect(res.code, res.stderr).toBe(0); expect(probedTargets).toEqual(['build-box-1', 'dead-host'])
    const parsed = JSON.parse(res.stdout) as { total_saved: number; synced_count: number; synced: Record<string, unknown>[]; skipped: Record<string, unknown>[] }
    expect(parsed.total_saved).toBe(2); expect(parsed.synced_count).toBe(1)
    expect(parsed.synced[0]).toMatchObject({ label: 'GPU-workspace', target: 'build-box-1', remote_socket: '/srv/alice/.xerxes/daemon/global-abc123.sock', created: true, enrolled: true })
    expect(parsed.skipped).toEqual([{ label: 'offline-host', target: 'dead-host', reason: 'ssh: connect to host dead-host: Operation timed out' }])
    expect(enrolledSockets).toEqual(['/tmp/fake-tunnel-build-box-1.sock'])
    const fakeSocket = join(dir, 'local-forward.sock'); await Bun.write(fakeSocket, '')
    const trust = await runCli(paths, ['trust', '--local', '--socket', fakeSocket, '--json'], { enrollLocal: async ({ socketPath }) => { enrolledSockets.push(socketPath) } })
    expect(trust.code).toBe(0); expect(JSON.parse(trust.stdout)).toMatchObject({ enrolled: true }); expect(enrolledSockets.at(-1)).toBe(fakeSocket)
  })
})
