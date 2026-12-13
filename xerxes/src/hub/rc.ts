// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { hostname, userInfo } from 'node:os'
import { resolve } from 'node:path'
import { createInterface } from 'node:readline/promises'
import { profileSessionOptions } from '../auth/profileSessionOptions.js'
import { ProfileStore } from '../bridge/profiles.js'
import { normalizeRelayOrigin } from '../client/relayProtocol.js'
import { isNamedPipePath } from '../core/hostPlatform.js'
import { daemonPaths } from '../daemon/paths.js'
import { createLlmClient } from '../llms/client.js'
import { HubDaemonClient } from './daemonClient.js'
import { createHubIdentity } from './identity/index.js'
import { getHubStatus } from './lifecycle.js'
import { startLocalRelayServer, type LocalRelayServer } from './localRelayServer.js'
import { hubPaths, type HubPaths } from './paths.js'
import { generateRelayCredentials, loadOrCreateRelayCredentials, loadRelayCredentials, type RelayCredentials } from './relayState.js'
import { createHubService, type HubService, type HubServiceSupervisorConfig } from './service.js'
import { loadHubSettings, settingsEnvironment } from './settings.js'
import { loadOrCreateHubSigner } from './signer.js'
import { SUPERVISOR_ENV, SUPERVISOR_SETUP_HINT, createLlmModelPort } from './supervisor/index.js'
import { idleMsFromEnvironment } from './supervisor/idleWatchdog.js'
import { WorkspaceRegistry } from './workspaceRegistry.js'

export const RC_HELP = `Usage: xerxes rc [options]
Start Remote Control over a zero-knowledge E2EE Cloudflare Worker relay (no VPS, SSH, or Tailscale).
Options:
  --relay <https://...>   Cloudflare Worker relay origin (also XERXES_RELAY_URL / XERXES_HUB_RELAY_ORIGIN)
  --name <owner>          Owner display name on first run (default: OS username)
  --machine <label>       Label for this machine (default: hostname)
  --socket <path>         Local daemon socket (default: global Xerxes daemon socket)
  --port <n>              Local loopback Hub port (default: ephemeral)
  --no-confirm            Activate scanned phones without typing the 6-digit code
  --no-pair               Start relay link without generating a new pairing QR
  --rotate                Generate a new room id and E2EE key (disconnects old phones)
  --local-relay           Start an embedded local test relay on 127.0.0.1
  --help                  Show this help
Deploy free relay: bun run --cwd xerxes build:mobile && cd relay && bunx wrangler deploy
`

export interface RcCliOptions {
  readonly paths?: HubPaths; readonly environment?: Record<string, string | undefined>; readonly stdout?: (line: string) => void; readonly stderr?: (line: string) => void
  readonly ask?: (question: string) => Promise<string | undefined>; readonly socketExists?: (path: string) => boolean
  readonly enrollLocal?: (input: { readonly socketPath: string; readonly hubId: string; readonly publicKeyPem: string }) => Promise<void>
  readonly signal?: AbortSignal; readonly onReady?: (info: RcStartedInfo) => void
}
export interface RcStartedInfo {
  readonly relayOrigin: string; readonly roomId: string; readonly hubPort: number
  readonly pairingUrl?: string; readonly pairingId?: string; readonly comparisonCode?: string; readonly stop: () => Promise<void>
}
interface ParsedRcArgs {
  readonly help: boolean; readonly relay?: string; readonly name?: string; readonly machine?: string
  readonly socket?: string; readonly port?: number; readonly noConfirm: boolean; readonly noPair: boolean; readonly rotate: boolean; readonly localRelay: boolean
}

const VALUED = new Set(['relay', 'name', 'machine', 'socket', 'port'])
const BOOLS = { 'no-confirm': 'noConfirm', 'no-pair': 'noPair', rotate: 'rotate', 'local-relay': 'localRelay' } as const
const errMsg = (e: unknown): string => (e instanceof Error ? e.message : String(e))

export function parseRcArgs(args: readonly string[]): ParsedRcArgs {
  const vals: Record<string, string> = {}, flags = { help: false, noConfirm: false, noPair: false, rotate: false, localRelay: false }
  let port: number | undefined
  for (let i = 0; i < args.length; i++) {
    const arg = args[i]!
    if (arg === '--help' || arg === '-h' || arg === 'help') { flags.help = true; continue }
    if (!arg.startsWith('--')) throw new Error(`Unexpected argument: ${arg}`)
    const flag = arg.slice(2)
    if (VALUED.has(flag)) {
      const v = args[++i]; if (v === undefined || v.startsWith('--')) throw new Error(`--${flag} requires a value`)
      if (flag === 'port') { const n = Number(v); if (!Number.isInteger(n) || n < 0 || n > 65535) throw new Error('--port must be an integer from 0 to 65535'); port = n }
      else vals[flag] = v
    } else if (flag in BOOLS) flags[BOOLS[flag as keyof typeof BOOLS]] = true
    else throw new Error(`Unknown option: --${flag}`)
  }
  return {
    ...flags, ...(vals.relay === undefined ? {} : { relay: vals.relay }), ...(vals.name === undefined ? {} : { name: vals.name }),
    ...(vals.machine === undefined ? {} : { machine: vals.machine }), ...(vals.socket === undefined ? {} : { socket: vals.socket }), ...(port === undefined ? {} : { port }),
  }
}

async function defaultEnrollLocal(input: { readonly socketPath: string; readonly hubId: string; readonly publicKeyPem: string }): Promise<void> {
  const client = new HubDaemonClient({ socketPath: input.socketPath, projectDir: process.cwd(), retryBaseMs: 60_000, requestTimeoutMs: 10_000 })
  try {
    await client.connect()
    const res = await client.call('hub.enroll', { hub_id: input.hubId, public_key_pem: input.publicKeyPem, all_projects: true, replace: true })
    if (res.ok !== true) throw new Error(typeof res.error === 'string' ? res.error : 'unknown error')
  } finally { client.close() }
}

async function askLine(question: string): Promise<string | undefined> {
  const prompt = createInterface({ input: process.stdin, output: process.stdout })
  try { return await prompt.question(question) } catch { return undefined } finally { prompt.close() }
}
function supervisorFromEnv(env: Record<string, string | undefined>): HubServiceSupervisorConfig {
  const profileName = env[SUPERVISOR_ENV.profile]?.trim(), model = env[SUPERVISOR_ENV.model]?.trim()
  if (!profileName || !model) return { kind: 'unconfigured' }
  try {
    const profile = new ProfileStore().get(profileName)
    if (!profile) return { kind: 'unconfigured', reason: `${SUPERVISOR_SETUP_HINT} Profile ${JSON.stringify(profileName)} not found.` }
    const client = createLlmClient(model, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url }, profileSessionOptions(profile))
    const turnIdleMs = idleMsFromEnvironment(env[SUPERVISOR_ENV.idleMs])
    return { kind: 'configured', model: createLlmModelPort(client, model), ...(turnIdleMs === undefined ? {} : { quotas: { turnIdleMs } }) }
  } catch { return { kind: 'unconfigured' } }
}
function emitPairing(
  admin: Awaited<ReturnType<typeof createHubIdentity>>['admin'], userId: string, creds: RelayCredentials,
  parsed: ParsedRcArgs, out: (line: string) => void, runningHub: boolean,
) {
  if (parsed.noPair) return undefined
  const c = admin.createPairing({ userId, label: 'Phone', confirm: !parsed.noConfirm, relay: { roomId: creds.roomId, roomKey: creds.roomKey } })
  if (!runningHub) out('\nScan this QR code (or open the link on your phone — works once, for 2 minutes):')
  out(`  ${c.url}`); if (c.qrTerminal !== null) out(c.qrTerminal)
  if (c.confirmRequired) { out(`Comparison code: ${c.comparisonCode}`); if (runningHub) out(`Confirm with: xerxes hub pair confirm ${c.pairingId} <code>`) }
  else if (!runningHub) out('Confirmation skipped (--no-confirm): the phone activates immediately upon opening the link.')
  return c
}

export async function runRcCli(args: readonly string[], options: RcCliOptions = {}): Promise<number> {
  const out = options.stdout ?? console.log, err = options.stderr ?? console.error
  let parsed: ParsedRcArgs
  try { parsed = parseRcArgs(args) } catch (e) { err(errMsg(e)); err(RC_HELP); return 1 }
  if (parsed.help) { out(RC_HELP); return 0 }

  const rawEnv = options.environment ?? process.env, paths = options.paths ?? hubPaths(rawEnv)
  const savedSettings = await loadHubSettings(paths), env = settingsEnvironment(rawEnv, savedSettings)
  let localRelay: LocalRelayServer | undefined, relayOrigin: string, creds: RelayCredentials
  try {
    if (parsed.localRelay) {
      localRelay = startLocalRelayServer({ hostname: '127.0.0.1', port: 0 })
      relayOrigin = localRelay.origin; out(`Local test relay listening on ${relayOrigin}`)
      creds = generateRelayCredentials(relayOrigin)
    } else {
      const candidate = parsed.relay ?? env.XERXES_RELAY_URL ?? env.XERXES_HUB_RELAY_ORIGIN ?? savedSettings.relayOrigin ?? (await loadRelayCredentials(paths))?.relayOrigin
      if (!candidate?.trim()) {
        err('No Cloudflare Worker relay URL configured.\n\nDeploy once: bun run --cwd xerxes build:mobile && cd relay && bunx wrangler deploy\nThen run: xerxes rc --relay https://xerxes-rc.<your-subdomain>.workers.dev')
        return 1
      }
      relayOrigin = normalizeRelayOrigin(candidate)
      const runningHub = await getHubStatus({ paths }).catch(() => null)
      if (runningHub !== null) {
        if ((env.XERXES_HUB_RELAY_ORIGIN?.trim() || savedSettings.relayOrigin) !== relayOrigin) {
          err(`A Xerxes Hub service is already running on this machine (pid ${runningHub.pid}).\nTo attach this E2EE relay: xerxes hub relay enable ${relayOrigin} && xerxes hub restart && xerxes hub pair --relay`)
          return 1
        }
        const [credsEx, signerEx] = await Promise.all([loadOrCreateRelayCredentials(paths, relayOrigin), loadOrCreateHubSigner({ paths })])
        const idEx = await createHubIdentity({ paths, signerFingerprint: signerEx.fingerprint, publicOrigin: relayOrigin, revocationPollMs: 0 })
        try {
          const exOwner = idEx.admin.ownerUserId()
          if (exOwner === undefined) { err('The running Hub has no owner yet. Run `xerxes hub owner init --name <name>` first.'); return 1 }
          out(`Using running Xerxes Hub (pid ${runningHub.pid}) · E2EE relay ${relayOrigin} (room ${credsEx.roomId})`)
          emitPairing(idEx.admin, exOwner, credsEx, parsed, out, true)
        } finally { idEx.close() }
        return 0
      }
      creds = await loadOrCreateRelayCredentials(paths, relayOrigin, { rotate: parsed.rotate })
    }
  } catch (e) { await localRelay?.stop().catch(() => undefined); err(errMsg(e)); return 1 }

  const signer = await loadOrCreateHubSigner({ paths }), rawSocket = parsed.socket ?? daemonPaths(process.cwd(), env).socketPath
  const localSocket = isNamedPipePath(rawSocket) ? rawSocket : resolve(rawSocket), machineLabel = parsed.machine?.trim() || hostname().split('.')[0] || 'This machine'
  await new WorkspaceRegistry(paths.workspacesPath).upsertMachine({ label: machineLabel, socketPath: localSocket })
  if ((options.socketExists ?? existsSync)(localSocket)) {
    try { await (options.enrollLocal ?? defaultEnrollLocal)({ socketPath: localSocket, hubId: signer.hubId, publicKeyPem: signer.publicKeyPem }) }
    catch (e) { err(`Note: could not enroll Hub key on ${localSocket} (${errMsg(e)}). Sessions will be read-only until enrolled.`) }
  } else err(`Note: no local Xerxes daemon is listening at ${localSocket} yet. Start Xerxes (Desktop or \`xerxes daemon\`) and projects will appear automatically.`)

  const identity = await createHubIdentity({ paths, signerFingerprint: signer.fingerprint, publicOrigin: relayOrigin })
  let ownerId = identity.admin.ownerUserId()
  if (ownerId === undefined) {
    const ownerName = parsed.name?.trim() || env.USER?.trim() || userInfo().username || 'Owner'
    ownerId = identity.admin.bootstrapOwner({ name: ownerName }).userId; out(`Created local owner "${ownerName}".`)
  }

  let service: HubService | undefined
  const teardown = async (): Promise<void> => { await service?.stop().catch(() => undefined); identity.close(); await localRelay?.stop().catch(() => undefined) }
  try {
    service = createHubService({
      paths, signer, identity, supervisor: supervisorFromEnv(env),
      exposure: { host: '127.0.0.1', port: parsed.port ?? 0, ...(relayOrigin.startsWith('https://') ? { publicOrigins: [relayOrigin] } : {}) },
      relay: { relayOrigin: creds.relayOrigin, roomId: creds.roomId, hostSecret: creds.hostSecret, roomKey: creds.roomKey },
      sendPush: (uid, msg) => identity.admin.sendPush(uid, msg), isHubOwner: uid => identity.admin.ownerUserId() === uid,
      onError: (e, ctx) => err(`RC ${ctx}: ${errMsg(e)}`),
    })
    const info = await service.start(); await service.relayConnector?.waitReady(15_000)
    out(`Xerxes Remote Control (E2EE) is live via ${relayOrigin}`)
    out(`Room: ${creds.roomId} · Machine: ${machineLabel} · Encryption: ECDH P-256 + AES-256-GCM`)
    const created = emitPairing(identity.admin, ownerId, creds, parsed, out, false)

    let stopping = false
    const stop = async (): Promise<void> => { if (!stopping) { stopping = true; await teardown() } }
    const done = new Promise<void>(resolveDone => {
      const finish = (): void => { void stop().finally(resolveDone) }
      if (options.signal) { if (options.signal.aborted) finish(); else options.signal.addEventListener('abort', finish, { once: true }); return }
      const onSig = (): void => { process.off('SIGINT', onSig); process.off('SIGTERM', onSig); out('\nStopping Remote Control...'); finish() }
      process.on('SIGINT', onSig); process.on('SIGTERM', onSig)
    })

    options.onReady?.({
      relayOrigin, roomId: creds.roomId, hubPort: info.port, stop,
      ...(created ? { pairingUrl: created.url, pairingId: created.pairingId, comparisonCode: created.comparisonCode } : {}),
    })
    const ask = options.ask ?? (process.stdin.isTTY && options.signal === undefined ? askLine : undefined)
    if (created?.confirmRequired && ask) {
      let confirmed = false
      for (let i = 0; i < 5 && !confirmed && !stopping; i++) {
        const answer = (await ask('Type the 6-digit code shown on the phone (Enter to skip): '))?.trim()
        if (!answer) break
        try { out(`Paired! Device ${identity.admin.confirmPairing(created.pairingId, answer).deviceId} is active. Tip: Share -> Add to Home Screen.`); confirmed = true }
        catch (e) { err(errMsg(e)) }
      }
      if (!confirmed && !stopping) out(`Confirm later from another terminal: xerxes hub pair confirm ${created.pairingId} <code>`)
    }
    if (options.signal === undefined) out('Press Ctrl+C to stop Remote Control.')
    await done; return 0
  } catch (e) { await teardown(); err(errMsg(e)); return 1 }
}
