// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * `xerxes rc` — Zero-server, zero-Tailscale Remote Control over an end-to-end
 * encrypted Cloudflare Worker relay.
 *
 * One command on your machine:
 *   1. Ensures a local Hub owner exists.
 *   2. Registers this machine's local daemon (`discover: true`) and enrolls the
 *      Hub signing key on it (`hub.enroll { all_projects: true }`).
 *   3. Starts the local loopback Hub (`127.0.0.1:<port>`) + outbound E2EE
 *      `HubRelayConnector` to your Cloudflare Worker relay.
 *   4. Prints a compact E2EE QR code (`https://<relay>/pair#r1.<room>.<key>.<id>.<code>`)
 *      and optional interactive 6-digit confirmation prompt.
 */

import { existsSync } from 'node:fs'
import { hostname, userInfo } from 'node:os'
import { resolve } from 'node:path'
import { createInterface } from 'node:readline/promises'

import { normalizeRelayOrigin } from '../client/relayProtocol.js'
import { isNamedPipePath } from '../core/hostPlatform.js'
import { daemonPaths } from '../daemon/paths.js'
import { ProfileStore } from '../bridge/profiles.js'
import { profileSessionOptions } from '../auth/profileSessionOptions.js'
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

Start Remote Control for this machine over a zero-knowledge E2EE Cloudflare Worker relay
(no VPS, no SSH server, no Tailscale required).

Options:
  --relay <https://...>   Cloudflare Worker relay origin (saved for future runs;
                          also read from XERXES_RELAY_URL / XERXES_HUB_RELAY_ORIGIN)
  --name <owner>          Owner display name on first run (default: OS username)
  --machine <label>       Label for this machine (default: hostname)
  --socket <path>         Local daemon socket (default: global Xerxes daemon socket)
  --port <n>              Local loopback Hub port (default: ephemeral)
  --no-confirm            Activate newly scanned phones without typing the 6-digit code
  --no-pair               Start the relay link without generating a new pairing QR
  --rotate                Generate a new room id and E2EE key (disconnects old phones)
  --local-relay           Start an embedded local test relay on 127.0.0.1 (local dev)
  --help                  Show this help

First time deploying your own free Cloudflare Worker relay (takes ~30 seconds, no domain needed):
  bun run --cwd xerxes build:mobile
  cd relay && bunx wrangler deploy
Then pass the printed *.workers.dev URL once:
  xerxes rc --relay https://xerxes-rc.<you>.workers.dev
`

export interface RcCliOptions {
  readonly paths?: HubPaths
  readonly environment?: Record<string, string | undefined>
  readonly stdout?: (line: string) => void
  readonly stderr?: (line: string) => void
  readonly ask?: (question: string) => Promise<string | undefined>
  readonly socketExists?: (path: string) => boolean
  readonly enrollLocal?: (input: { readonly socketPath: string; readonly hubId: string; readonly publicKeyPem: string }) => Promise<void>
  readonly signal?: AbortSignal
  /** When true, prints ready/pairing output and resolves once started (used by tests). */
  readonly onReady?: (info: RcStartedInfo) => void
}

export interface RcStartedInfo {
  readonly relayOrigin: string
  readonly roomId: string
  readonly hubPort: number
  readonly pairingUrl?: string
  readonly pairingId?: string
  readonly comparisonCode?: string
  readonly stop: () => Promise<void>
}

interface ParsedRcArgs {
  readonly help: boolean
  readonly relay?: string
  readonly name?: string
  readonly machine?: string
  readonly socket?: string
  readonly port?: number
  readonly noConfirm: boolean
  readonly noPair: boolean
  readonly rotate: boolean
  readonly localRelay: boolean
}

const VALUED_FLAGS = new Set(['relay', 'name', 'machine', 'socket', 'port'])

export function parseRcArgs(args: readonly string[]): ParsedRcArgs {
  let help = false
  let relay: string | undefined
  let name: string | undefined
  let machine: string | undefined
  let socket: string | undefined
  let port: number | undefined
  let noConfirm = false
  let noPair = false
  let rotate = false
  let localRelay = false

  for (let index = 0; index < args.length; index += 1) {
    const arg = args[index]!
    if (arg === '--help' || arg === '-h' || arg === 'help') { help = true; continue }
    if (!arg.startsWith('--')) throw new Error(`Unexpected argument: ${arg}`)
    const flag = arg.slice(2)
    if (VALUED_FLAGS.has(flag)) {
      const value = args[index + 1]
      if (value === undefined || value.startsWith('--')) throw new Error(`--${flag} requires a value`)
      index += 1
      if (flag === 'relay') relay = value
      else if (flag === 'name') name = value
      else if (flag === 'machine') machine = value
      else if (flag === 'socket') socket = value
      else if (flag === 'port') {
        const parsed = Number(value)
        if (!Number.isInteger(parsed) || parsed < 0 || parsed > 65535) throw new Error('--port must be an integer from 0 to 65535')
        port = parsed
      }
    } else if (flag === 'no-confirm') noConfirm = true
    else if (flag === 'no-pair') noPair = true
    else if (flag === 'rotate') rotate = true
    else if (flag === 'local-relay') localRelay = true
    else throw new Error(`Unknown option: --${flag}`)
  }

  return {
    help,
    ...(relay === undefined ? {} : { relay }),
    ...(name === undefined ? {} : { name }),
    ...(machine === undefined ? {} : { machine }),
    ...(socket === undefined ? {} : { socket }),
    ...(port === undefined ? {} : { port }),
    noConfirm,
    noPair,
    rotate,
    localRelay,
  }
}

async function defaultEnrollLocal(input: { readonly socketPath: string; readonly hubId: string; readonly publicKeyPem: string }): Promise<void> {
  const client = new HubDaemonClient({ socketPath: input.socketPath, projectDir: process.cwd(), retryBaseMs: 60_000, requestTimeoutMs: 10_000 })
  try {
    await client.connect()
    const result = await client.call('hub.enroll', { hub_id: input.hubId, public_key_pem: input.publicKeyPem, all_projects: true, replace: true })
    if (result.ok !== true) throw new Error(typeof result.error === 'string' ? result.error : 'unknown error')
  } finally {
    client.close()
  }
}

async function askLine(question: string): Promise<string | undefined> {
  const prompt = createInterface({ input: process.stdin, output: process.stdout })
  try { return await prompt.question(question) } catch { return undefined } finally { prompt.close() }
}

function supervisorFromEnv(environment: Record<string, string | undefined>): HubServiceSupervisorConfig {
  const profileName = environment[SUPERVISOR_ENV.profile]?.trim()
  const model = environment[SUPERVISOR_ENV.model]?.trim()
  if (!profileName || !model) return { kind: 'unconfigured' }
  try {
    const profile = new ProfileStore().get(profileName)
    if (!profile) return { kind: 'unconfigured', reason: `${SUPERVISOR_SETUP_HINT} Profile ${JSON.stringify(profileName)} not found.` }
    const client = createLlmClient(model, { provider: profile.provider, api_key: profile.api_key, base_url: profile.base_url }, profileSessionOptions(profile))
    const turnIdleMs = idleMsFromEnvironment(environment[SUPERVISOR_ENV.idleMs])
    return { kind: 'configured', model: createLlmModelPort(client, model), ...(turnIdleMs === undefined ? {} : { quotas: { turnIdleMs } }) }
  } catch {
    return { kind: 'unconfigured' }
  }
}

export async function runRcCli(args: readonly string[], options: RcCliOptions = {}): Promise<number> {
  const out = options.stdout ?? console.log
  const err = options.stderr ?? console.error
  let parsed: ParsedRcArgs
  try {
    parsed = parseRcArgs(args)
  } catch (error) {
    err(error instanceof Error ? error.message : String(error))
    err(RC_HELP)
    return 1
  }
  if (parsed.help) {
    out(RC_HELP)
    return 0
  }

  const rawEnv = options.environment ?? process.env
  const paths = options.paths ?? hubPaths(rawEnv)
  const savedSettings = await loadHubSettings(paths)
  const environment = settingsEnvironment(rawEnv, savedSettings)

  let localRelay: LocalRelayServer | undefined
  let relayOrigin: string
  try {
    if (parsed.localRelay) {
      localRelay = startLocalRelayServer({ hostname: '127.0.0.1', port: 0 })
      relayOrigin = localRelay.origin
      out(`Local test relay listening on ${relayOrigin}`)
    } else {
      const savedCreds = await loadRelayCredentials(paths)
      const candidate = parsed.relay ?? environment.XERXES_RELAY_URL ?? environment.XERXES_HUB_RELAY_ORIGIN ?? savedSettings.relayOrigin ?? savedCreds?.relayOrigin
      if (!candidate || candidate.trim() === '') {
        err('No Cloudflare Worker relay URL configured.')
        err('')
        err('Deploy your free Cloudflare Worker relay once (no custom domain needed):')
        err('  bun run --cwd xerxes build:mobile')
        err('  cd relay && bunx wrangler deploy')
        err('')
        err('Then run:')
        err('  xerxes rc --relay https://xerxes-rc.<your-subdomain>.workers.dev')
        return 1
      }
      relayOrigin = normalizeRelayOrigin(candidate)
      // Guard against spawning a conflicting second Hub if `xerxes hub` is already running.
      const runningHub = await getHubStatus({ paths }).catch(() => null)
      if (runningHub !== null) {
        const runningRelayOrigin = environment.XERXES_HUB_RELAY_ORIGIN?.trim() || savedSettings.relayOrigin
        if (runningRelayOrigin !== relayOrigin) {
          err(`A Xerxes Hub service is already running on this machine (pid ${runningHub.pid}).`)
          err(`To attach this E2EE relay to the running Hub without stopping Tailscale, run:`)
          err(`  xerxes hub relay enable ${relayOrigin} && xerxes hub restart && xerxes hub pair --relay`)
          return 1
        }
        // Running Hub already owns this relay room: issue a fresh E2EE pairing link directly.
        const credsExisting = await loadOrCreateRelayCredentials(paths, relayOrigin)
        const signerExisting = await loadOrCreateHubSigner({ paths })
        const identityExisting = await createHubIdentity({
          paths,
          signerFingerprint: signerExisting.fingerprint,
          publicOrigin: relayOrigin,
          revocationPollMs: 0,
        })
        try {
          const existingOwnerId = identityExisting.admin.ownerUserId()
          if (existingOwnerId === undefined) {
            err('The running Hub has no owner yet. Run `xerxes hub owner init --name <name>` first.')
            return 1
          }
          out(`Using running Xerxes Hub (pid ${runningHub.pid}) · E2EE relay ${relayOrigin} (room ${credsExisting.roomId})`)
          if (!parsed.noPair) {
            const created = identityExisting.admin.createPairing({
              userId: existingOwnerId,
              label: 'Phone',
              confirm: !parsed.noConfirm,
              relay: { roomId: credsExisting.roomId, roomKey: credsExisting.roomKey },
            })
            out(`  ${created.url}`)
            if (created.qrTerminal !== null) out(created.qrTerminal)
            if (created.confirmRequired) {
              out(`Comparison code: ${created.comparisonCode}`)
              out(`Confirm with: xerxes hub pair confirm ${created.pairingId} <code>`)
            }
          }
        } finally {
          identityExisting.close()
        }
        return 0
      }
    }
  } catch (error) {
    await localRelay?.stop().catch(() => undefined)
    err(error instanceof Error ? error.message : String(error))
    return 1
  }

  let creds: RelayCredentials
  try {
    // `--local-relay` uses ephemeral in-memory room credentials so it never
    // overwrites saved production credentials in `<XERXES_HOME>/hub/relay.json`.
    creds = parsed.localRelay
      ? generateRelayCredentials(relayOrigin)
      : await loadOrCreateRelayCredentials(paths, relayOrigin, { rotate: parsed.rotate })
  } catch (error) {
    await localRelay?.stop().catch(() => undefined)
    err(error instanceof Error ? error.message : String(error))
    return 1
  }

  const signer = await loadOrCreateHubSigner({ paths })
  const rawSocket = parsed.socket ?? daemonPaths(process.cwd(), environment).socketPath
  const localSocket = isNamedPipePath(rawSocket) ? rawSocket : resolve(rawSocket)
  const machineLabel = parsed.machine?.trim() || hostname().split('.')[0] || 'This machine'
  const socketExists = options.socketExists ?? existsSync
  const enrollLocal = options.enrollLocal ?? defaultEnrollLocal

  // Register this machine as a local discovering machine so every local daemon session appears.
  const registry = new WorkspaceRegistry(paths.workspacesPath)
  await registry.upsertMachine({ label: machineLabel, socketPath: localSocket })

  if (socketExists(localSocket)) {
    try {
      await enrollLocal({ socketPath: localSocket, hubId: signer.hubId, publicKeyPem: signer.publicKeyPem })
    } catch (error) {
      err(`Note: could not enroll Hub key on ${localSocket} (${error instanceof Error ? error.message : String(error)}). Sessions will be read-only until enrolled.`)
    }
  } else {
    err(`Note: no local Xerxes daemon is listening at ${localSocket} yet. Start Xerxes (Desktop or \`xerxes daemon\`) and projects will appear automatically.`)
  }

  const identity = await createHubIdentity({
    paths,
    signerFingerprint: signer.fingerprint,
    publicOrigin: relayOrigin,
  })

  let ownerId = identity.admin.ownerUserId()
  if (ownerId === undefined) {
    const ownerName = parsed.name?.trim() || environment.USER?.trim() || userInfo().username || 'Owner'
    ownerId = identity.admin.bootstrapOwner({ name: ownerName }).userId
    out(`Created local owner "${ownerName}".`)
  }

  const publicOrigins = relayOrigin.startsWith('https://') ? [relayOrigin] : []
  let service: HubService | undefined
  try {
    service = createHubService({
      paths,
      signer,
      identity,
      exposure: { host: '127.0.0.1', port: parsed.port ?? 0, ...(publicOrigins.length > 0 ? { publicOrigins } : {}) },
      relay: {
        relayOrigin: creds.relayOrigin,
        roomId: creds.roomId,
        hostSecret: creds.hostSecret,
        roomKey: creds.roomKey,
      },
      supervisor: supervisorFromEnv(environment),
      sendPush: (userId, message) => identity.admin.sendPush(userId, message),
      isHubOwner: userId => identity.admin.ownerUserId() === userId,
      onError: (error, context) => err(`RC ${context}: ${error instanceof Error ? error.message : String(error)}`),
    })
    const info = await service.start()
    await service.relayConnector?.waitReady(15_000)

    out(`Xerxes Remote Control (E2EE) is live via ${relayOrigin}`)
    out(`Room: ${creds.roomId} · Machine: ${machineLabel} · Encryption: ECDH P-256 + AES-256-GCM`)

    let pairingUrl: string | undefined
    let pairingId: string | undefined
    let comparisonCode: string | undefined
    let confirmRequired = false

    if (!parsed.noPair) {
      const created = identity.admin.createPairing({
        userId: ownerId,
        label: 'Phone',
        confirm: !parsed.noConfirm,
        relay: { roomId: creds.roomId, roomKey: creds.roomKey },
      })
      pairingUrl = created.url
      pairingId = created.pairingId
      comparisonCode = created.comparisonCode
      confirmRequired = created.confirmRequired
      out('')
      out('Scan this QR code (or open the link on your phone — works once, for 2 minutes):')
      out(`  ${created.url}`)
      if (created.qrTerminal !== null) out(created.qrTerminal)
      if (created.confirmRequired) {
        out(`Comparison code: ${created.comparisonCode}`)
      } else {
        out('Confirmation skipped (--no-confirm): the phone activates immediately upon opening the link.')
      }
    }

    let stopping = false
    const stop = async (): Promise<void> => {
      if (stopping) return
      stopping = true
      await service?.stop().catch(() => undefined)
      identity.close()
      await localRelay?.stop().catch(() => undefined)
    }

    const done = new Promise<void>(resolveDone => {
      const finish = (): void => {
        void stop().finally(resolveDone)
      }
      if (options.signal !== undefined) {
        if (options.signal.aborted) { finish(); return }
        options.signal.addEventListener('abort', finish, { once: true })
        return
      }
      const onSig = (): void => {
        process.off('SIGINT', onSig)
        process.off('SIGTERM', onSig)
        out('\nStopping Remote Control...')
        finish()
      }
      process.on('SIGINT', onSig)
      process.on('SIGTERM', onSig)
    })

    options.onReady?.({
      relayOrigin,
      roomId: creds.roomId,
      hubPort: info.port,
      ...(pairingUrl === undefined ? {} : { pairingUrl }),
      ...(pairingId === undefined ? {} : { pairingId }),
      ...(comparisonCode === undefined ? {} : { comparisonCode }),
      stop,
    })

    const ask = options.ask ?? (process.stdin.isTTY && options.signal === undefined ? askLine : undefined)
    if (confirmRequired && pairingId !== undefined && comparisonCode !== undefined && ask !== undefined) {
      let confirmed = false
      for (let attempt = 0; attempt < 5 && !confirmed && !stopping; attempt += 1) {
        const answer = (await ask('Type the 6-digit code shown on the phone (Enter to skip): '))?.trim()
        if (!answer) break
        try {
          const result = identity.admin.confirmPairing(pairingId, answer)
          out(`Paired! Device ${result.deviceId} is active. Tip: Share -> Add to Home Screen.`)
          confirmed = true
        } catch (error) {
          err(error instanceof Error ? error.message : String(error))
        }
      }
      if (!confirmed && !stopping) {
        out(`Confirm later from another terminal: xerxes hub pair confirm ${pairingId} <code>`)
      }
    }

    if (options.signal === undefined) {
      out('Press Ctrl+C to stop Remote Control.')
    }
    await done
    return 0
  } catch (error) {
    await service?.stop().catch(() => undefined)
    identity.close()
    await localRelay?.stop().catch(() => undefined)
    err(error instanceof Error ? error.message : String(error))
    return 1
  }
}
