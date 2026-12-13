// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync } from 'node:fs'
import { chmod, mkdir, readFile, rename, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { normalizeRelayOrigin } from '../client/relayProtocol.js'
import { firstLine } from './commandRunner.js'
import { DEFAULT_HUB_PORT } from './exposure.js'
import { createHubIdentity } from './identity/index.js'
import type { HubPaths } from './paths.js'
import { isRecord } from './protocol.js'
import { loadOrCreateRelayCredentials, type RelayCredentials } from './relayState.js'
import { installUserService, type UserServiceContext, type UserServiceSpec } from './serviceUnits.js'
import { loadHubSettings, saveHubSettings } from './settings.js'
import { loadOrCreateHubSigner } from './signer.js'

export class HubSetupError extends Error {
  constructor(message: string) { super(message); this.name = 'HubSetupError' }
}

export interface HubSetupDeps extends UserServiceContext {
  readonly tailscale: string
  readonly fetchHealth: (port: number) => Promise<boolean>
  readonly ask?: (question: string) => Promise<string | undefined>
  readonly out: (line: string) => void
  readonly err: (line: string) => void
}
export interface HubSetupOptions {
  readonly paths: HubPaths
  readonly environment: Record<string, string | undefined>
  readonly executable: string
  readonly scriptPath: string
  readonly ownerName?: string
  readonly port?: number
  readonly service?: boolean
  readonly pair?: boolean
  readonly serveWaitMs?: number
  readonly healthWaitMs?: number
  readonly relayOrigin?: string
  readonly tailscale?: boolean
}
export interface HubSetupResult {
  readonly origin: string
  readonly relayOrigin?: string
  readonly port: number
  readonly ownerId: string
  readonly servicePath?: string
  readonly pairingId?: string
  readonly relayPairingId?: string
}

export const HUB_SERVICE_NAME = 'xerxes-hub'
export const HUB_SERVICE_LABEL = 'dev.xerxes.hub'
const LOGIN_LINK = /https:\/\/login\.tailscale\.com\/\S+/

export function resolveTailscaleCli(platform: NodeJS.Platform, which: (name: string) => string | null = name => Bun.which(name)): string {
  const onPath = which('tailscale')
  if (onPath) return onPath
  const bundled = '/Applications/Tailscale.app/Contents/MacOS/Tailscale'
  return platform === 'darwin' && existsSync(bundled) ? bundled : 'tailscale'
}

export function parseTailscaleStatus(stdout: string): { readonly backendState: string; readonly dnsName?: string } {
  let row: unknown
  try { row = JSON.parse(stdout) } catch { throw new HubSetupError('`tailscale status --json` did not return JSON. Check that tailscaled is running.') }
  if (!isRecord(row)) throw new HubSetupError('`tailscale status --json` returned an unexpected value.')
  const backendState = typeof row.BackendState === 'string' ? row.BackendState : 'Unknown'
  const self = isRecord(row.Self) ? row.Self : {}
  const dnsName = typeof self.DNSName === 'string' ? self.DNSName.trim().replace(/\.$/, '') : ''
  return { backendState, ...(dnsName ? { dnsName } : {}) }
}

function envPort(environment: Record<string, string | undefined>): number | undefined {
  const text = environment.XERXES_HUB_PORT?.trim()
  if (!text) return undefined
  const port = Number(text)
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new HubSetupError('XERXES_HUB_PORT must be an integer from 1 to 65535')
  return port
}

async function tailscaleOrigin(deps: HubSetupDeps): Promise<string> {
  if ((await deps.run([deps.tailscale, 'version'], { timeoutMs: 10_000 })).code !== 0) {
    throw new HubSetupError(`Tailscale is not installed (or not on PATH). ${deps.platform === 'darwin'
      ? 'Install the Tailscale app from https://tailscale.com/download/mac and sign in'
      : 'Install it with `curl -fsSL https://tailscale.com/install.sh | sh`'}, then run \`xerxes hub setup\` again.`)
  }
  const status = await deps.run([deps.tailscale, 'status', '--json'], { timeoutMs: 15_000 })
  if (!status.stdout.trim()) throw new HubSetupError(`Could not read Tailscale status: ${firstLine(status.stderr)}. Check that the Tailscale service is running.`)
  const self = parseTailscaleStatus(status.stdout)
  if (self.backendState !== 'Running') {
    throw new HubSetupError(`This machine is not connected to Tailscale (state: ${self.backendState}). Run \`${deps.platform === 'linux' ? 'sudo tailscale up' : 'tailscale up (or sign in from the Tailscale app)'}\`, open the link it prints, then run \`xerxes hub setup\` again.`)
  }
  if (!self.dnsName) throw new HubSetupError('MagicDNS is off, so this machine has no tailnet name. Turn it on at https://login.tailscale.com/admin/dns, then run setup again.')
  return `https://${self.dnsName}`
}

async function ensureServe(port: number, waitMs: number, deps: HubSetupDeps): Promise<void> {
  const target = `http://127.0.0.1:${port}`, deadline = Date.now() + waitMs, shown = new Set<string>()
  for (;;) {
    const result = await deps.run([deps.tailscale, 'serve', '--bg', '--https=443', target], { timeoutMs: 20_000 })
    const text = `${result.stdout}\n${result.stderr}`
    if (result.code === 0 && !result.timedOut && !/not enabled/i.test(text)) return
    if (/access denied|permission denied|must be root|requires root/i.test(text)) {
      throw new HubSetupError(`Tailscale refused to change Serve for this user. Run once \`sudo tailscale set --operator=${deps.user ?? '$USER'}\`, then run \`xerxes hub setup\` again.`)
    }
    const link = LOGIN_LINK.exec(text)?.[0]
    if (link === undefined) throw new HubSetupError(`tailscale serve failed: ${firstLine(text)}`)
    if (!shown.has(link)) {
      shown.add(link)
      deps.out(`    Tailscale needs one approval in your browser (signed in to the same account). Open:\n      ${link}\n    Waiting for it...`)
    }
    if (Date.now() >= deadline) throw new HubSetupError(`Tailscale Serve is still not enabled. Open ${link}, approve it, then run \`xerxes hub setup\` again.`)
    await deps.sleep(5000)
  }
}

async function waitHealthy(port: number, waitMs: number, deps: HubSetupDeps): Promise<boolean> {
  const deadline = Date.now() + waitMs
  for (;;) {
    if (await deps.fetchHealth(port)) return true
    if (Date.now() >= deadline) return false
    await deps.sleep(500)
  }
}

export function launcherScript(executable: string, scriptPath: string): string {
  const q = (v: string): string => `'${v.replaceAll("'", `'\\''`)}'`
  return `#!/bin/sh\n# Written by \`xerxes hub setup\`; rewritten when the install moves.\nexec ${q(executable)} ${q(scriptPath)} "$@"\n`
}

export async function ensureLauncher(home: string, executable: string, scriptPath: string): Promise<string> {
  const directory = join(home, '.xerxes', 'bin'), path = join(directory, 'xerxes'), content = launcherScript(executable, scriptPath)
  const current = await readFile(path, 'utf8').catch(() => undefined)
  await mkdir(directory, { recursive: true })
  if (current !== content) {
    const tmp = `${path}.${process.pid}.tmp`
    await writeFile(tmp, content, { mode: 0o755 }); await chmod(tmp, 0o755); await rename(tmp, path)
  } else await chmod(path, 0o755)
  return path
}

export function hubServiceSpec(options: Pick<HubSetupOptions, 'paths' | 'environment' | 'executable' | 'scriptPath'>): UserServiceSpec {
  const environment: Record<string, string> = {}
  for (const key of ['PATH', 'XERXES_HOME'] as const) { const v = options.environment[key]?.trim(); if (v) environment[key] = v }
  return { name: HUB_SERVICE_NAME, label: HUB_SERVICE_LABEL, description: 'Xerxes Hub', argv: [options.executable, options.scriptPath, 'hub', 'run'], environment, logPath: join(options.paths.logsDir, 'hub-service.log') }
}

export async function runHubSetup(options: HubSetupOptions, deps: HubSetupDeps): Promise<HubSetupResult> {
  const { out } = deps, saved = await loadHubSettings(options.paths)
  const port = options.port ?? envPort(options.environment) ?? saved.port ?? DEFAULT_HUB_PORT
  const useRelay = options.relayOrigin !== undefined, useTailscale = options.tailscale ?? !useRelay
  if (!useTailscale && !useRelay) throw new HubSetupError('At least one transport (Tailscale or --relay) must be enabled.')

  let tailscaleUrl: string | undefined
  if (useTailscale) {
    out('1/5 Tailscale')
    tailscaleUrl = await tailscaleOrigin(deps)
    out(`    This machine is ${tailscaleUrl.slice('https://'.length)} on your tailnet.`)
    out('2/5 HTTPS address')
    await ensureServe(port, options.serveWaitMs ?? 10 * 60_000, deps)
    out(`    ${tailscaleUrl} forwards to the Hub on 127.0.0.1:${port}. It is reachable only inside your tailnet.`)
  }
  let relayCreds: RelayCredentials | undefined
  if (useRelay) {
    let normalizedRelay: string
    try { normalizedRelay = normalizeRelayOrigin(options.relayOrigin!) } catch (error) { throw new HubSetupError(error instanceof Error ? error.message : String(error)) }
    if (!useTailscale) { out('1/5 E2EE Cloudflare Worker relay'); out(`    Using ${normalizedRelay} (no Tailscale required).`); out('2/5 Room & E2EE key') }
    else out('    Also enabling E2EE Cloudflare Worker relay (dual mode).')
    relayCreds = await loadOrCreateRelayCredentials(options.paths, normalizedRelay)
    out(`    Relay room ${relayCreds.roomId} ready at ${relayCreds.relayOrigin}.`)
  }
  await saveHubSettings(options.paths, {
    ...saved, host: '127.0.0.1', port,
    ...(tailscaleUrl === undefined ? {} : { publicOrigin: tailscaleUrl }),
    ...(relayCreds === undefined ? {} : { relayOrigin: relayCreds.relayOrigin }),
  })
  const primaryOrigin = tailscaleUrl ?? relayCreds!.relayOrigin
  const extraOrigins = tailscaleUrl !== undefined && relayCreds !== undefined && relayCreds.relayOrigin !== tailscaleUrl ? [relayCreds.relayOrigin] : []

  out('3/5 Owner')
  const signer = await loadOrCreateHubSigner({ paths: options.paths })
  const identity = await createHubIdentity({
    paths: options.paths, signerFingerprint: signer.fingerprint, publicOrigin: primaryOrigin,
    ...(extraOrigins.length > 0 ? { extraOrigins } : {}), revocationPollMs: 0,
  })
  try {
    let ownerId = identity.admin.ownerUserId()
    if (ownerId === undefined) {
      const name = options.ownerName?.trim() || options.environment.USER?.trim() || 'Owner'
      ownerId = identity.admin.bootstrapOwner({ name }).userId
      out(`    Created the owner "${name}".`)
    } else out('    The owner already exists.')

    out('4/5 Background service')
    out(`    Launcher: ${await ensureLauncher(deps.home, options.executable, options.scriptPath)}`)
    const spec = hubServiceSpec(options)
    let servicePath: string | undefined, healthy = false
    if (options.service === false) out(`    Skipped. Run the Hub yourself: ${spec.argv.join(' ')}`)
    else {
      const installed = await installUserService(spec, deps)
      servicePath = installed.path
      for (const note of installed.notes) out(`    Note: ${note}`)
      healthy = await waitHealthy(port, options.healthWaitMs ?? 30_000, deps)
      out(healthy
        ? `    The Hub runs as a background service (${installed.path}) and starts on login or boot.`
        : `    The service is installed (${installed.path}) but the Hub did not answer on 127.0.0.1:${port}. See ${spec.logPath}.`)
    }

    out('5/5 Phone')
    const baseResult = { origin: primaryOrigin, ...(relayCreds === undefined ? {} : { relayOrigin: relayCreds.relayOrigin }), port, ownerId, ...(servicePath === undefined ? {} : { servicePath }) }
    if (options.pair === false) { out('    Skipped. Pair a phone later with `xerxes hub pair` (or `xerxes hub pair --relay`).'); return baseResult }
    if (!healthy) out('    The Hub is not answering yet; the link below works once it is running.')

    const primaryIsRelay = tailscaleUrl === undefined && relayCreds !== undefined
    const created = identity.admin.createPairing({
      userId: ownerId, label: 'Phone',
      ...(tailscaleUrl === undefined && relayCreds !== undefined ? { relay: { roomId: relayCreds.roomId, roomKey: relayCreds.roomKey } } : {}),
    })
    out(primaryIsRelay
      ? '    On the phone (no Tailscale needed — E2EE via Cloudflare relay), open this link in Safari or Chrome. It works once, for 2 minutes:'
      : '    On the phone (with Tailscale connected), open this link in Safari or Chrome. It works once, for 2 minutes:')
    out(`      ${created.url}`)
    if (created.qrTerminal !== null) out(created.qrTerminal)
    out(`    The phone will show a 6-digit code. It must be ${created.comparisonCode}.`)

    let relayPairingId: string | undefined
    if (tailscaleUrl !== undefined && relayCreds !== undefined) {
      const relayIdentity = await createHubIdentity({ paths: options.paths, signerFingerprint: signer.fingerprint, publicOrigin: relayCreds.relayOrigin, revocationPollMs: 0 })
      try {
        const relayPair = relayIdentity.admin.createPairing({ userId: ownerId, label: 'Phone (Relay)', relay: { roomId: relayCreds.roomId, roomKey: relayCreds.roomKey } })
        relayPairingId = relayPair.pairingId
        out('    Or pair without Tailscale (E2EE Cloudflare relay, works once for 2 minutes):')
        out(`      ${relayPair.url}`)
        if (relayPair.qrTerminal !== null) out(relayPair.qrTerminal)
        out(`    Relay comparison code: ${relayPair.comparisonCode} (confirm with \`xerxes hub pair confirm ${relayPair.pairingId} <code>\`)`)
      } finally { relayIdentity.close() }
    }
    let confirmed = false
    if (created.confirmRequired && deps.ask !== undefined) {
      for (let attempt = 0; attempt < 5 && !confirmed; attempt += 1) {
        const answer = (await deps.ask('    Type the code the phone shows (Enter to skip): '))?.trim()
        if (!answer) break
        try {
          const result = identity.admin.confirmPairing(created.pairingId, answer)
          out(`    Paired. Device ${result.deviceId} is active. Tip: Share -> Add to Home Screen.`)
          confirmed = true
        } catch (error) { deps.err(`    ${error instanceof Error ? error.message : String(error)}`) }
      }
    }
    if (created.confirmRequired && !confirmed) out(`    Confirm it later with: xerxes hub pair confirm ${created.pairingId} <code>`)
    return { ...baseResult, pairingId: created.pairingId, ...(relayPairingId === undefined ? {} : { relayPairingId }) }
  } finally { identity.close() }
}
