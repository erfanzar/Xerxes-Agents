// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage, isRecord } from '../../core/parse.js'
import {
  COCKPIT_ACTIONS, COCKPIT_MAX_FRAME_BYTES, COCKPIT_PROGRESS_EVENT, COCKPIT_SOCKET_EVENT,
  checkComparisonCode, checkDeviceId, checkDeviceLabel, checkHubTarget, checkPairingId, checkRelayOrigin, hubWebSocketUrlFor, parseHubOrigin, parsePairingTicket, socketIdOk,
  type CockpitAction, type CockpitFailure, type CockpitFailureCode, type CockpitMachine, type CockpitRelayStatus, type CockpitResult, type CockpitStatus, type HubMode, type HubSocketEvent, type PairTransport,
} from '../hubShared.js'
import {
  describeCliFailure, isFailure, jsonOf, parseCliJson, parseConfirm, parseDevices, parseHubInfo, parseLink, parseLocalInit, parseLocalStatus, parseMachines, parsePairing, parseRelayStatus, parseRevokeDevice, parseSyncSsh, parseTailscaleToggle,
  type CliRunner,
} from './hubCli.js'
import { CookieJar, HUB_REFRESH_COOKIE, HUB_SESSION_COOKIE } from './hubCookies.js'
import type { HubHttp } from './hubHttp.js'
import type { HubSocket, HubSocketConnector } from './hubSocket.js'

export interface StoredHub {
  readonly mode?: HubMode; readonly target: string | null; readonly origin: string; readonly fingerprint: string | null
  readonly hubVersion: string | null; readonly linkedMachineId: string | null
  readonly relayOrigin?: string | null; readonly tailscaleOrigin?: string | null
  /** The owner stopped the local Hub from this app, so opening the app must not start it again. */
  readonly localStopped?: boolean
}
export interface HubCockpitStorage {
  loadSettings(): StoredHub | undefined; saveSettings(value: StoredHub | undefined): void
  loadSession(): Promise<string | undefined>; saveSession(text: string | undefined): Promise<void>
}
export const SESSION_RESTORE_WAIT_MS = 5_000, CONSUME_PATH = '/api/hub/v1/pair/consume', REFRESH_PATH = '/api/hub/v1/session/refresh'
export const DESKTOP_DEVICE_LABEL = 'Desktop', SOCKET_REJECTED = 'did not accept this sign-in'

export interface HubCockpitDeps {
  readonly runner: CliRunner; readonly http: HubHttp; readonly connect: HubSocketConnector; readonly storage: HubCockpitStorage
  readonly emit: (senderId: number, channel: string, payload: unknown) => void
  readonly now?: () => number; readonly log?: (message: string) => void; readonly restoreWaitMs?: number
  readonly onHubConfigured?: () => void; readonly deviceLabel?: string
}
export interface HubCockpit {
  handle(action: unknown, params: unknown, senderId: number): Promise<CockpitResult>
  /** Starts this computer's Hub when it is down, or restarts one left running by another version or build. Returns what it did. */
  keepLocalRunning(version: string, buildId?: string): Promise<'started' | 'restarted' | 'unchanged'>
  releaseSender(senderId: number): void; dispose(): void
}

const INFO_TIMEOUT_MS = 30_000, LINK_TIMEOUT_MS = 180_000, PAIR_TIMEOUT_MS = 45_000, HTTP_TIMEOUT_MS = 20_000, SESSION_MARGIN_MS = 60_000, MAX_SOCKETS = 8
type Params = Readonly<Record<string, unknown>>
const fail = (code: CockpitFailureCode, message: string, denied = false): CockpitFailure => (denied ? { ok: false, code, message, denied: true } : { ok: false, code, message })
const oneLine = (text: string, max = 300): string => text.replace(/[\u0000-\u001f\u007f]+/g, ' ').replace(/\s+/g, ' ').trim().slice(0, max)
const bodyOf = (text: string): Params => { try { const v: unknown = JSON.parse(text); return isRecord(v) ? v : {} } catch { return {} } }
const errorMessageOf = (body: Params, fallback: string): string => {
  const nested = isRecord(body.error) ? body.error.message : undefined
  return typeof nested === 'string' && oneLine(nested) ? oneLine(nested) : (typeof body.message === 'string' && oneLine(body.message) ? oneLine(body.message) : fallback)
}

function paramsOf(value: unknown, allowed: readonly string[]): Params | CockpitFailure {
  if (value === undefined || value === null) return {}
  if (!isRecord(value)) return fail('invalid_input', 'The request parameters must be an object.')
  for (const key of Object.keys(value)) if (!allowed.includes(key)) return fail('invalid_input', `Unexpected field "${oneLine(key, 32)}".`)
  return value
}

export const isCockpitActionName = (value: unknown): value is CockpitAction => typeof value === 'string' && (COCKPIT_ACTIONS as readonly string[]).includes(value)

export function createHubCockpit(deps: HubCockpitDeps): HubCockpit {
  const now = deps.now ?? Date.now, jar = new CookieJar()
  const sockets = new Map<string, { readonly senderId: number; readonly socket: HubSocket }>(), running = new Set<string>()
  let settings: StoredHub | undefined, signingIn: Promise<CockpitResult> | undefined
  let sessionChanged = false, restoreTimer: ReturnType<typeof setTimeout> | undefined, saving: Promise<void> = Promise.resolve()

  try { settings = deps.storage.loadSettings() } catch (e) { deps.log?.(`Hub settings could not be read: ${errorMessage(e)}`) }
  const restored = (async () => {
    try { const s = await deps.storage.loadSession(); if (s !== undefined && !sessionChanged) jar.restore(s, now()) }
    catch (e) { deps.log?.(`Hub session could not be read: ${errorMessage(e)}`) }
  })()
  const sessionReady = Promise.race([restored, new Promise<void>(r => { restoreTimer = setTimeout(r, deps.restoreWaitMs ?? SESSION_RESTORE_WAIT_MS); restoreTimer.unref?.() })])
  void restored.then(() => clearTimeout(restoreTimer))

  const persistSession = (): void => {
    sessionChanged = true; const text = jar.serialize(now())
    saving = saving.then(() => deps.storage.saveSession(text)).catch(e => { deps.log?.(`Hub session could not be kept: ${errorMessage(e)}`) })
  }
  const modeOf = (hub: StoredHub): HubMode => (hub.mode === 'local' ? 'local' : 'remote')
  const statusOf = (): CockpitStatus => ({
    ...(settings === undefined ? {} : { mode: modeOf(settings) }),
    target: settings?.target ?? null, origin: settings?.origin ?? null, wsUrl: settings === undefined ? null : hubWebSocketUrlFor(settings.origin),
    fingerprint: settings?.fingerprint ?? null, hubVersion: settings?.hubVersion ?? null, linkedMachineId: settings?.linkedMachineId ?? null,
    hasSession: jar.has(HUB_REFRESH_COOKIE, now()) || jar.has(HUB_SESSION_COOKIE, now()),
    ...(settings?.relayOrigin === undefined ? {} : { relayOrigin: settings.relayOrigin }),
    ...(settings?.tailscaleOrigin === undefined ? {} : { tailscaleOrigin: settings.tailscaleOrigin }),
  })
  const keep = (next: StoredHub | undefined): CockpitFailure | undefined => {
    try { deps.storage.saveSettings(next) } catch (e) { return fail('storage_failed', `This app could not save the Hub address: ${oneLine(errorMessage(e))}`) }
    settings = next; return undefined
  }
  const closeAllSockets = (): void => { for (const [, e] of [...sockets]) { try { e.socket.close(1000, 'closed') } catch {} } }
  const resetSession = (): void => { closeAllSockets(); jar.clear(); persistSession() }
  async function exclusive<T extends CockpitResult>(key: string, task: () => Promise<T>): Promise<T | CockpitFailure> {
    if (running.has(key)) return fail('busy', 'That is already running. Wait for it to finish.')
    running.add(key); try { return await task() } finally { running.delete(key) }
  }
  const needTarget = (): StoredHub | CockpitFailure => settings ?? fail('no_target', 'Save the Hub SSH address or start a local Hub in Settings → Hub & phone first.')
  const prefixOf = (hub: StoredHub): readonly string[] | CockpitFailure =>
    modeOf(hub) === 'local' ? [] : hub.target === null ? fail('no_target', 'Save the Hub SSH address in Settings → Hub & phone first.') : ['remote', hub.target]
  const needPrefixed = (): { readonly current: StoredHub; readonly prefix: readonly string[] } | CockpitFailure => {
    const current = needTarget(); if (isFailure(current)) return current
    const prefix = prefixOf(current); return isFailure(prefix) ? prefix : { current, prefix }
  }
  const fallbackTailscale = (hub: StoredHub): string | null => hub.tailscaleOrigin ?? (modeOf(hub) === 'remote' ? hub.origin : null)

  async function machinesOf(current: StoredHub): Promise<{ readonly machines: readonly CockpitMachine[] } | CockpitFailure> {
    const prefix = prefixOf(current); if (isFailure(prefix)) return prefix
    const json = jsonOf(await deps.runner.run([...prefix, 'machines', 'list', '--json'], { timeoutMs: INFO_TIMEOUT_MS }), 'list the Hub machines')
    if (!json.ok) return json
    const list = parseMachines(json.json); return isFailure(list) ? list : { machines: list }
  }
  async function restartBestEffort(prefix: readonly string[]): Promise<boolean> {
    const o = await deps.runner.run([...prefix, 'restart'], { timeoutMs: PAIR_TIMEOUT_MS })
    return o.spawnError === undefined && !o.timedOut && o.exitCode === 0
  }

  async function save(raw: unknown): Promise<CockpitResult> {
    const params = paramsOf(raw, ['target']); if (isFailure(params)) return params
    const checked = checkHubTarget(params.target); if (!checked.ok) return fail('invalid_input', checked.message)
    const target = checked.value
    return exclusive('save', async () => {
      const json = jsonOf(await deps.runner.run(['remote', target, 'info', '--json'], { timeoutMs: INFO_TIMEOUT_MS }), 'read the Hub address')
      if (!json.ok) return json
      const info = parseHubInfo(json.json); if (isFailure(info)) return info
      if (info.publicOrigin === null) return fail('no_origin', 'That Hub has not published a web address yet, so this app cannot open it. Finish the Hub setup on the Hub host first.')
      let origin: string
      try { origin = parseHubOrigin(info.publicOrigin) } catch (e) { return fail('no_origin', e instanceof Error ? e.message : 'The Hub web address is not usable.') }
      const prev = settings, sameHub = prev !== undefined && modeOf(prev) === 'remote' && prev.target === target && prev.origin === origin
      const failed = keep({ mode: 'remote', target, origin, fingerprint: info.fingerprint, hubVersion: info.version, linkedMachineId: sameHub ? prev.linkedMachineId : null, ...(info.relayOrigin === undefined ? {} : { relayOrigin: info.relayOrigin }), tailscaleOrigin: origin })
      if (failed) return failed
      if (!sameHub) resetSession(); deps.onHubConfigured?.(); return { ok: true as const, status: statusOf() }
    })
  }

  async function setupLocal(raw: unknown): Promise<CockpitResult> {
    const params = paramsOf(raw, ['relayOrigin', 'ownerName', 'machineLabel', 'port']); if (isFailure(params)) return params
    let relayOrigin: string | undefined, ownerName: string | undefined, machineLabel: string | undefined, port: number | undefined
    if (params.relayOrigin !== undefined && params.relayOrigin !== null) {
      if (typeof params.relayOrigin !== 'string') return fail('invalid_input', 'The relay address must be text.')
      if (params.relayOrigin.trim() !== '') { const c = checkRelayOrigin(params.relayOrigin); if (!c.ok) return fail('invalid_input', c.message); relayOrigin = c.value }
    }
    if (params.ownerName !== undefined && params.ownerName !== null) {
      if (typeof params.ownerName !== 'string') return fail('invalid_input', 'Owner name must be text.')
      const t = params.ownerName.trim()
      if (t !== '') { if (t.length > 60 || t.startsWith('-') || /[\u0000-\u001f\u007f]/.test(t)) return fail('invalid_input', 'Use 1 to 60 characters for the owner name.'); ownerName = t }
    }
    if (params.machineLabel !== undefined && params.machineLabel !== null) { const c = checkDeviceLabel(params.machineLabel); if (!c.ok) return fail('invalid_input', c.message); machineLabel = c.value }
    if (params.port !== undefined && params.port !== null) {
      if (typeof params.port !== 'number' || !Number.isInteger(params.port) || params.port < 1 || params.port > 65535) return fail('invalid_input', 'The Hub port must be an integer between 1 and 65535.')
      port = params.port
    }
    return exclusive('setupLocal', async () => {
      const args = ['local-init', ...(relayOrigin ? ['--relay', relayOrigin] : []), ...(ownerName ? ['--name', ownerName] : []), ...(machineLabel ? ['--machine', machineLabel] : []), ...(port !== undefined ? ['--port', String(port)] : []), '--json']
      const json = jsonOf(await deps.runner.run(args, { timeoutMs: LINK_TIMEOUT_MS }), 'start the local Hub')
      if (!json.ok) return json
      const init = parseLocalInit(json.json); if (isFailure(init)) return init
      const prev = settings, sameHub = prev !== undefined && modeOf(prev) === 'local' && prev.origin === init.localOrigin
      const stored: StoredHub = { mode: 'local', target: null, origin: init.localOrigin, fingerprint: init.fingerprint, hubVersion: init.version, linkedMachineId: init.machineId, relayOrigin: init.relayOrigin, tailscaleOrigin: init.publicOrigin }
      const failed = keep(stored); if (failed) return failed
      if (!sameHub) resetSession(); deps.onHubConfigured?.()
      const listed = await machinesOf(stored)
      const relay: CockpitRelayStatus = { enabled: init.relayOrigin !== null, relayOrigin: init.relayOrigin, roomId: init.roomId, tailscaleOrigin: init.publicOrigin, dualMode: init.dualMode }
      return {
        ok: true as const, status: statusOf(), relay, running: init.running, enrolled: init.enrolled,
        machines: isFailure(listed) ? [] : listed.machines, machinesError: isFailure(listed) ? listed.message : null,
        ...(init.tailscaleApprovalUrl === undefined ? {} : { tailscaleApprovalUrl: init.tailscaleApprovalUrl }),
        ...(init.tailscaleServeError === undefined ? {} : { tailscaleNote: init.tailscaleServeError }),
      }
    })
  }

  async function tailscaleToggle(enable: boolean, raw: unknown): Promise<CockpitResult> {
    const p = paramsOf(raw, []); if (isFailure(p)) return p
    const current = needTarget(); if (isFailure(current)) return current
    if (modeOf(current) !== 'local') return fail('invalid_input', 'Tailscale Serve controls are only available in This computer mode.')
    return exclusive('tailscale', async () => {
      const json = jsonOf(await deps.runner.run(['tailscale', enable ? 'enable' : 'disable', '--json'], { timeoutMs: PAIR_TIMEOUT_MS }), enable ? 'enable Tailscale Serve' : 'disable Tailscale Serve')
      if (!json.ok) return json
      const tailscale = parseTailscaleToggle(json.json); if (isFailure(tailscale)) return tailscale
      const restarted = await restartBestEffort([])
      if (settings === current) { const f = keep({ ...current, tailscaleOrigin: tailscale.tailscaleOrigin, ...(restarted ? { localStopped: false } : {}) }); if (f) return f }
      const relayOrigin = settings?.relayOrigin ?? null
      return { ok: true as const, tailscale, relay: { enabled: relayOrigin !== null, relayOrigin, roomId: null, tailscaleOrigin: tailscale.tailscaleOrigin, dualMode: relayOrigin !== null && tailscale.tailscaleOrigin !== null }, status: statusOf(), restarted }
    })
  }

  async function localService(verb: 'start' | 'stop', raw: unknown): Promise<CockpitResult> {
    const p = paramsOf(raw, []); if (isFailure(p)) return p
    const current = needTarget(); if (isFailure(current)) return current
    if (modeOf(current) !== 'local') return fail('invalid_input', `${verb === 'start' ? 'Starting' : 'Stopping'} the local Hub is only available in This computer mode.`)
    return exclusive('localService', async () => {
      if (verb === 'stop') closeAllSockets()
      const json = jsonOf(await deps.runner.run([verb, '--json'], { timeoutMs: PAIR_TIMEOUT_MS }), `${verb} the local Hub`)
      if (!json.ok) return json
      const local = parseLocalStatus(json.json)
      if (!isFailure(local) && settings === current) { const f = keep({ ...current, localStopped: verb === 'stop' }); if (f) return f }
      return isFailure(local) ? local : verb === 'start' ? { ok: true as const, local, status: statusOf() } : { ok: true as const, local }
    })
  }

  async function keepLocalRunning(version: string, buildId?: string): Promise<'started' | 'restarted' | 'unchanged'> {
    const current = settings
    if (current === undefined || modeOf(current) !== 'local' || current.localStopped === true || running.has('localService')) return 'unchanged'
    running.add('localService')
    try {
      const o = await deps.runner.run(['status', '--json'], { timeoutMs: INFO_TIMEOUT_MS })
      const found = o.spawnError === undefined && !o.timedOut ? parseCliJson(o.stdout) : undefined
      // An unreadable answer is not proof that the Hub is down, so leave it alone.
      if (found === undefined || typeof found.running !== 'boolean' || (found.running && found.version === version && (buildId === undefined || found.build_id === buildId))) return 'unchanged'
      const verb = found.running ? 'restart' : 'start'
      const json = jsonOf(await deps.runner.run([verb, '--json'], { timeoutMs: PAIR_TIMEOUT_MS }), `${verb} the local Hub`)
      if (!json.ok) { deps.log?.(json.message); return 'unchanged' }
      return found.running ? 'restarted' : 'started'
    } finally { running.delete('localService') }
  }

  async function relayMutate(sub: 'enable' | 'disable' | 'rotate', raw: unknown): Promise<CockpitResult> {
    const p = paramsOf(raw, sub === 'enable' ? ['relayOrigin', 'rotate'] : []); if (isFailure(p)) return p
    let extra: string[] = []
    if (sub === 'enable') {
      const checked = checkRelayOrigin(p.relayOrigin); if (!checked.ok) return fail('invalid_input', checked.message)
      if (p.rotate !== undefined && typeof p.rotate !== 'boolean') return fail('invalid_input', 'rotate must be true or false.')
      extra = [checked.value, ...(p.rotate === true ? ['--rotate'] : [])]
    }
    const target = needPrefixed(); if (isFailure(target)) return target
    const { current, prefix } = target
    const desc = sub === 'enable' ? 'enable the E2EE relay' : sub === 'disable' ? 'disable the E2EE relay' : 'rotate the E2EE relay keys'
    return exclusive('relay', async () => {
      const json = jsonOf(await deps.runner.run([...prefix, 'relay', sub, ...extra, '--json'], { timeoutMs: PAIR_TIMEOUT_MS }), desc)
      if (!json.ok) return json
      const relay = parseRelayStatus(json.json, fallbackTailscale(current)); if (isFailure(relay)) return relay
      const restarted = await restartBestEffort(prefix)
      if (settings === current) {
        const patch = sub === 'disable' ? { relayOrigin: null, tailscaleOrigin: relay.tailscaleOrigin } : sub === 'enable' ? { relayOrigin: relay.relayOrigin, tailscaleOrigin: relay.tailscaleOrigin } : { relayOrigin: relay.relayOrigin }
        const failed = keep({ ...current, ...patch, ...(restarted ? { localStopped: false } : {}) }); if (failed) return failed
      }
      return { ok: true as const, relay, status: statusOf(), restarted }
    })
  }

  async function link(raw: unknown, senderId: number): Promise<CockpitResult> {
    const p = paramsOf(raw, ['target']); if (isFailure(p)) return p
    const onStderrLine = (line: string) => deps.emit(senderId, COCKPIT_PROGRESS_EVENT, { op: 'link', line: oneLine(line) })
    if (p.target === undefined && settings !== undefined && modeOf(settings) === 'local') {
      const cur = settings
      return exclusive('link', async () => {
        const json = jsonOf(await deps.runner.run(['local-init', '--json'], { timeoutMs: LINK_TIMEOUT_MS, onStderrLine }), 'link this computer to the local Hub')
        if (!json.ok) return json
        const init = parseLocalInit(json.json); if (isFailure(init)) return init
        const updated: StoredHub = { ...cur, localStopped: false, origin: init.localOrigin, fingerprint: init.fingerprint ?? cur.fingerprint, hubVersion: init.version ?? cur.hubVersion, linkedMachineId: init.machineId, relayOrigin: init.relayOrigin, tailscaleOrigin: init.publicOrigin }
        const f = keep(updated); if (f) return f
        const listed = await machinesOf(updated)
        return { ok: true as const, link: { machineId: init.machineId ?? '', remoteSocket: '', servicePath: null }, machines: isFailure(listed) ? [] : listed.machines, machinesError: isFailure(listed) ? listed.message : null, status: statusOf() }
      })
    }
    const checked = checkHubTarget(p.target); if (!checked.ok) return fail('invalid_input', checked.message)
    const current = needTarget(); if (isFailure(current)) return current
    if (modeOf(current) !== 'remote' || current.target !== checked.value) return fail('no_target', 'Save this Hub SSH address first, then link this Mac.')
    return exclusive('link', async () => {
      const json = jsonOf(await deps.runner.run(['link', current.target!, '--json'], { timeoutMs: LINK_TIMEOUT_MS, onStderrLine }), 'link this Mac')
      if (!json.ok) return json
      const linked = parseLink(json.json); if (isFailure(linked)) return linked
      const updated: StoredHub = { ...current, linkedMachineId: linked.machineId }
      const f = keep(updated); if (f) return f
      const listed = await machinesOf(updated)
      return { ok: true as const, link: linked, machines: isFailure(listed) ? [] : listed.machines, machinesError: isFailure(listed) ? listed.message : null, status: statusOf() }
    })
  }

  async function refresh(origin: string): Promise<'ok' | 'denied' | CockpitFailure> {
    let res
    try { res = await deps.http({ url: `${origin}${REFRESH_PATH}`, headers: { origin, 'content-type': 'application/json', cookie: jar.header([HUB_REFRESH_COOKIE], now()) }, body: '{}', timeoutMs: HTTP_TIMEOUT_MS }) }
    catch (e) { return fail('hub_unreachable', `The Hub did not answer: ${oneLine(errorMessage(e))}`) }
    if (res.status === 401 || res.status === 403) { jar.clear(); persistSession(); return 'denied' }
    if (res.status === 202) return fail('not_signed_in', 'The Hub is waiting for this desktop to be confirmed.')
    if (res.status < 200 || res.status >= 300) return fail('hub_unreachable', errorMessageOf(bodyOf(res.body), `The Hub answered ${res.status}. Try again in a moment.`))
    for (const c of res.setCookies) jar.store(c, now())
    persistSession()
    return jar.has(HUB_SESSION_COOKIE, now(), SESSION_MARGIN_MS) ? 'ok' : fail('bad_output', 'The Hub signed this desktop in without a session. Try again.')
  }

  async function pairDesktop(current: StoredHub): Promise<CockpitResult> {
    const deviceLabel = deps.deviceLabel ?? DESKTOP_DEVICE_LABEL
    const args = modeOf(current) === 'local'
      ? ['pair', '--no-confirm', '--direct', '--origin', current.origin, '--label', deviceLabel, '--json']
      : ['remote', current.target!, 'pair', '--no-confirm', '--label', deviceLabel, '--json']
    const json = jsonOf(await deps.runner.run(args, { timeoutMs: PAIR_TIMEOUT_MS }), 'sign this desktop in to the Hub')
    if (!json.ok) return json
    const pairing = parsePairing(json.json); if (isFailure(pairing)) return pairing
    const ticket = parsePairingTicket(pairing.url)
    if (ticket === undefined) return fail('bad_output', 'The Hub pairing link had a shape this app cannot use.')
    let res
    try { res = await deps.http({ url: `${current.origin}${CONSUME_PATH}`, headers: { origin: current.origin, 'content-type': 'application/json' }, body: JSON.stringify({ pairing_id: ticket.pairingId, code: ticket.code, device_label: deviceLabel }), timeoutMs: HTTP_TIMEOUT_MS }) }
    catch (e) { return fail('hub_unreachable', `The Hub did not answer: ${oneLine(errorMessage(e))}`) }
    const body = bodyOf(res.body)
    if (res.status >= 200 && res.status < 300) {
      for (const c of res.setCookies) jar.store(c, now())
      if (body.status !== 'active') { jar.clear(); persistSession(); return fail('not_signed_in', 'The Hub wants this desktop confirmed before it can sign in. Confirm it on the Hub, then try again.') }
      persistSession()
      return jar.has(HUB_SESSION_COOKIE, now(), SESSION_MARGIN_MS) ? { ok: true, origin: current.origin, wsUrl: hubWebSocketUrlFor(current.origin) } : fail('bad_output', 'The Hub signed this desktop in without a session. Try again.')
    }
    if (res.status >= 400 && res.status < 500 && res.status !== 429) return fail('not_signed_in', errorMessageOf(body, 'The Hub did not accept this desktop.'), true)
    return fail('hub_unreachable', errorMessageOf(body, `The Hub answered ${res.status}. Try again in a moment.`))
  }

  async function doSignin(fresh: boolean): Promise<CockpitResult> {
    const current = needTarget(); if (isFailure(current)) return current
    if (fresh) resetSession()
    const ready: CockpitResult = { ok: true, origin: current.origin, wsUrl: hubWebSocketUrlFor(current.origin) }
    if (jar.has(HUB_SESSION_COOKIE, now(), SESSION_MARGIN_MS)) return ready
    if (jar.has(HUB_REFRESH_COOKIE, now())) { const r = await refresh(current.origin); if (r === 'ok') return ready; if (r !== 'denied') return r }
    return pairDesktop(current)
  }

  const ownedSocket = (id: unknown, senderId: number): HubSocket | CockpitFailure => {
    if (!socketIdOk(id)) return fail('invalid_input', 'That socket id is not valid.')
    const entry = sockets.get(id)
    return entry !== undefined && entry.senderId === senderId ? entry.socket : fail('socket_closed', 'That Hub link is closed.')
  }

  const handlers: Record<CockpitAction, (raw: unknown, senderId: number) => CockpitResult | Promise<CockpitResult>> = {
    status: raw => { const p = paramsOf(raw, []); return isFailure(p) ? p : { ok: true, status: statusOf() } },
    save, setupLocal, link, localStart: r => localService('start', r), localStop: r => localService('stop', r),
    tailscaleEnable: r => tailscaleToggle(true, r), tailscaleDisable: r => tailscaleToggle(false, r),
    relayEnable: r => relayMutate('enable', r), relayDisable: r => relayMutate('disable', r), relayRotate: r => relayMutate('rotate', r),
    localStatus: async raw => {
      const p = paramsOf(raw, []); if (isFailure(p)) return p
      const o = await deps.runner.run(['status', '--json'], { timeoutMs: INFO_TIMEOUT_MS })
      const parsed = o.spawnError === undefined && !o.timedOut ? parseCliJson(o.stdout) : undefined
      if (parsed === undefined) return describeCliFailure(o, 'check the local Hub status')
      const local = parseLocalStatus(parsed); return isFailure(local) ? local : { ok: true, local }
    },
    relayStatus: async raw => {
      const p = paramsOf(raw, []); if (isFailure(p)) return p
      const target = needPrefixed(); if (isFailure(target)) return target
      const json = jsonOf(await deps.runner.run([...target.prefix, 'relay', 'status', '--json'], { timeoutMs: INFO_TIMEOUT_MS }), 'read the E2EE relay status')
      if (!json.ok) return json
      const relay = parseRelayStatus(json.json, fallbackTailscale(target.current)); if (isFailure(relay)) return relay
      if (settings === target.current && (target.current.relayOrigin !== relay.relayOrigin || target.current.tailscaleOrigin !== relay.tailscaleOrigin)) keep({ ...target.current, relayOrigin: relay.relayOrigin, tailscaleOrigin: relay.tailscaleOrigin })
      return { ok: true, relay, status: statusOf() }
    },
    forget: raw => { const p = paramsOf(raw, []); if (isFailure(p)) return p; const f = keep(undefined); if (f) return f; resetSession(); return { ok: true, status: statusOf() } },
    pair: async raw => {
      const p = paramsOf(raw, ['label', 'via']); if (isFailure(p)) return p
      const label = checkDeviceLabel(p.label === undefined ? 'Phone' : p.label); if (!label.ok) return fail('invalid_input', label.message)
      let via: PairTransport | undefined
      if (p.via !== undefined) { if (p.via !== 'direct' && p.via !== 'relay') return fail('invalid_input', 'Pairing transport must be direct or relay.'); via = p.via }
      const target = needPrefixed(); if (isFailure(target)) return target
      return exclusive('pair', async () => {
        const json = jsonOf(await deps.runner.run([...target.prefix, 'pair', '--label', label.value, ...(via === 'relay' ? ['--relay'] : via === 'direct' ? ['--direct'] : []), '--json'], { timeoutMs: PAIR_TIMEOUT_MS }), 'create a pairing link')
        if (!json.ok) return json
        const pairing = parsePairing(json.json); return isFailure(pairing) ? pairing : { ok: true as const, pairing }
      })
    },
    confirm: async raw => {
      const p = paramsOf(raw, ['pairingId', 'code']); if (isFailure(p)) return p
      const id = checkPairingId(p.pairingId); if (!id.ok) return fail('invalid_input', id.message)
      const code = checkComparisonCode(p.code); if (!code.ok) return fail('invalid_input', code.message)
      const target = needPrefixed(); if (isFailure(target)) return target
      return exclusive('confirm', async () => {
        const json = jsonOf(await deps.runner.run([...target.prefix, 'pair', 'confirm', id.value, code.value, '--json'], { timeoutMs: PAIR_TIMEOUT_MS }), 'confirm the phone')
        if (!json.ok) return json
        const confirmed = parseConfirm(json.json); return isFailure(confirmed) ? confirmed : { ok: true as const, deviceId: confirmed.deviceId }
      })
    },
    machines: async raw => {
      const p = paramsOf(raw, []); if (isFailure(p)) return p
      const current = needTarget(); if (isFailure(current)) return current
      const listed = await machinesOf(current); return isFailure(listed) ? listed : { ok: true, machines: listed.machines }
    },
    syncSsh: async raw => {
      const p = paramsOf(raw, []); if (isFailure(p)) return p
      const current = needTarget(); if (isFailure(current)) return current
      if (modeOf(current) !== 'local') return fail('invalid_input', 'Syncing saved SSH hosts is only available in This computer mode.')
      return exclusive('syncSsh', async () => {
        const json = jsonOf(await deps.runner.run(['machines', 'sync-ssh', '--json'], { timeoutMs: PAIR_TIMEOUT_MS * 2 }), 'sync saved SSH machines')
        if (!json.ok) return json
        const parsed = parseSyncSsh(json.json); if (isFailure(parsed)) return parsed
        const listed = await machinesOf(current)
        return { ok: true as const, machines: isFailure(listed) ? [] : listed.machines, ...parsed }
      })
    },
    devices: async raw => {
      const p = paramsOf(raw, ['includeRevoked']); if (isFailure(p)) return p
      if (p.includeRevoked !== undefined && typeof p.includeRevoked !== 'boolean') return fail('invalid_input', 'includeRevoked must be true or false.')
      const target = needPrefixed(); if (isFailure(target)) return target
      const json = jsonOf(await deps.runner.run([...target.prefix, 'devices', 'list', ...(p.includeRevoked === true ? ['--all'] : []), '--json'], { timeoutMs: INFO_TIMEOUT_MS }), 'list paired devices')
      if (!json.ok) return json
      const parsed = parseDevices(json.json); return isFailure(parsed) ? parsed : { ok: true, devices: parsed }
    },
    revokeDevice: async raw => {
      const p = paramsOf(raw, ['deviceId']); if (isFailure(p)) return p
      const id = checkDeviceId(p.deviceId); if (!id.ok) return fail('invalid_input', id.message)
      const target = needPrefixed(); if (isFailure(target)) return target
      return exclusive(`revoke:${id.value}`, async () => {
        const json = jsonOf(await deps.runner.run([...target.prefix, 'devices', 'revoke', id.value, '--json'], { timeoutMs: PAIR_TIMEOUT_MS }), 'revoke the device')
        if (!json.ok) return json
        const parsed = parseRevokeDevice(json.json); return isFailure(parsed) ? parsed : { ok: true as const, deviceId: parsed.deviceId }
      })
    },
    signin: raw => {
      const p = paramsOf(raw, ['fresh']); if (isFailure(p)) return p
      if (p.fresh !== undefined && typeof p.fresh !== 'boolean') return fail('invalid_input', 'fresh must be true or false.')
      if (signingIn !== undefined) return signingIn
      const run = doSignin(p.fresh === true).finally(() => { if (signingIn === run) signingIn = undefined })
      return (signingIn = run)
    },
    'socket.open': (raw, senderId) => {
      const p = paramsOf(raw, ['id']); if (isFailure(p)) return p
      const id = p.id
      if (!socketIdOk(id)) return fail('invalid_input', 'That socket id is not valid.')
      if (sockets.has(id)) return fail('invalid_input', 'That socket id is already in use.')
      if (sockets.size >= MAX_SOCKETS) return fail('busy', 'Too many Hub connections are open.')
      const current = needTarget(); if (isFailure(current)) return current
      const cookie = jar.header([HUB_SESSION_COOKIE], now())
      if (cookie === '') return fail('not_signed_in', 'This desktop is not signed in to the Hub.')
      const send = (ev: HubSocketEvent): void => deps.emit(senderId, COCKPIT_SOCKET_EVENT, ev)
      let ended = false, socket: HubSocket
      try {
        socket = deps.connect({ url: hubWebSocketUrlFor(current.origin), origin: current.origin, cookie }, {
          open: () => send({ id, type: 'open' }), message: data => send({ id, type: 'message', data }), binary: () => send({ id, type: 'binary' }),
          error: message => { if (message.includes(SOCKET_REJECTED)) { jar.clear(); persistSession() } send({ id, type: 'error', message: oneLine(message) }) },
          close: (code, reason) => { if (ended) return; ended = true; sockets.delete(id); send({ id, type: 'close', code, reason: oneLine(reason) }) },
        })
      } catch (e) { return fail('hub_unreachable', oneLine(e instanceof Error ? e.message : 'The Hub link could not be opened.')) }
      if (!ended) sockets.set(id, { senderId, socket })
      return { ok: true }
    },
    'socket.send': (raw, senderId) => {
      const p = paramsOf(raw, ['id', 'data']); if (isFailure(p)) return p
      if (typeof p.data !== 'string' || p.data === '') return fail('invalid_input', 'A Hub frame must be text.')
      if (Buffer.byteLength(p.data, 'utf8') > COCKPIT_MAX_FRAME_BYTES) return fail('invalid_input', 'That Hub frame is too large.')
      const socket = ownedSocket(p.id, senderId); if (isFailure(socket)) return socket
      try { socket.send(p.data) } catch (e) { return fail('socket_closed', oneLine(e instanceof Error ? e.message : 'The Hub link is closed.')) }
      return { ok: true }
    },
    'socket.close': (raw, senderId) => {
      const p = paramsOf(raw, ['id', 'code', 'reason']); if (isFailure(p)) return p
      if (p.code !== undefined && (typeof p.code !== 'number' || !Number.isInteger(p.code) || p.code < 1000 || p.code > 4999)) return fail('invalid_input', 'That close code is not valid.')
      if (p.reason !== undefined && (typeof p.reason !== 'string' || p.reason.length > 120)) return fail('invalid_input', 'That close reason is not valid.')
      const socket = ownedSocket(p.id, senderId); if (isFailure(socket)) return socket
      try { socket.close(typeof p.code === 'number' ? p.code : 1000, typeof p.reason === 'string' ? p.reason : '') } catch {}
      return { ok: true }
    },
  }

  return {
    async handle(action, params, senderId) {
      if (!isCockpitActionName(action)) return fail('invalid_input', 'Unknown Hub action.')
      if (!Number.isInteger(senderId)) return fail('invalid_input', 'Unknown caller.')
      await sessionReady; return handlers[action](params, senderId)
    },
    keepLocalRunning,
    releaseSender(senderId) {
      for (const [id, entry] of [...sockets]) {
        if (entry.senderId !== senderId) continue
        sockets.delete(id); try { entry.socket.close(1000, 'page closed') } catch {}
      }
    },
    dispose() { clearTimeout(restoreTimer); closeAllSockets(); sockets.clear() },
  }
}
