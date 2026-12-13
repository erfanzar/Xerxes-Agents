// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
// Terminal's link to the Hub superagent (reads desktop-hub.json, persists 0600 terminal-hub-session.json).

import { existsSync, readFileSync } from 'node:fs'
import { chmod, mkdir, readFile, rename, rm, writeFile } from 'node:fs/promises'
import { dirname, join } from 'node:path'

import { HubConnection, type SessionCheck, type SocketFactory, type SocketHandlers } from '../../client/hubConnection.js'
import { rec, str } from '../../client/parse.js'
import { xerxesHome } from '../../daemon/paths.js'
import { COCKPIT_SOCKET_EVENT, type HubSocketEvent } from '../../desktop/hubShared.js'
import { createCliRunner, type CliRunner } from '../../desktop/main/hubCli.js'
import { createHubCockpit, type HubCockpit, type HubCockpitStorage } from '../../desktop/main/hubCockpit.js'
import { nodeHubHttp, type HubHttp } from '../../desktop/main/hubHttp.js'
import type { HubSocketConnector } from '../../desktop/main/hubSocket.js'
import { HUB_SETTINGS_FILE, parseStoredHub } from '../../desktop/main/hubStorage.js'

export const TERMINAL_DEVICE_LABEL = 'Terminal'
export const TERMINAL_HUB_SESSION_FILE = 'terminal-hub-session.json'
export const NO_HUB_MESSAGE =
  'No Hub is set up yet. In Xerxes Desktop open Settings → Hub & phone and start a local Hub (or save one over SSH), then open /superagent again.'

const SENDER = 1
const HEARTBEAT_MS = 25_000

async function writePrivateAsync(path: string, data: string): Promise<void> {
  await mkdir(dirname(path), { recursive: true })
  const temp = `${path}.tmp-${process.pid}`
  await writeFile(temp, data, { mode: 0o600 })
  await chmod(temp, 0o600).catch(() => {})
  await rename(temp, path)
}

export function createTerminalHubStorage(directory: string): HubCockpitStorage {
  const settingsPath = join(directory, HUB_SETTINGS_FILE)
  const sessionPath = join(directory, TERMINAL_HUB_SESSION_FILE)
  return {
    loadSettings: () => (existsSync(settingsPath) ? parseStoredHub(readFileSync(settingsPath, 'utf8')) : undefined),
    saveSettings: () => { throw new Error('The terminal uses the Hub saved by Xerxes Desktop; change it there.') },
    async loadSession() {
      try {
        await chmod(sessionPath, 0o600).catch(() => {})
        return await readFile(sessionPath, 'utf8')
      } catch (err) {
        if (err && typeof err === 'object' && 'code' in err && err.code === 'ENOENT') return undefined
        throw err
      }
    },
    async saveSession(text) {
      if (text === undefined) { await rm(sessionPath, { force: true }); return }
      await writePrivateAsync(sessionPath, text)
    }
  }
}

export const bunHubSocketConnector: HubSocketConnector = (target, handlers) => {
  const socket = new WebSocket(target.url, { headers: { Origin: target.origin, Cookie: target.cookie } })
  let opened = false, ended = false
  socket.addEventListener('open', () => { opened = true; handlers.open() })
  socket.addEventListener('message', ev => { if (typeof ev.data === 'string') handlers.message(ev.data); else handlers.binary() })
  socket.addEventListener('error', () => handlers.error(opened ? 'The Hub link failed.' : 'The Hub link could not be opened.'))
  socket.addEventListener('close', ev => { if (!ended) { ended = true; handlers.close(ev.code, ev.reason) } })
  return { send: text => socket.send(text), close: (code, reason) => socket.close(code ?? 1000, reason ?? '') }
}

export function createSocketRouter() {
  const live = new Map<string, SocketHandlers>()
  const finish = (id: string, code: number, reason: string): void => {
    const handlers = live.get(id)
    if (handlers === undefined) return
    live.delete(id); handlers.close(code, reason)
  }
  const emit = (_senderId: number, channel: string, payload: unknown): void => {
    if (channel !== COCKPIT_SOCKET_EVENT || typeof payload !== 'object' || payload === null) return
    const ev = payload as HubSocketEvent, handlers = live.get(ev.id)
    if (!handlers) return
    if (ev.type === 'open') handlers.open()
    else if (ev.type === 'message') handlers.message(ev.data)
    else if (ev.type === 'binary') handlers.binary()
    else if (ev.type === 'error') handlers.error()
    else if (ev.type === 'close') finish(ev.id, ev.code, ev.reason)
  }
  return { live, finish, emit }
}

export function createCockpitSocketFactory(cockpit: Pick<HubCockpit, 'handle'>, router: ReturnType<typeof createSocketRouter>): SocketFactory {
  let counter = 0
  return (_url, handlers) => {
    const id = `ts${Date.now().toString(36)}${(counter += 1)}`
    router.live.set(id, handlers)
    void cockpit.handle('socket.open', { id }, SENDER).then(r => { if (!r.ok) router.finish(id, 1006, r.message) })
    return {
      send: data => { void cockpit.handle('socket.send', { id, data }, SENDER).then(r => { if (!r.ok) router.finish(id, 1006, r.message) }) },
      close: (code, reason) => {
        void cockpit.handle('socket.close', { id, ...(code === undefined ? {} : { code }), ...(reason === undefined ? {} : { reason }) }, SENDER)
          .then(r => { if (!r.ok) router.finish(id, code ?? 1000, reason ?? '') })
      }
    }
  }
}

export interface TerminalHubLink { readonly connection: HubConnection; readonly offlineReason: () => string | undefined; readonly dispose: () => void }
export interface TerminalHubLinkDeps { readonly home?: string; readonly runner?: CliRunner; readonly http?: HubHttp; readonly connect?: HubSocketConnector; readonly storage?: HubCockpitStorage }

export async function openTerminalHubLink(deps: TerminalHubLinkDeps = {}): Promise<TerminalHubLink | { readonly error: string }> {
  const router = createSocketRouter()
  const cockpit = createHubCockpit({
    runner: deps.runner ?? createCliRunner(process.env, process.cwd()),
    http: deps.http ?? nodeHubHttp, connect: deps.connect ?? bunHubSocketConnector,
    storage: deps.storage ?? createTerminalHubStorage(deps.home ?? xerxesHome()),
    emit: router.emit, deviceLabel: TERMINAL_DEVICE_LABEL
  })
  const status = await cockpit.handle('status', {}, SENDER)
  if (!status.ok) { cockpit.dispose(); return { error: status.message } }
  const wsUrl = str(rec(status.status).wsUrl)
  if (wsUrl === undefined) { cockpit.dispose(); return { error: NO_HUB_MESSAGE } }
  let lastFailure: string | undefined
  const ensureSession = async (): Promise<SessionCheck> => {
    const r = await cockpit.handle('signin', {}, SENDER)
    if (r.ok) { lastFailure = undefined; return 'ok' }
    lastFailure = r.message
    return r.denied === true ? 'denied' : 'unavailable'
  }
  const connection = new HubConnection({ url: wsUrl, socketFactory: createCockpitSocketFactory(cockpit, router), ensureSession, heartbeatMs: HEARTBEAT_MS })
  return { connection, offlineReason: () => lastFailure, dispose: () => { connection.close(); cockpit.dispose() } }
}
