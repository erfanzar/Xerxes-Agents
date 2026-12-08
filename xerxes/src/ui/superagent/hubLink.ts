// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * The terminal's link to the Hub superagent.
 *
 * The terminal signs in to the Hub as its own paired device (`Terminal`),
 * through the same Electron-free sign-in core the desktop uses
 * (`createHubCockpit`). It reads the Hub address the desktop saved
 * (`desktop-hub.json`, no credential) and never writes it. The terminal's own
 * Hub cookies live in `terminal-hub-session.json`, mode 0600, next to it; no
 * provider key ever goes there.
 *
 * Bun's `node:http` does not deliver a WebSocket upgrade, so the socket uses
 * Bun's own `WebSocket`, which sends `Origin` and `Cookie` headers.
 */

import { chmodSync, existsSync, mkdirSync, readFileSync, renameSync, rmSync, writeFileSync } from 'node:fs'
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

/** The cockpit serves one caller here; the id only routes socket events. */
const SENDER = 1
const HEARTBEAT_MS = 25_000

function writePrivate(path: string, data: string): void {
  mkdirSync(dirname(path), { recursive: true })
  const temp = `${path}.tmp-${process.pid}`
  writeFileSync(temp, data, { mode: 0o600 })
  try { chmodSync(temp, 0o600) } catch { /* platforms without modes */ }
  renameSync(temp, path)
}

/** Reads the desktop's saved Hub address; keeps the terminal's own session in a 0600 file. */
export function createTerminalHubStorage(directory: string): HubCockpitStorage {
  const settingsPath = join(directory, HUB_SETTINGS_FILE)
  const sessionPath = join(directory, TERMINAL_HUB_SESSION_FILE)
  return {
    loadSettings() {
      if (!existsSync(settingsPath)) return undefined
      return parseStoredHub(readFileSync(settingsPath, 'utf8'))
    },
    saveSettings() {
      throw new Error('The terminal uses the Hub saved by Xerxes Desktop; change it there.')
    },
    async loadSession() {
      if (!existsSync(sessionPath)) return undefined
      try { chmodSync(sessionPath, 0o600) } catch { /* best effort */ }
      return readFileSync(sessionPath, 'utf8')
    },
    async saveSession(text) {
      if (text === undefined) {
        rmSync(sessionPath, { force: true })
        return
      }
      writePrivate(sessionPath, text)
    },
  }
}

/** A Hub socket over Bun's WebSocket, carrying the Hub's own `Origin` and the session cookie. */
export const bunHubSocketConnector: HubSocketConnector = (target, handlers) => {
  const socket = new WebSocket(target.url, { headers: { Origin: target.origin, Cookie: target.cookie } })
  let opened = false
  let ended = false
  socket.addEventListener('open', () => {
    opened = true
    handlers.open()
  })
  socket.addEventListener('message', event => {
    if (typeof event.data === 'string') handlers.message(event.data)
    else handlers.binary()
  })
  socket.addEventListener('error', () => handlers.error(opened ? 'The Hub link failed.' : 'The Hub link could not be opened.'))
  socket.addEventListener('close', event => {
    if (ended) return
    ended = true
    handlers.close(event.code, event.reason)
  })
  return {
    send: text => socket.send(text),
    close: (code, reason) => socket.close(code ?? 1000, reason ?? ''),
  }
}

/** Routes the cockpit's socket events to the `HubConnection` handlers that own each socket. */
export function createSocketRouter() {
  const live = new Map<string, SocketHandlers>()
  const finish = (id: string, code: number, reason: string): void => {
    const handlers = live.get(id)
    if (handlers === undefined) return
    live.delete(id)
    handlers.close(code, reason)
  }
  const emit = (_senderId: number, channel: string, payload: unknown): void => {
    if (channel !== COCKPIT_SOCKET_EVENT || typeof payload !== 'object' || payload === null) return
    const event = payload as HubSocketEvent
    const handlers = live.get(event.id)
    if (handlers === undefined) return
    switch (event.type) {
      case 'open': handlers.open(); return
      case 'message': handlers.message(event.data); return
      case 'binary': handlers.binary(); return
      case 'error': handlers.error(); return
      case 'close': finish(event.id, event.code, event.reason); return
    }
  }
  return { live, finish, emit }
}

/** A `SocketFactory` whose sockets the cockpit opens with its saved origin and cookies. The URL is ignored. */
export function createCockpitSocketFactory(cockpit: Pick<HubCockpit, 'handle'>, router: ReturnType<typeof createSocketRouter>): SocketFactory {
  let counter = 0
  return (_url, handlers) => {
    const id = `ts${Date.now().toString(36)}${(counter += 1)}`
    router.live.set(id, handlers)
    void cockpit.handle('socket.open', { id }, SENDER).then(result => {
      if (!result.ok) router.finish(id, 1006, result.message)
    })
    return {
      send: data => {
        void cockpit.handle('socket.send', { id, data }, SENDER).then(result => {
          if (!result.ok) router.finish(id, 1006, result.message)
        })
      },
      close: (code, reason) => {
        void cockpit.handle('socket.close', { id, ...(code === undefined ? {} : { code }), ...(reason === undefined ? {} : { reason }) }, SENDER).then(result => {
          if (!result.ok) router.finish(id, code ?? 1000, reason ?? '')
        })
      },
    }
  }
}

export interface TerminalHubLink {
  readonly connection: HubConnection
  /** Why the last sign-in failed, for the offline banner. */
  readonly offlineReason: () => string | undefined
  readonly dispose: () => void
}

export interface TerminalHubLinkDeps {
  readonly home?: string
  readonly runner?: CliRunner
  readonly http?: HubHttp
  readonly connect?: HubSocketConnector
  readonly storage?: HubCockpitStorage
}

export async function openTerminalHubLink(deps: TerminalHubLinkDeps = {}): Promise<TerminalHubLink | { readonly error: string }> {
  const router = createSocketRouter()
  const cockpit = createHubCockpit({
    runner: deps.runner ?? createCliRunner(process.env, process.cwd()),
    http: deps.http ?? nodeHubHttp,
    connect: deps.connect ?? bunHubSocketConnector,
    storage: deps.storage ?? createTerminalHubStorage(deps.home ?? xerxesHome()),
    emit: router.emit,
    deviceLabel: TERMINAL_DEVICE_LABEL,
  })
  const status = await cockpit.handle('status', {}, SENDER)
  if (!status.ok) {
    cockpit.dispose()
    return { error: status.message }
  }
  const wsUrl = str(rec(status.status).wsUrl)
  if (wsUrl === undefined) {
    cockpit.dispose()
    return { error: NO_HUB_MESSAGE }
  }
  let lastFailure: string | undefined
  const ensureSession = async (): Promise<SessionCheck> => {
    const result = await cockpit.handle('signin', {}, SENDER)
    if (result.ok) {
      lastFailure = undefined
      return 'ok'
    }
    lastFailure = result.message
    return result.denied === true ? 'denied' : 'unavailable'
  }
  const connection = new HubConnection({
    url: wsUrl,
    socketFactory: createCockpitSocketFactory(cockpit, router),
    ensureSession,
    heartbeatMs: HEARTBEAT_MS,
  })
  return {
    connection,
    offlineReason: () => lastFailure,
    dispose: () => {
      connection.close()
      cockpit.dispose()
    },
  }
}
