// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ServerWebSocket } from 'bun'
import type { AuthenticatedContext, HubHttpRequestInfo, HubIdentityPort } from '../identityPort.js'
import { VoiceBudget } from './budgets.js'
import type { VoiceRuntimeConfig } from './config.js'
import { VOICE_LIMITS, VOICE_PATH } from './protocol.js'
import { VoiceSession, type VoiceTransport } from './session.js'
import { SpeakerLeases } from './speakerLease.js'
import { ExactlyOnceSubmitter, type SupervisorVoiceBridge } from './supervisorBridge.js'

export interface VoiceSocketData { readonly kind: 'voice'; readonly context: AuthenticatedContext; session?: VoiceSession | undefined }
export const voiceSocketData = (context: AuthenticatedContext): VoiceSocketData => ({ kind: 'voice', context })

export interface HubVoiceRouteOptions {
  readonly identity: HubIdentityPort; readonly supervisor: SupervisorVoiceBridge; readonly config: VoiceRuntimeConfig
  readonly clock?: () => number; readonly maxConnections?: number; readonly maxConnectionsPerPrincipal?: number
  readonly tickMs?: number; readonly onError?: (error: unknown, context: string) => void
}
export interface HubVoiceRoute {
  readonly path: typeof VOICE_PATH
  readonly limits: { readonly maxPayloadLength: number; readonly backpressureLimit: number; readonly idleTimeout: number }
  readonly sessionCount: number
  authenticateUpgrade(request: Request, info: HubHttpRequestInfo): Promise<AuthenticatedContext | null>
  readonly websocket: { open(ws: ServerWebSocket<VoiceSocketData>): void; message(ws: ServerWebSocket<VoiceSocketData>, message: string | Buffer): void; close(ws: ServerWebSocket<VoiceSocketData>, code: number, reason: string): void }
  close(): void
}

/** Mounts the `/api/hub/v1/voice` WebSocket endpoint into the Hub's `Bun.serve`. */
export function createHubVoiceRoute(options: HubVoiceRouteOptions): HubVoiceRoute {
  const clock = options.clock ?? Date.now, { settings } = options.config, sessions = new Set<VoiceSession>()
  const budget = new VoiceBudget({ clock, limits: { ...(settings.maxSessionUsd === undefined ? {} : { maxSessionUsd: settings.maxSessionUsd }), ...(settings.maxDailyUserUsd === undefined ? {} : { maxDailyUserUsd: settings.maxDailyUserUsd }) } })
  const leases = new SpeakerLeases({ ttlMs: VOICE_LIMITS.leaseTtlMs, clock }), submitter = new ExactlyOnceSubmitter(options.supervisor)
  const maxConnections = options.maxConnections ?? 64, maxPerPrincipal = options.maxConnectionsPerPrincipal ?? 4
  let closed = false
  const report = (error: unknown, context: string): void => options.onError?.(error, context)

  const offRevoked = options.identity.onRevoked(ev => {
    for (const s of sessions) {
      if (ev.browserSessionId !== undefined ? s.browserSessionId === ev.browserSessionId : s.principalId === ev.principalId && (ev.deviceId === undefined || s.deviceId === ev.deviceId)) {
        s.end('access revoked', 1008)
      }
    }
  })

  const timer = setInterval(() => { for (const s of sessions) { try { s.tick() } catch (e) { report(e, 'voice tick') } } }, options.tickMs ?? 1000)
  timer.unref?.()

  const transportFor = (ws: ServerWebSocket<VoiceSocketData>): VoiceTransport => ({
    sendText: t => ws.readyState === 1 && ws.send(t) !== 0,
    sendBinary: b => ws.readyState === 1 && ws.send(b) !== 0,
    bufferedAmount: () => ws.getBufferedAmount(),
    close: (code, reason) => { try { ws.close(code, reason) } catch (e) { report(e, 'close voice socket') } },
  })

  return {
    path: VOICE_PATH,
    limits: { maxPayloadLength: VOICE_LIMITS.headerBytes + VOICE_LIMITS.maxFramePayloadBytes + 1024, backpressureLimit: VOICE_LIMITS.maxBufferedBytes, idleTimeout: 120 },
    get sessionCount() { return sessions.size },

    async authenticateUpgrade(request, info) {
      if (closed || new URL(request.url).pathname !== VOICE_PATH) return null
      const ctx = await options.identity.authenticate(info)
      return ctx !== null && ctx.principal.kind === 'user' ? ctx : null
    },

    websocket: {
      open(ws) {
        if (closed) { ws.close(1001, 'Hub shutting down'); return }
        const context = ws.data.context
        let own = 0
        for (const s of sessions) if (s.principalId === context.principal.id) own += 1
        if (sessions.size >= maxConnections || own >= maxPerPrincipal) { ws.close(1013, 'too many voice connections'); return }
        const session = new VoiceSession({ id: crypto.randomUUID(), context, config: options.config, supervisor: options.supervisor, submitter, leases, budget, clock, transport: transportFor(ws), onError: report })
        ws.data.session = session; sessions.add(session)
      },
      message(ws, message) {
        const s = ws.data.session; if (s === undefined) return
        if (typeof message === 'string') s.handleText(message).catch(e => report(e, 'voice message'))
        else s.handleBinary(message)
      },
      close(ws) { const s = ws.data.session; if (s === undefined) return; sessions.delete(s); s.dispose(); ws.data.session = undefined },
    },

    close() {
      if (closed) return
      closed = true; clearInterval(timer); offRevoked()
      for (const s of sessions) s.end('Hub shutting down', 1001)
      sessions.clear()
    },
  }
}
