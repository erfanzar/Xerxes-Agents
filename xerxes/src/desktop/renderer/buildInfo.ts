// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Desktop build identity injected by scripts/buildDesktop.ts and daemon compatibility checks. */

declare const __XERXES_DESKTOP_VERSION__: string
declare const __XERXES_DESKTOP_PROTOCOL__: number
declare const __XERXES_EXPECTED_DAEMON_BUILD_ID__: string

export const DESKTOP_VERSION =
  typeof __XERXES_DESKTOP_VERSION__ === 'string' ? __XERXES_DESKTOP_VERSION__ : '0.10.6'
export const DESKTOP_DAEMON_PROTOCOL =
  typeof __XERXES_DESKTOP_PROTOCOL__ === 'number' ? __XERXES_DESKTOP_PROTOCOL__ : 35
export const EXPECTED_DAEMON_BUILD_ID =
  typeof __XERXES_EXPECTED_DAEMON_BUILD_ID__ === 'string' ? __XERXES_EXPECTED_DAEMON_BUILD_ID__ : ''

export interface DesktopBuildIdentity {
  readonly version: string; readonly protocol: number; readonly expectedDaemonBuildId: string
}

const CURRENT_DESKTOP_BUILD: DesktopBuildIdentity = Object.freeze({
  version: DESKTOP_VERSION, protocol: DESKTOP_DAEMON_PROTOCOL, expectedDaemonBuildId: EXPECTED_DAEMON_BUILD_ID,
})

const strVal = (v: unknown): string => (typeof v === 'string' ? v.trim() : '')
const numVer = (v: string): number[] => (v.trim().replace(/^v/i, '').split('-', 1)[0] ?? '').split('.').map(p => { const n = Number.parseInt(p, 10); return Number.isFinite(n) && n >= 0 ? n : 0 })

function compareVersions(left: string, right: string): number {
  if (!left || !right) return 0
  const a = numVer(left), b = numVer(right)
  for (let i = 0; i < Math.max(a.length, b.length); i += 1) {
    const d = (a[i] ?? 0) - (b[i] ?? 0)
    if (d !== 0) return d < 0 ? -1 : 1
  }
  return 0
}

export function daemonCompatibilityWarning(result: Readonly<Record<string, unknown>>, desktop: DesktopBuildIdentity = CURRENT_DESKTOP_BUILD): string | null {
  const protocol = typeof result.daemon_protocol === 'number' && Number.isFinite(result.daemon_protocol) ? result.daemon_protocol : undefined
  const version = strVal(result.daemon_version) || strVal(result.version)
  const buildId = strVal(result.daemon_build_id)
  const expectedBuildId = strVal(result.desktop_expected_daemon_build_id) || desktop.expectedDaemonBuildId
  if (protocol !== undefined && protocol > desktop.protocol) return 'The app is older than the daemon — update and restart Xerxes.'
  if (protocol === undefined || protocol < desktop.protocol) return 'Daemon is older than the app — restart it.'
  const order = compareVersions(version, desktop.version)
  if (order > 0) return 'The app is older than the daemon — update and restart Xerxes.'
  if (order < 0) return 'Daemon is older than the app — restart it.'
  if (expectedBuildId && (!buildId || buildId !== expectedBuildId)) return 'App and daemon builds differ — restart the daemon, and quit and relaunch the app.'
  return null
}
