// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { realpathSync } from 'node:fs'
import { homedir } from 'node:os'
import { basename, join, resolve } from 'node:path'

import { controlChannelPath } from '../core/hostPlatform.js'

export interface DaemonPaths {
  readonly pidPath: string
  readonly socketPath: string
}

export function xerxesHome(environment = process.env): string {
  const configured = environment.XERXES_HOME?.trim()
  if (!configured) return join(homedir(), '.xerxes')
  if (configured === '~') return homedir()
  if (configured.startsWith('~/') || configured.startsWith('~\\')) {
    return resolve(homedir(), configured.slice(2))
  }
  return resolve(configured)
}

/**
 * Durable save_memory/search_memory recall databases, one per project. Kept
 * out of `<home>/memory`: AgentMemory walks that tree as its global scope, so
 * a database there was listed, searched as text and leaked across projects.
 */
export function recallMemoryDirectory(home = xerxesHome()): string {
  return join(home, 'recall')
}

export function resolveProjectDirectory(projectDirectory = process.cwd()): string {
  const raw = resolve(projectDirectory)
  try {
    return realpathSync(raw)
  } catch {
    return raw
  }
}

/**
 * Match the TypeScript gateway's per-user control-channel algorithm.
 *
 * POSIX hosts get a Unix socket under the Xerxes home. Windows has no Unix
 * sockets in this position, so the control channel is a named pipe instead —
 * same `node:net` API, different address form. The pid file stays on disk on
 * both, because pipe names are not enumerable the way a directory is.
 *
 * `platform` is a parameter so the Windows branch is reachable from a POSIX test
 * run; `ui/lib/hostPlatform.ts` must derive the identical address.
 */
export function daemonPaths(
  projectDirectory = process.cwd(),
  environment = process.env,
  platform: NodeJS.Platform = process.platform,
): DaemonPaths {
  const digest = 'global-' + createHash('sha256').update(xerxesHome(environment), 'utf8').digest('hex').slice(0, 16)
  const base = join(xerxesHome(environment), 'daemon')
  const configuredSocket = environment.XERXES_DAEMON_SOCKET?.trim()
  return {
    socketPath: configuredSocket || controlChannelPath(base, digest, platform),
    pidPath: join(base, `${digest}.pid`),
  }
}

/** Read-only migration address for an already-running project daemon. */
export function legacyProjectDaemonPaths(
  projectDirectory = process.cwd(),
  environment = process.env,
  platform: NodeJS.Platform = process.platform,
): DaemonPaths {
  const project = resolveProjectDirectory(projectDirectory)
  const digest = createHash('sha256').update(project, 'utf8').digest('hex').slice(0, 16)
  const base = join(xerxesHome(environment), 'daemon', 'projects')
  const configuredSocket = environment.XERXES_DAEMON_SOCKET?.trim()
  return {
    socketPath: configuredSocket || controlChannelPath(base, digest, platform),
    pidPath: join(base, `${digest}.pid`),
  }
}

const POSIX_BUILD_SCOPED_RE = /^(global-[0-9a-f]{16})-([a-zA-Z0-9_-]{1,32})\.sock$/
const WIN_BUILD_SCOPED_RE = /^\\\\\.\\pipe\\xerxes-daemon-(global-[0-9a-f]{16})-([a-zA-Z0-9_-]{1,32})$/i

/**
 * Parse a deterministic per-build fallback daemon socket path
 * (`global-<homeHash16>-<buildTag>.sock` on POSIX or its Windows named-pipe twin).
 * Returns undefined for the primary shared global socket or explicit custom paths.
 */
export function parseBuildScopedDaemonSocket(
  socketPath: string,
): { readonly globalDigest: string; readonly buildTag: string } | undefined {
  const trimmed = socketPath.trim()
  if (!trimmed) return undefined
  const winMatch = WIN_BUILD_SCOPED_RE.exec(trimmed)
  if (winMatch?.[1] && winMatch[2]) {
    return { globalDigest: winMatch[1], buildTag: winMatch[2] }
  }
  const base = basename(trimmed)
  const posixMatch = POSIX_BUILD_SCOPED_RE.exec(base)
  if (posixMatch?.[1] && posixMatch[2]) {
    return { globalDigest: posixMatch[1], buildTag: posixMatch[2] }
  }
  return undefined
}

/** Whether `socketPath` is an isolated build-scoped fallback daemon address. */
export function isBuildScopedDaemonSocket(socketPath: string): boolean {
  return parseBuildScopedDaemonSocket(socketPath) !== undefined
}
