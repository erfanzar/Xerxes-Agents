// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'
import { realpathSync } from 'node:fs'
import { homedir } from 'node:os'
import { basename, join, resolve } from 'node:path'
import { controlChannelPath } from '../core/hostPlatform.js'

export interface DaemonPaths { readonly pidPath: string; readonly socketPath: string }

const POSIX_BUILD_SCOPED_RE = /^(global-[0-9a-f]{16})-([a-zA-Z0-9_-]{1,32})\.sock$/
const WIN_BUILD_SCOPED_RE = /^\\\\\.\\pipe\\xerxes-daemon-(global-[0-9a-f]{16})-([a-zA-Z0-9_-]{1,32})$/i
const sha16 = (input: string): string => createHash('sha256').update(input, 'utf8').digest('hex').slice(0, 16)
const channelPaths = (base: string, digest: string, env: NodeJS.ProcessEnv, platform: NodeJS.Platform): DaemonPaths =>
  ({ socketPath: env.XERXES_DAEMON_SOCKET?.trim() || controlChannelPath(base, digest, platform), pidPath: join(base, `${digest}.pid`) })

export function xerxesHome(environment = process.env): string {
  const configured = environment.XERXES_HOME?.trim()
  if (!configured) return join(homedir(), '.xerxes')
  if (configured === '~') return homedir()
  return configured.startsWith('~/') || configured.startsWith('~\\') ? resolve(homedir(), configured.slice(2)) : resolve(configured)
}

export const recallMemoryDirectory = (home = xerxesHome()): string => join(home, 'recall')

export function resolveProjectDirectory(projectDirectory = process.cwd()): string {
  const raw = resolve(projectDirectory)
  try { return realpathSync(raw) } catch { return raw }
}

export function daemonPaths(projectDirectory = process.cwd(), environment = process.env, platform: NodeJS.Platform = process.platform): DaemonPaths {
  void projectDirectory
  const home = xerxesHome(environment)
  return channelPaths(join(home, 'daemon'), `global-${sha16(home)}`, environment, platform)
}

export function legacyProjectDaemonPaths(projectDirectory = process.cwd(), environment = process.env, platform: NodeJS.Platform = process.platform): DaemonPaths {
  const home = xerxesHome(environment)
  return channelPaths(join(home, 'daemon', 'projects'), sha16(resolveProjectDirectory(projectDirectory)), environment, platform)
}

export function parseBuildScopedDaemonSocket(socketPath: string): { readonly globalDigest: string; readonly buildTag: string } | undefined {
  const trimmed = socketPath.trim()
  if (!trimmed) return undefined
  const m = WIN_BUILD_SCOPED_RE.exec(trimmed) ?? POSIX_BUILD_SCOPED_RE.exec(basename(trimmed))
  return m?.[1] && m[2] ? { globalDigest: m[1], buildTag: m[2] } : undefined
}

export const isBuildScopedDaemonSocket = (socketPath: string): boolean => parseBuildScopedDaemonSocket(socketPath) !== undefined
