// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const DAEMON_PROTOCOL_VERSION = 35
const MISSING_SOURCE_MARKER = new TextEncoder().encode('<missing>')
const NULL_SEPARATOR = new Uint8Array([0])
const TEXT_ENCODER = new TextEncoder()

export const DAEMON_FINGERPRINT_FILES = Object.freeze([
  'daemon/fingerprint.ts', 'daemon/server.ts', 'daemon/runtime.ts',
  'bridge/commands.ts', 'streaming/loop.ts', 'context/windowUsage.ts',
] as const)

export interface DaemonSourceReader { readFile(sourceRoot: string, relativePath: string): Promise<Uint8Array | undefined> }
export interface DaemonBuildIdOptions { readonly files?: readonly string[]; readonly sourceReader: DaemonSourceReader; readonly sourceRoot: string }
export interface DaemonBuildIdentityRecord { readonly daemon_build_id: string; readonly daemon_protocol: typeof DAEMON_PROTOCOL_VERSION }

export class DaemonBuildFingerprint {
  readonly buildId: string
  constructor(buildId: string) {
    if (!/^[0-9a-f]{16}$/.test(buildId)) throw new TypeError('daemon build id must be a 16-character lowercase SHA-256 prefix')
    this.buildId = buildId
    Object.freeze(this)
  }
  daemonBuildId(): string { return this.buildId }
  toRecord(): DaemonBuildIdentityRecord { return Object.freeze({ daemon_protocol: DAEMON_PROTOCOL_VERSION, daemon_build_id: this.buildId }) }
}

export async function computeDaemonBuildId(options: DaemonBuildIdOptions): Promise<string> {
  if (typeof options.sourceRoot !== 'string' || !options.sourceRoot.trim()) throw new TypeError('daemon fingerprint sourceRoot must be a non-empty string')
  const files = options.files ?? DAEMON_FINGERPRINT_FILES
  if (!files.length) throw new TypeError('daemon fingerprint must include at least one source file')
  for (const p of files) {
    if (typeof p !== 'string' || !p || p.startsWith('/') || p.startsWith('\\') || p.split('/').some(s => !s || s === '.' || s === '..')) {
      throw new TypeError('daemon fingerprint file paths must be non-empty relative paths without traversal')
    }
  }
  const digest = new Bun.CryptoHasher('sha256')
  for (const relativePath of files) {
    digest.update(TEXT_ENCODER.encode(relativePath))
    digest.update(NULL_SEPARATOR)
    digest.update((await options.sourceReader.readFile(options.sourceRoot, relativePath)) ?? MISSING_SOURCE_MARKER)
    digest.update(NULL_SEPARATOR)
  }
  return digest.digest('hex').slice(0, 16)
}

export const captureDaemonBuildFingerprint = async (options: DaemonBuildIdOptions): Promise<DaemonBuildFingerprint> =>
  new DaemonBuildFingerprint(await computeDaemonBuildId(options))

export const daemonBuildId = computeDaemonBuildId
