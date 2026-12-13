// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { homedir } from 'node:os'
import { join, posix, win32 } from 'node:path'
import { atomicWriteJson } from '../core/atomicFs.js'
import { isWindows } from '../core/hostPlatform.js'
import { version } from '../../package.json' with { type: 'json' }

/** IDE-discovery metadata for the Bun-native `xerxes-acp` executable. */
export const ACP_REGISTRY_METADATA = {
  name: 'xerxes', display_name: 'Xerxes', description: 'Multi-agent coding assistant built on Xerxes-Agents.',
  version, vendor: 'Erfan Zare Chavoshi', license: 'Apache-2.0', homepage: 'https://github.com/erfanzar/Xerxes-Agents',
  distribution: { type: 'command', command: 'xerxes-acp', args: [] },
  capabilities: { streaming: true, tools: true, permissions: true, sessions: true, fork: true, cancel: true, models: true },
} as const

/** Compatibility name retained for callers that used the Python adapter's metadata export. */
export const REGISTRY_METADATA = ACP_REGISTRY_METADATA

export function defaultAcpRegistryDirectory(
  environment: Readonly<Record<string, string | undefined>> = process.env,
  homeDirectory = homedir(),
  platform: NodeJS.Platform = process.platform,
): string {
  // Follow the injected platform joiner (avoid mixed separators when testing win32 on POSIX).
  return isWindows(platform)
    ? win32.join(environment.APPDATA ?? win32.join(homeDirectory, 'AppData', 'Roaming'), 'agent-registry')
    : posix.join(environment.XDG_CONFIG_HOME ?? posix.join(homeDirectory, '.config'), 'agent-registry')
}

/** Write the standard ACP `agent.json` manifest and return its absolute path. */
export async function writeAcpRegistryFile(targetDirectory?: string): Promise<string> {
  const output = join(targetDirectory ?? defaultAcpRegistryDirectory(), 'xerxes', 'agent.json')
  await atomicWriteJson(output, ACP_REGISTRY_METADATA)
  return output
}
