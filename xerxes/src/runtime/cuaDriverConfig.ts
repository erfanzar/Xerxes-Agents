// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readFileSync } from 'node:fs'
import { isAbsolute, join } from 'node:path'
import { ConfigurationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import { parseLocalOnlyConfig } from './localOnly.js'

/** Shared by the Bun runtime and Electron. Never accept an executable path from setup IPC. */
export const CUA_DRIVER_APP = '/Applications/CuaDriver.app'
export const DEFAULT_CUA_DRIVER = `${CUA_DRIVER_APP}/Contents/MacOS/cua-driver`
export const CUA_DRIVER_AUTO_INSTALL_ENV = 'XERXES_AUTO_INSTALL_CUA_DRIVER'
export const CUA_DRIVER_QUIET_ENV = { CUA_DRIVER_RS_TELEMETRY_ENABLED: 'false', CUA_DRIVER_RS_UPDATE_CHECK: 'false' } as const
const SIGNATURE = 'anchor apple generic and identifier "com.trycua.driver" and certificate leaf[subject.OU] = "YCK386LBJ7"'
export const driverSignatureArgs = (bundle: string): string[] => ['--verify', '--deep', '--strict', `-R=${SIGNATURE}`, bundle]

type Settings = Readonly<Record<string, unknown>>
type Environment = Readonly<Record<string, string | undefined>>
export const computerUseFlag = (environment: Environment): string => environment.XERXES_COMPUTER_USE?.trim().toLowerCase() ?? ''
export const computerUseDisabled = (settings: Settings, environment: Environment = process.env): boolean =>
  settings.computer_use_enabled === false || ['0', 'false', 'no', 'off'].includes(computerUseFlag(environment))

export const SCREEN_CONTROL_FILE = 'superagent-computer-use.json'
/** Whether the owner has turned screen control on. Until then nothing about it is installed or asked for at start. */
export function screenControlOn(home: string): boolean {
  try { const saved: unknown = JSON.parse(readFileSync(join(home, SCREEN_CONTROL_FILE), 'utf8')); return isRecord(saved) && saved.enabled === true } catch { return false }
}

/** Desktop runs outside the daemon, so it must also honor the saved local-only setting itself. */
export const autoSetupCuaDriver = (settings: Settings, environment: Environment): boolean =>
  !computerUseDisabled(settings, environment) && environment.XERXES_CUA_DRIVER === undefined && settings.computer_use_cua_driver === undefined
  && !parseLocalOnlyConfig(settings, environment)

export function resolveCuaDriverPath(settings: Settings, environment: Environment): string {
  const path = environment.XERXES_CUA_DRIVER ?? settings.computer_use_cua_driver ?? DEFAULT_CUA_DRIVER
  if (typeof path !== 'string' || !isAbsolute(path) || path.includes('\0')) {
    throw new ConfigurationError('computer_use_cua_driver', 'must be an absolute CuaDriver executable path')
  }
  return path
}

/** Electron cannot use the Bun installer. Apply the same publisher requirement before running a managed copy. */
export async function checkedCuaDriverPath(settings: Settings, environment: Environment, verify: (args: string[]) => Promise<void>): Promise<string> {
  const path = resolveCuaDriverPath(settings, environment)
  if (path === DEFAULT_CUA_DRIVER) await verify(driverSignatureArgs(CUA_DRIVER_APP))
  return path
}

export type CuaDriverGrants = { readonly accessibility: boolean; readonly screen: boolean } | 'unknown'

/** `permissions status --json` can include log lines. Both grants must be explicit booleans. */
export function parseDriverGrants(text: string): CuaDriverGrants {
  try {
    const v: unknown = JSON.parse(text.slice(text.indexOf('{'), text.lastIndexOf('}') + 1))
    if (!isRecord(v) || typeof v.accessibility !== 'boolean' || typeof v.screen_recording !== 'boolean') return 'unknown'
    return { accessibility: v.accessibility, screen: v.screen_recording && v.screen_recording_capturable !== false }
  } catch { return 'unknown' }
}
