// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const ACP_PERMISSION_MODES = ['accept-all', 'auto', 'manual'] as const
export type AcpPermissionMode = (typeof ACP_PERMISSION_MODES)[number]

export interface AcpCommandOptions {
  readonly help: boolean
  readonly permissionMode: AcpPermissionMode | undefined
  readonly projectDirectory: string | undefined
  readonly writeRegistry: boolean
}

export const ACP_HELP = `Xerxes Agent Client Protocol server over stdio JSON-RPC.

Usage:
  xerxes acp [--project-dir <directory>] [--permission-mode <accept-all|auto|manual>]
  xerxes acp --write-registry
  xerxes-acp [--permission-mode <accept-all|auto|manual>]
  xerxes-acp --write-registry

Options:
  --write-registry               Write the ACP discovery manifest and exit.
  --permission-mode <mode>       Default tool-approval mode (default: runtime.permission_mode,
                                 else auto).
  --project-dir <directory>      Workspace used to load local Xerxes configuration.
`

/** Parse the public ACP launcher flags without starting a provider-backed runtime. */
export function parseAcpCommandOptions(args: readonly string[]): AcpCommandOptions {
  let help = false, writeRegistry = false, permissionMode: AcpPermissionMode | undefined, projectDirectory: string | undefined
  const reqVal = (index: number, option: string): string => {
    const value = args[index + 1]
    if (!value || value.startsWith('-')) throw new Error(`${option} requires a value`)
    return value
  }
  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i]!
    if (arg === '--help' || arg === '-h') help = true
    else if (arg === '--write-registry') writeRegistry = true
    else if (arg === '--permission-mode') {
      const val = reqVal(i++, arg)
      if (!(ACP_PERMISSION_MODES as readonly string[]).includes(val)) throw new Error(`--permission-mode must be one of: ${ACP_PERMISSION_MODES.join(', ')}`)
      permissionMode = val as AcpPermissionMode
    } else if (arg === '--project-dir') projectDirectory = reqVal(i++, arg)
    else throw new Error(`Unknown ACP option: ${arg}`)
  }
  return Object.freeze({ help, permissionMode, projectDirectory, writeRegistry })
}
