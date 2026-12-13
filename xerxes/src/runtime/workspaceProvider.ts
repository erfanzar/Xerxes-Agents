// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { tmpdir } from 'node:os'
import { dirname, join, resolve, sep } from 'node:path'

export type WorkspaceKind = 'local' | 'docker' | 'ssh' | 'daytona' | 'modal'
export interface WorkspaceSpec {
  readonly id: string; readonly kind: WorkspaceKind; readonly image?: string; readonly env?: Readonly<Record<string, string>>
  readonly cpus?: number; readonly memoryMb?: number; readonly workingDir?: string; readonly repository?: string
}
export interface WorkspaceConnection { readonly id: string; readonly kind: WorkspaceKind; readonly workingDir: string; readonly env: Readonly<Record<string, string>> }
export interface WorkspaceExecResult { readonly exitCode: number; readonly stdout: string; readonly stderr: string }
export interface WorkspaceProviderPort {
  readonly kind: WorkspaceKind
  prepare(spec: WorkspaceSpec): Promise<WorkspaceConnection>
  exec(connection: WorkspaceConnection, command: readonly string[]): Promise<WorkspaceExecResult>
  readFile(connection: WorkspaceConnection, path: string): Promise<string>
  writeFile(connection: WorkspaceConnection, path: string, content: string): Promise<void>
  destroy(connection: WorkspaceConnection): Promise<void>
}
export interface WorkspaceProviderRegistryOptions { readonly fallback?: WorkspaceProviderPort }
export interface LocalWorkspaceHostPort {
  readonly spawn: (command: readonly string[], options: { cwd: string; env?: Record<string, string> }) => Promise<WorkspaceExecResult>
  readonly readFile: (path: string) => Promise<string>
  readonly writeFile: (path: string, content: string) => Promise<void>
  readonly mkdir: (path: string) => Promise<void>
}

export class WorkspaceProviderRegistry {
  private readonly providers = new Map<WorkspaceKind, WorkspaceProviderPort>()
  private readonly fallback?: WorkspaceProviderPort

  constructor(options: WorkspaceProviderRegistryOptions = {}) { if (options.fallback !== undefined) this.fallback = options.fallback }
  register(port: WorkspaceProviderPort): void { this.providers.set(port.kind, port) }
  has(kind: WorkspaceKind): boolean { return this.providers.has(kind) || this.fallback !== undefined }
  get(kind: WorkspaceKind): WorkspaceProviderPort {
    const port = this.providers.get(kind) ?? this.fallback
    if (!port) throw new Error(`workspace provider ${kind} is not registered and no fallback is configured`)
    return port
  }
}

export class WorkspacePathEscapeError extends Error {
  constructor(readonly path: string, readonly workingDir: string) {
    super(`path ${JSON.stringify(path)} escapes workspace ${JSON.stringify(workingDir)}`)
    this.name = 'WorkspacePathEscapeError'
  }
}

export const defaultWorkspaceDir = (id: string): string => join(tmpdir(), `xerxes-workspace-${id}`)

export function resolveInsideWorkspace(workingDir: string, path: string): string {
  const root = resolve(workingDir), target = resolve(root, path)
  if (target !== root && !target.startsWith(`${root}${sep}`)) throw new WorkspacePathEscapeError(path, workingDir)
  return target
}

export function createLocalWorkspaceProvider(host: LocalWorkspaceHostPort): WorkspaceProviderPort {
  return {
    kind: 'local',
    async prepare(spec) {
      const workingDir = spec.workingDir ?? defaultWorkspaceDir(spec.id)
      await host.mkdir(workingDir)
      return { id: spec.id, kind: 'local', workingDir, env: spec.env ?? {} }
    },
    exec: async (conn, command) => host.spawn(command, { cwd: conn.workingDir, env: { ...conn.env } }),
    readFile: async (conn, path) => host.readFile(resolveInsideWorkspace(conn.workingDir, path)),
    async writeFile(conn, path, content) {
      const target = resolveInsideWorkspace(conn.workingDir, path)
      await host.mkdir(dirname(target))
      return host.writeFile(target, content)
    },
    async destroy() {},
  }
}
