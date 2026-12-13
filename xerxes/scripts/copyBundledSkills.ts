// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { cp, lstat, readdir, rm } from 'node:fs/promises'
import { resolve } from 'node:path'

import { PACKAGE_DIR } from './buildCommon.js'

export const BUNDLED_SKILLS_SOURCE_DIRECTORY = resolve(PACKAGE_DIR, 'skills')
export const BUNDLED_SKILLS_DESTINATION_DIRECTORY = resolve(PACKAGE_DIR, 'dist', 'skills')
export const BUNDLED_AGENTS_SOURCE_DIRECTORY = resolve(PACKAGE_DIR, 'src', 'agents', 'default')
export const BUNDLED_AGENTS_DESTINATION_DIRECTORY = resolve(PACKAGE_DIR, 'dist', 'default')

export interface CopyBundledSkillsOptions { readonly destinationDirectory?: string; readonly sourceDirectory?: string }

async function copyAssetTree(source: string, destination: string): Promise<void> {
  await assertSafeSkillAssets(source)
  await rm(destination, { force: true, recursive: true })
  await cp(source, destination, { recursive: true })
}

/** Copy the native skill asset tree into a distributable runtime directory. */
export async function copyBundledSkills(options: CopyBundledSkillsOptions = {}): Promise<void> {
  await copyAssetTree(options.sourceDirectory ?? BUNDLED_SKILLS_SOURCE_DIRECTORY, options.destinationDirectory ?? BUNDLED_SKILLS_DESTINATION_DIRECTORY)
}

/** Copy built-in YAML agents beside the bundled CLI so discovery is identical after install. */
export async function copyBundledAgents(source = BUNDLED_AGENTS_SOURCE_DIRECTORY, destination = BUNDLED_AGENTS_DESTINATION_DIRECTORY): Promise<void> {
  await copyAssetTree(source, destination)
}

async function assertSafeSkillAssets(directory: string, prefix = ''): Promise<void> {
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const rel = prefix ? `${prefix}/${entry.name}` : entry.name
    const path = resolve(directory, entry.name)
    const meta = await lstat(path)
    if (meta.isSymbolicLink()) throw new Error(`Bundled skill asset must not be a symlink: ${rel}`)
    if (meta.isDirectory()) { await assertSafeSkillAssets(path, rel); continue }
    if (!meta.isFile()) throw new Error(`Bundled skill asset must be a regular file: ${rel}`)
    if ((meta.mode & 0o111) !== 0) throw new Error(`Bundled skill asset must not be executable: ${rel}`)
  }
}

/** Ship the sandbox shim beside the bundle so packaged installs can spawn SandboxedCodeRunner. */
export async function copySandboxShim(): Promise<void> {
  await cp(resolve(PACKAGE_DIR, 'src', 'runtime', 'sandboxShim.ts'), resolve(PACKAGE_DIR, 'dist', 'sandboxShim.ts'))
}

if (import.meta.main) {
  await Promise.all([copyBundledSkills(), copyBundledAgents(), copySandboxShim()])
}
