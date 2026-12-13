// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { lstat, mkdir, readdir, readFile, realpath, rm, stat, writeFile } from 'node:fs/promises'
import { dirname, relative, resolve, sep } from 'node:path'

import { isMissingFileError } from '../../core/atomicFs.js'
import { requiredText } from '../../core/parse.js'
import { OfficePackageError, OfficePackagePartNotFoundError } from './errors.js'

const ENC = new TextEncoder(), DEC = new TextDecoder(), DRIVE_RE = /^[A-Za-z]:/

export interface OfficePackagePort {
  deletePart(partName: string): Promise<void>; hasPart(partName: string): Promise<boolean>
  listParts(): Promise<readonly string[]>; readBytes(partName: string): Promise<Uint8Array>
  readText(partName: string): Promise<string>; writeBytes(partName: string, contents: Uint8Array): Promise<void>
  writeText(partName: string, contents: string): Promise<void>
}
export interface OfficeBinaryOutputPort { writeBytes(path: string, contents: Uint8Array): Promise<void> }

export class BunOfficePackageDirectory implements OfficePackagePort {
  readonly rootDirectory: string
  private readonly resolvedRoot: string

  constructor(rootDirectory: string) {
    requiredText(rootDirectory, 'rootDirectory')
    this.rootDirectory = rootDirectory; this.resolvedRoot = resolve(rootDirectory)
  }

  async deletePart(partName: string): Promise<void> { await rm(await this.containedPartPath(partName), { force: true }) }
  async hasPart(partName: string): Promise<boolean> {
    try { return (await stat(await this.containedPartPath(partName))).isFile() }
    catch (error) { if (isMissingFileError(error)) return false; throw error }
  }
  async listParts(): Promise<readonly string[]> {
    try { return await collectParts(this.resolvedRoot, this.resolvedRoot) }
    catch (error) { if (isMissingFileError(error)) return []; throw error }
  }
  async readBytes(partName: string): Promise<Uint8Array> {
    try { return new Uint8Array(await readFile(await this.containedPartPath(partName))) }
    catch (error) { if (isMissingFileError(error)) throw new OfficePackagePartNotFoundError(normalizeOfficePartName(partName)); throw error }
  }
  async readText(partName: string): Promise<string> { return DEC.decode(await this.readBytes(partName)) }
  async writeBytes(partName: string, contents: Uint8Array): Promise<void> {
    const partPath = await this.containedPartPath(partName)
    await mkdir(dirname(partPath), { recursive: true }); await writeFile(partPath, contents)
  }
  async writeText(partName: string, contents: string): Promise<void> {
    if (typeof contents !== 'string') throw new TypeError('contents must be a string')
    await this.writeBytes(partName, ENC.encode(contents))
  }

  private async containedPartPath(partName: string): Promise<string> {
    const normalized = normalizeOfficePartName(partName), segments = normalized.split('/')
    const lexicalPath = resolve(this.resolvedRoot, ...segments)
    if (!isInside(lexicalPath, this.resolvedRoot)) throw new OfficePackageError(`Office part escapes package root: ${partName}`)
    let realRoot: string | undefined
    try { realRoot = await realpath(this.resolvedRoot) } catch (error) { if (!isMissingFileError(error)) throw error }
    let current = this.resolvedRoot
    for (const seg of segments) {
      current = resolve(current, seg)
      try {
        if ((await lstat(current)).isSymbolicLink()) throw new OfficePackageError(`Office package symlinks are not supported: ${partName}`)
        if (realRoot !== undefined && !isInside(await realpath(current), realRoot)) throw new OfficePackageError(`Office part escapes package root: ${partName}`)
      } catch (error) { if (isMissingFileError(error)) break; throw error }
    }
    return lexicalPath
  }
}

export const bunOfficeFileOutput: OfficeBinaryOutputPort = {
  async writeBytes(path: string, contents: Uint8Array): Promise<void> {
    requiredText(path, 'output path')
    const out = resolve(path); await mkdir(dirname(out), { recursive: true }); await writeFile(out, contents)
  },
}

export function normalizeOfficePartName(partName: string): string {
  if (typeof partName !== 'string' || !partName.trim()) throw new TypeError('Office part name must be a non-empty string')
  const parts: string[] = []
  for (const seg of partName.replaceAll('\\', '/').replace(/^\/+/, '').split('/')) {
    if (!seg || seg === '.') continue
    if (seg === '..') { if (!parts.length) throw new OfficePackageError(`Office part escapes package root: ${partName}`); parts.pop(); continue }
    if (seg.includes('\0')) throw new OfficePackageError('Office part name contains a NUL byte')
    if (DRIVE_RE.test(seg)) throw new OfficePackageError(`Office part escapes package root: ${partName}`)
    parts.push(seg)
  }
  if (!parts.length) throw new TypeError('Office part name must identify a file')
  return parts.join('/')
}

export function joinOfficePartName(directory: string, target: string): string {
  if (typeof target !== 'string' || !target.trim()) throw new TypeError('target must be a non-empty string')
  return normalizeOfficePartName(target.startsWith('/') ? target : directory ? `${directory}/${target}` : target)
}

export const officePartDirectory = (partName: string): string => { const n = normalizeOfficePartName(partName), i = n.lastIndexOf('/'); return i < 0 ? '' : n.slice(0, i) }
export const officePartBasename = (partName: string): string => { const n = normalizeOfficePartName(partName); return n.slice(n.lastIndexOf('/') + 1) }

export function relationshipTargetPartName(relationshipPartName: string, target: string): string {
  const segments = normalizeOfficePartName(relationshipPartName).split('/'), relsIndex = segments.lastIndexOf('_rels')
  if (relsIndex < 0 || relsIndex !== segments.length - 2 || !segments.at(-1)?.endsWith('.rels')) {
    throw new OfficePackageError(`Invalid OOXML relationship part: ${relationshipPartName}`)
  }
  return joinOfficePartName(segments.slice(0, relsIndex).join('/'), target)
}

async function collectParts(root: string, directory: string): Promise<string[]> {
  const results: string[] = []
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const path = resolve(directory, entry.name)
    if (entry.isDirectory()) results.push(...await collectParts(root, path))
    else if (entry.isFile()) results.push(normalizeOfficePartName(relative(root, path).split(sep).join('/')))
  }
  return results.sort()
}

const isInside = (path: string, root: string): boolean => path === root || path.startsWith(`${root}${sep}`)
