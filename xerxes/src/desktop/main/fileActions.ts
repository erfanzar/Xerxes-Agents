// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Fail-closed workspace file open/reveal actions for Electron main and VS Code host. */

import { realpath, stat } from 'node:fs/promises'
import { extname, isAbsolute, relative, resolve, sep } from 'node:path'

import { isMadeFileType } from '../../client/madeFiles.js'
import type { FileActionRequest, FileActionResult } from '../fileActionShared.js'

export interface FileActionPort {
  openPath(path: string): Promise<string>
  showItemInFolder(path: string): void | Promise<void>
}

const LAUNCHABLE = new Set([
  '.app', '.command', '.tool', '.terminal', '.workflow', '.action', '.scpt', '.scptd', '.applescript', '.osax',
  '.pkg', '.mpkg', '.dmg', '.prefpane', '.kext', '.webloc', '.inetloc', '.fileloc', '.url', '.desktop', '.appimage',
  '.sh', '.bash', '.zsh', '.csh', '.ksh', '.fish', '.py', '.pyw', '.pyc', '.rb', '.pl', '.php', '.lua', '.jar',
  '.exe', '.com', '.bat', '.cmd', '.ps1', '.psm1', '.vbs', '.vbe', '.js', '.jse', '.wsf', '.wsh', '.hta', '.msi', '.msp', '.lnk', '.scr', '.cpl', '.reg',
  '.deb', '.rpm', '.run', '.bin',
])
const DOCUMENTS = new Set([
  '.pdf', '.csv', '.tsv', '.txt', '.md', '.json', '.xml', '.yaml', '.yml', '.log', '.rtf', '.html', '.htm',
  '.doc', '.docx', '.xls', '.xlsx', '.xlsm', '.ppt', '.pptx', '.odt', '.ods', '.odp', '.pages', '.numbers', '.key',
  '.png', '.jpg', '.jpeg', '.gif', '.webp', '.svg', '.heic', '.tif', '.tiff', '.bmp',
  '.mp3', '.m4a', '.wav', '.mp4', '.mov', '.zip',
])

const escapes = (root: string, target: string, allowRoot = false): boolean => {
  const inside = relative(root, target)
  return !inside ? !allowRoot : isAbsolute(inside) || inside.split(sep)[0] === '..'
}

function reasonOf(error: unknown): string {
  const code = typeof error === 'object' && error !== null && 'code' in error ? error.code : undefined
  if (code === 'ENOENT' || code === 'ENOTDIR') return 'the file no longer exists'
  return code === 'EACCES' || code === 'EPERM' ? 'permission to read the file was denied' : 'the file could not be found'
}

export function isLaunchable(path: string, mode: number): boolean {
  const ext = extname(path).toLowerCase()
  return LAUNCHABLE.has(ext) || (process.platform !== 'win32' && (mode & 0o111) !== 0 && !DOCUMENTS.has(ext))
}

export async function performFileAction(request: FileActionRequest, port: FileActionPort): Promise<FileActionResult> {
  let target: string, mode: number
  try {
    const root = await realpath(request.cwd)
    target = await realpath(resolve(root, request.path))
    // A reply can save a document where the person asked, such as their Desktop, and its card opens it from there.
    const elsewhere = isAbsolute(request.path) && isMadeFileType(target)
    if (!elsewhere && escapes(root, target, request.action === 'reveal')) return { ok: false, error: 'Only files inside this task’s folder can be opened from here.' }
    const info = await stat(target)
    if (request.action === 'reveal') {
      if (!info.isFile() && !info.isDirectory()) return { ok: false, error: 'Only files or folders can be shown from here.' }
    } else if (!info.isFile()) return { ok: false, error: 'Only files can be opened from here.' }
    mode = info.mode
  } catch (error) {
    return { ok: false, error: `Could not find the file: ${reasonOf(error)}.` }
  }
  if (request.action === 'reveal') { await port.showItemInFolder(target); return { ok: true } }
  if (isLaunchable(target, mode)) return { ok: false, error: 'This file can run as a program, so Xerxes does not open it. Use Show in Finder and open it yourself if you trust it.' }
  const failure = await port.openPath(target)
  return failure ? { ok: false, error: `The file could not be opened: ${failure}` } : { ok: true }
}
