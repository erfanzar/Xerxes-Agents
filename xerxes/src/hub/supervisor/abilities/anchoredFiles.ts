// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { dlopen, FFIType, ptr, toArrayBuffer } from 'bun:ffi'
import { closeSync, constants, fstatSync, openSync, read as readFd } from 'node:fs'
import { open } from 'node:fs/promises'
import { isAbsolute } from 'node:path'

export class OversizedObservationFile extends Error {}

let native: ReturnType<typeof loadNative> | undefined
function loadNative() {
  if (process.platform !== 'darwin' && process.platform !== 'linux') throw new Error('Secure descriptor-anchored file host is unavailable on this platform')
  return dlopen(process.platform === 'darwin' ? '/usr/lib/libSystem.B.dylib' : 'libc.so.6', {
    openat: { args: [FFIType.i32, FFIType.ptr, FFIType.i32], returns: FFIType.i32 },
    fdopendir: { args: [FFIType.i32], returns: FFIType.ptr },
    readdir: { args: [FFIType.ptr], returns: FFIType.ptr },
    closedir: { args: [FFIType.ptr], returns: FFIType.i32 },
  })
}

/** Each component is opened relative to an already-open parent, with no symlink following. */
export class AnchoredWorkspaceFiles {
  constructor(private readonly root: string) {}

  private async open(path: string, directory: boolean): Promise<number> {
    native ??= loadNative()
    if (isAbsolute(path) || path.includes('\\') || /[\0\r\n]/.test(path) || path.length > 4096) throw new Error('Invalid anchored path')
    const parts = path === '.' ? [] : path.split('/')
    if (parts.some(p => p === '' || p === '.' || p === '..')) throw new Error('Invalid anchored path')
    if (!isAbsolute(this.root) || this.root.includes('\\') || /[\0\r\n]/.test(this.root)) throw new Error('Invalid workspace anchor root')
    const rootParts = this.root === '/' ? [] : this.root.slice(1).split('/')
    if (rootParts.some(p => p === '' || p === '.' || p === '..')) throw new Error('Workspace anchor root must be canonical')
    const components = [...rootParts, ...parts]
    let fd = openSync('/', constants.O_RDONLY | constants.O_DIRECTORY | constants.O_NOFOLLOW | constants.O_NONBLOCK)
    try {
      for (let i = 0; i < components.length; i++) {
        const isDir = i < rootParts.length || directory || i < components.length - 1
        const next = native.symbols.openat(fd, ptr(Buffer.from(`${components[i]}\0`)), constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK | (isDir ? constants.O_DIRECTORY : 0))
        if (next < 0) throw new Error('Secure workspace anchor refused a symlink or inaccessible component')
        closeSync(fd); fd = next
      }
      return fd
    } catch (error) { closeSync(fd); throw error }
  }

  async read(path: string, offset: number, maxBytes: number) {
    if (!Number.isSafeInteger(offset) || offset < 0 || !Number.isSafeInteger(maxBytes) || maxBytes < 1 || maxBytes > 65536) throw new Error('Invalid anchored read bounds')
    const fd = await this.open(path, false)
    try {
      const info = fstatSync(fd)
      if (!info.isFile() || info.nlink !== 1) throw new Error('Only regular, non-hardlinked anchored files can be read')
      if (info.size > 1024 * 1024) throw new OversizedObservationFile('File exceeds 1 MiB observation limit')
      const bytes = new Uint8Array(maxBytes)
      const count = await new Promise<number>((res, rej) => { readFd(fd, bytes, 0, maxBytes, offset, (err, n) => err ? rej(err) : res(n)) })
      return { bytes: bytes.subarray(0, count), totalBytes: info.size }
    } finally { closeSync(fd) }
  }

  /** Snapshot a single pinned file into a fresh private directory. Never reopen the source by name. */
  async snapshot(path: string, destination: string, maxBytes: number, signal: AbortSignal) {
    const fd = await this.open(path, false)
    try {
      const before = fstatSync(fd)
      if (!before.isFile() || before.nlink !== 1 || !before.size) throw new Error('Expected a non-empty regular file without hard links')
      if (before.size > maxBytes) throw new OversizedObservationFile('Media file too large')
      const file = await open(destination, 'wx', 0o600)
      try {
        const buffer = Buffer.alloc(Math.min(before.size, 256 * 1024))
        let header = Buffer.alloc(0)
        for (let offset = 0; offset < before.size;) {
          signal.throwIfAborted()
          const length = Math.min(buffer.length, before.size - offset)
          const count = await new Promise<number>((res, rej) => { readFd(fd, buffer, 0, length, offset, (err, n) => err ? rej(err) : res(n)) })
          if (count !== length) throw new Error('File changed while reading')
          if (offset === 0) header = Buffer.from(buffer.subarray(0, 32))
          const written = await file.write(buffer, 0, count, offset)
          if (written.bytesWritten !== count) throw new Error('Incomplete file snapshot')
          offset += count
        }
        const after = fstatSync(fd)
        if (after.size !== before.size || after.ctimeMs !== before.ctimeMs || after.nlink !== 1) throw new Error('File changed while reading')
        return { header, size: before.size }
      } finally { await file.close() }
    } finally { closeSync(fd) }
  }

  async list(path: string) {
    const fd = await this.open(path, true)
    native ??= loadNative()
    const dir = native.symbols.fdopendir(fd)
    if (dir === null) { closeSync(fd); throw new Error('Unable to list workspace anchor') }
    const entries: { name: string; kind: 'directory' | 'file' | 'symlink' | 'other' }[] = []
    const darwin = process.platform === 'darwin', nameOffset = darwin ? 21 : 19
    try {
      while (true) {
        const item = native.symbols.readdir(dir)
        if (item === null) break
        const header = new DataView(toArrayBuffer(item, 0, nameOffset))
        const recLen = header.getUint16(16, true)
        if (recLen <= nameOffset || recLen > 4096) throw new Error('Invalid native directory entry')
        const raw = new Uint8Array(toArrayBuffer(item, nameOffset, recLen - nameOffset))
        const end = raw.indexOf(0)
        if (end < 0) throw new Error('Invalid native directory name')
        const name = new TextDecoder('utf-8', { fatal: true }).decode(raw.subarray(0, end))
        if (name === '.' || name === '..') continue
        const type = header.getUint8(darwin ? 20 : 18)
        entries.push({ name, kind: type === 4 ? 'directory' : type === 8 ? 'file' : type === 10 ? 'symlink' : 'other' })
        if (entries.length > 10000) throw new Error('Directory observation exceeds 10000 entries')
      }
      return entries
    } finally { native.symbols.closedir(dir) }
  }
}
