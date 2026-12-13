// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { deflateRawSync, inflateRawSync } from 'node:zlib'

import { errorMessage } from '../../core/parse.js'
import { OfficeZipEntryTooLargeError, UnsupportedOfficeZipError } from './errors.js'
import { normalizeOfficePartName } from './package.js'

const CENTRAL_SIG = 0x0201_4b50, EOCD_SIG = 0x0605_4b50, LOCAL_SIG = 0x0403_4b50, DEFLATE = 8, STORED = 0, VERSION = 20
const ENC = new TextEncoder(), DEC = new TextDecoder()

export interface OfficeZipEntry { readonly data: Uint8Array; readonly name: string }
export interface OfficeZipReader { readonly names: readonly string[]; read(name: string, maxBytes?: number): Uint8Array | undefined }

interface DirEntry { readonly compressedLength: number; readonly crc: number; readonly localOffset: number; readonly method: number; readonly name: string; readonly uncompressedLength: number }
interface PreparedEntry { readonly crc: number; readonly dataLength: number; readonly localOffset: number; readonly method: number; readonly nameBytes: Uint8Array; readonly payload: Uint8Array }

export function createOfficeZip(entries: readonly OfficeZipEntry[]): Uint8Array {
  if (entries.length > 0xffff) throw new UnsupportedOfficeZipError('ZIP64 archives are not supported')
  const prepared: PreparedEntry[] = [], seen = new Set<string>()
  let localCursor = 0, centralLength = 0
  for (const entry of [...entries].sort((a, b) => a.name.localeCompare(b.name))) {
    const name = normalizeOfficePartName(entry.name)
    if (seen.has(name)) throw new UnsupportedOfficeZipError(`ZIP has duplicate entry: ${name}`)
    seen.add(name)
    if (entry.data.byteLength > 0xffff_ffff) throw new UnsupportedOfficeZipError(`ZIP entry is too large: ${name}`)
    const nameBytes = ENC.encode(name)
    if (nameBytes.byteLength > 0xffff) throw new UnsupportedOfficeZipError(`ZIP entry name is too long: ${name}`)
    const compressed = new Uint8Array(deflateRawSync(entry.data))
    const useDeflate = compressed.byteLength < entry.data.byteLength, payload = useDeflate ? compressed : entry.data
    if (payload.byteLength > 0xffff_ffff || localCursor > 0xffff_ffff) throw new UnsupportedOfficeZipError('ZIP64 archives are not supported')
    prepared.push({ crc: Bun.hash.crc32(entry.data) >>> 0, dataLength: entry.data.byteLength, localOffset: localCursor, method: useDeflate ? DEFLATE : STORED, nameBytes, payload })
    localCursor += 30 + nameBytes.byteLength + payload.byteLength
    centralLength += 46 + nameBytes.byteLength
  }
  const centralOffset = localCursor
  if (centralOffset > 0xffff_ffff || centralLength > 0xffff_ffff) throw new UnsupportedOfficeZipError('ZIP64 archives are not supported')
  const output = new Uint8Array(centralOffset + centralLength + 22), view = new DataView(output.buffer)
  let o = 0
  for (const e of prepared) {
    view.setUint32(o, LOCAL_SIG, true); view.setUint16(o + 4, VERSION, true); view.setUint16(o + 8, e.method, true)
    view.setUint32(o + 14, e.crc, true); view.setUint32(o + 18, e.payload.byteLength, true); view.setUint32(o + 22, e.dataLength, true)
    view.setUint16(o + 26, e.nameBytes.byteLength, true)
    o += 30; output.set(e.nameBytes, o); o += e.nameBytes.byteLength; output.set(e.payload, o); o += e.payload.byteLength
  }
  for (const e of prepared) {
    view.setUint32(o, CENTRAL_SIG, true); view.setUint16(o + 4, VERSION, true); view.setUint16(o + 6, VERSION, true)
    view.setUint16(o + 10, e.method, true); view.setUint32(o + 16, e.crc, true); view.setUint32(o + 20, e.payload.byteLength, true)
    view.setUint32(o + 24, e.dataLength, true); view.setUint16(o + 28, e.nameBytes.byteLength, true); view.setUint32(o + 42, e.localOffset, true)
    o += 46; output.set(e.nameBytes, o); o += e.nameBytes.byteLength
  }
  view.setUint32(o, EOCD_SIG, true); view.setUint16(o + 8, prepared.length, true); view.setUint16(o + 10, prepared.length, true)
  view.setUint32(o + 12, centralLength, true); view.setUint32(o + 16, centralOffset, true)
  return output
}

export function readOfficeZip(archive: Uint8Array): ReadonlyMap<string, Uint8Array> {
  const zip = openOfficeZip(archive), entries = new Map<string, Uint8Array>()
  for (const name of zip.names) entries.set(name, zip.read(name)!)
  return entries
}

export function openOfficeZip(archive: Uint8Array): OfficeZipReader {
  const directory = readCentralDirectory(archive), folded = new Map<string, DirEntry>()
  for (const [name, entry] of directory) { const lc = name.toLowerCase(); if (!folded.has(lc)) folded.set(lc, entry) }
  return {
    names: [...directory.keys()],
    read(name, maxBytes) {
      const normalized = normalizeOfficePartName(name)
      const entry = directory.get(normalized) ?? folded.get(normalized.toLowerCase())
      if (entry === undefined) return undefined
      if (maxBytes !== undefined && entry.uncompressedLength > maxBytes) throw new OfficeZipEntryTooLargeError(entry.name, maxBytes)
      const data = readLocalEntry(archive, entry, maxBytes)
      if ((Bun.hash.crc32(data) >>> 0) !== entry.crc) throw new UnsupportedOfficeZipError(`ZIP CRC mismatch for ${entry.name}`)
      return data
    },
  }
}

function readCentralDirectory(archive: Uint8Array): ReadonlyMap<string, DirEntry> {
  const end = findEocd(archive)
  const disk = u16(archive, end + 4), cDisk = u16(archive, end + 6), dEntries = u16(archive, end + 8), total = u16(archive, end + 10)
  const cLen = u32(archive, end + 12), cOff = u32(archive, end + 16)
  if (disk !== 0 || cDisk !== 0 || dEntries !== total) throw new UnsupportedOfficeZipError('Multi-disk ZIP archives are not supported')
  if (cOff + cLen > archive.byteLength) throw new UnsupportedOfficeZipError('ZIP central directory is truncated')
  const entries = new Map<string, DirEntry>()
  for (let i = 0, c = cOff; i < total; i += 1) {
    if (u32(archive, c) !== CENTRAL_SIG) throw new UnsupportedOfficeZipError('Invalid central directory entry')
    const flags = u16(archive, c + 8), method = u16(archive, c + 10), crc = u32(archive, c + 16)
    const compressedLength = u32(archive, c + 20), uncompressedLength = u32(archive, c + 24)
    const nameLen = u16(archive, c + 28), len = 46 + nameLen + u16(archive, c + 30) + u16(archive, c + 32), localOffset = u32(archive, c + 42)
    if (c + len > archive.byteLength) throw new UnsupportedOfficeZipError('ZIP central directory entry is truncated')
    if ((flags & 1) !== 0) throw new UnsupportedOfficeZipError('Encrypted ZIP entries are not supported')
    const name = DEC.decode(archive.subarray(c + 46, c + 46 + nameLen))
    c += len
    if (name.endsWith('/')) continue
    const normalized = normalizeOfficePartName(name)
    if (entries.has(normalized)) throw new UnsupportedOfficeZipError(`ZIP has duplicate entry: ${normalized}`)
    entries.set(normalized, { compressedLength, crc, localOffset, method, name: normalized, uncompressedLength })
  }
  return entries
}

function findEocd(b: Uint8Array): number {
  for (let o = b.byteLength - 22, min = Math.max(0, b.byteLength - 65_557); o >= min; o -= 1) {
    if (b[o] === 0x50 && b[o + 1] === 0x4b && b[o + 2] === 0x05 && b[o + 3] === 0x06) return o
  }
  throw new UnsupportedOfficeZipError('ZIP end-of-central-directory record was not found')
}

function readLocalEntry(archive: Uint8Array, entry: DirEntry, maxBytes?: number): Uint8Array {
  const { localOffset: lo, method, compressedLength, uncompressedLength } = entry
  if (lo + 30 > archive.byteLength || u32(archive, lo) !== LOCAL_SIG) throw new UnsupportedOfficeZipError('ZIP local file header is invalid')
  const start = lo + 30 + u16(archive, lo + 26) + u16(archive, lo + 28), end = start + compressedLength
  if (end > archive.byteLength) throw new UnsupportedOfficeZipError('ZIP entry data is truncated')
  let data: Uint8Array
  if (method === STORED) data = archive.slice(start, end)
  else if (method === DEFLATE) {
    try {
      const slice = archive.subarray(start, end)
      data = new Uint8Array(maxBytes === undefined ? inflateRawSync(slice) : inflateRawSync(slice, { maxOutputLength: Math.max(1, maxBytes) }))
    } catch (error) {
      if (maxBytes !== undefined && typeof error === 'object' && error !== null && 'code' in error && error.code === 'ERR_BUFFER_TOO_LARGE') {
        throw new OfficeZipEntryTooLargeError(entry.name, maxBytes)
      }
      throw new UnsupportedOfficeZipError(`Could not inflate ZIP entry: ${errorMessage(error)}`)
    }
  } else throw new UnsupportedOfficeZipError(`ZIP compression method ${method} is not supported`)
  if (data.byteLength !== uncompressedLength) throw new UnsupportedOfficeZipError('ZIP entry size does not match central directory')
  return data
}

function u16(b: Uint8Array, o: number): number {
  if (o < 0 || o + 2 > b.byteLength) throw new UnsupportedOfficeZipError('ZIP structure is truncated')
  return b[o]! | (b[o + 1]! << 8)
}

function u32(b: Uint8Array, o: number): number {
  if (o < 0 || o + 4 > b.byteLength) throw new UnsupportedOfficeZipError('ZIP structure is truncated')
  return (b[o]! | (b[o + 1]! << 8) | (b[o + 2]! << 16) | (b[o + 3]! << 24)) >>> 0
}
