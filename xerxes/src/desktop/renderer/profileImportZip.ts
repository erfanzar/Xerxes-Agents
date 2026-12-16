// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

// Read only ChatGPT's conversations*.json members. Never materialize paths, open
// attachments, recursively unpack archives or trust declared sizes during inflate.
export const JSON_BYTES = 64 * 1024 * 1024
export const MAX_PARTS = 64
export class ProfileImportError extends Error {}

export async function yieldImport(signal: AbortSignal) {
  signal.throwIfAborted()
  await new Promise<void>(resolve => setTimeout(resolve, 0))
  signal.throwIfAborted()
}

function check(ok: boolean): asserts ok {
  if (!ok) throw new ProfileImportError('Invalid or unsupported ZIP. Choose the extracted conversations JSON files instead.')
}

async function view(file: Blob, start: number, size: number, signal: AbortSignal) {
  signal.throwIfAborted()
  check(start >= 0 && start + size <= file.size)
  const data = await file.slice(start, start + size).arrayBuffer()
  signal.throwIfAborted()
  check(data.byteLength === size)
  return new DataView(data)
}

const u16 = (v: DataView, offset: number) => v.getUint16(offset, true)
const u32 = (v: DataView, offset: number) => v.getUint32(offset, true)
const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true })
const crcTable = Uint32Array.from({ length: 256 }, (_, value) => {
  for (let bit = 0; bit < 8; bit++) value = (value >>> 1) ^ ((value & 1) ? 0xedb88320 : 0)
  return value
})

interface Member {
  name: string
  offset: number
  flags: number
  method: number
  compressed: number
  size: number
  crc: number
}

async function unpack(input: Blob, entry: Member, signal: AbortSignal) {
  // Bound compressed chunks too: a single deflate write may enqueue many
  // megabytes of output before the consumer gets a chance to check its size.
  let position = 0
  const stream = new ReadableStream<Uint8Array<ArrayBuffer>>({
    async pull(controller) {
      signal.throwIfAborted()
      if (position === input.size) return controller.close()
      const chunk = await input.slice(position, position + 8192).arrayBuffer()
      check(chunk.byteLength > 0)
      position += chunk.byteLength
      controller.enqueue(new Uint8Array(chunk))
    },
  })
  const reader = (entry.method === 8 ? stream.pipeThrough(new DecompressionStream('deflate-raw')) : stream).getReader()
  const output = new Uint8Array(entry.size)
  let offset = 0, crc = -1, nextYield = 1024 * 1024
  try {
    while (true) {
      signal.throwIfAborted()
      const { value, done } = await reader.read()
      if (done) break
      check(offset + value.length <= entry.size)
      output.set(value, offset)
      for (let i = 0; i < value.length; i++) crc = (crc >>> 8) ^ crcTable[(crc ^ value[i]!) & 255]!
      offset += value.length
      if (offset >= nextYield) {
        await yieldImport(signal)
        nextYield = offset + 1024 * 1024
      }
    }
  } finally {
    await reader.cancel()
  }
  check(offset === entry.size && ((~crc) >>> 0) === entry.crc)
  return output
}

export async function* conversationParts(file: Blob, signal: AbortSignal) {
  if (file.size > 512 * 1024 * 1024) throw new ProfileImportError('ZIP exceeds 512 MiB. Extract just the conversations JSON files first.')
  const tailSize = Math.min(file.size, 65535 + 22)
  const tail = await view(file, file.size - tailSize, tailSize, signal)
  let end = tailSize - 22
  while (end >= 0 && (u32(tail, end) !== 0x06054b50 || end + 22 + u16(tail, end + 20) !== tailSize)) end--
  check(end >= 0 && u32(tail, end + 4) === 0)
  const count = u16(tail, end + 10), length = u32(tail, end + 12), start = u32(tail, end + 16)
  check(count === u16(tail, end + 8) && count <= 20_000 && length <= 4 * 1024 * 1024 && start + length === file.size - tailSize + end)
  const directory = await view(file, start, length, signal)
  const names = new Set<string>()
  const members: Member[] = []
  let cursor = 0, total = 0, packed = 0
  for (let i = 0; i < count; i++) {
    if (i % 1024 === 0) await yieldImport(signal)
    check(cursor + 46 <= length && u32(directory, cursor) === 0x02014b50 && u16(directory, cursor + 34) === 0)
    const n = u16(directory, cursor + 28), flags = u16(directory, cursor + 8), method = u16(directory, cursor + 10)
    check(n > 0 && n <= 1024 && cursor + 46 + n <= length && (flags & ~0x080e) === 0)
    const name = decoder.decode(new Uint8Array(directory.buffer, cursor + 46, n))
    check(!/[\\:\x00-\x1f]/.test(name) && !name.startsWith('/') && !name.includes('//') && !/(^|\/)\.{1,2}(\/|$)/.test(name))
    check(!names.has(name.toLowerCase()))
    names.add(name.toLowerCase())
    if (/(^|\/)conversations(?:[-_]\d+)?\.json$/i.test(name)) {
      const compressed = u32(directory, cursor + 20), size = u32(directory, cursor + 24)
      check((method === 8 || (method === 0 && size === compressed)) && size > 0 && compressed > 0)
      total += size
      packed += compressed
      if (members.length >= MAX_PARTS || total > JSON_BYTES || packed > JSON_BYTES) throw new ProfileImportError('Choose up to 64 extracted JSON files totaling at most 64 MiB per import.')
      members.push({ name, method, flags, compressed, size, offset: u32(directory, cursor + 42), crc: u32(directory, cursor + 16) })
    }
    cursor += 46 + n + u16(directory, cursor + 30) + u16(directory, cursor + 32)
  }
  check(cursor === length)
  if (!members.length) throw new ProfileImportError('No conversations.json or numbered conversations files in this ZIP.')
  let previousEnd = 0
  for (const entry of members.sort((a, b) => a.offset - b.offset)) {
    check(entry.offset >= previousEnd)
    const local = await view(file, entry.offset, 30, signal)
    check(u32(local, 0) === 0x04034b50 && u16(local, 6) === entry.flags && u16(local, 8) === entry.method)
    if (!(entry.flags & 8)) check(u32(local, 14) === entry.crc && u32(local, 18) === entry.compressed && u32(local, 22) === entry.size)
    const n = u16(local, 26), data = entry.offset + 30 + n + u16(local, 28)
    previousEnd = data + entry.compressed
    check(n <= 1024 && previousEnd <= start && decoder.decode(await view(file, entry.offset + 30, n, signal)) === entry.name)
    yield await unpack(file.slice(data, previousEnd), entry, signal)
  }
}
