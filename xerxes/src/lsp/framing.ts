// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export const LSP_MESSAGE_LIMIT = 4 * 1024 * 1024
const decoder = new TextDecoder('utf-8', { fatal: true }), encoder = new TextEncoder()

/** Incremental LSP Content-Length framing; protocol failures are terminal. */
export class LspMessageDecoder {
  private header: number[] = []; private body: Uint8Array | undefined; private bodyOffset = 0; private failed = false
  constructor(private readonly receive: (message: unknown) => void, private readonly maxBytes = LSP_MESSAGE_LIMIT) {
    if (!Number.isSafeInteger(maxBytes) || maxBytes < 1 || maxBytes > LSP_MESSAGE_LIMIT) throw new RangeError('Invalid LSP message limit')
  }
  push(chunk: Uint8Array): void {
    if (this.failed) throw new Error('LSP decoder is closed')
    try {
      for (let offset = 0; offset < chunk.length;) {
        if (!this.body) {
          this.header.push(chunk[offset++]!)
          if (this.header.length > 8192) throw new Error('LSP header exceeds 8192 bytes')
          const n = this.header.length
          if (n < 4 || this.header[n - 4] !== 13 || this.header[n - 3] !== 10 || this.header[n - 2] !== 13 || this.header[n - 1] !== 10) continue
          this.body = new Uint8Array(this.contentLength()); this.header = []; this.bodyOffset = 0
        }
        const count = Math.min(chunk.length - offset, this.body.length - this.bodyOffset)
        this.body.set(chunk.subarray(offset, offset + count), this.bodyOffset); offset += count; this.bodyOffset += count
        if (this.bodyOffset !== this.body.length) continue
        let msg: unknown; try { msg = JSON.parse(decoder.decode(this.body)) } catch { throw new Error('LSP body is not valid UTF-8 JSON') }
        this.body = undefined; this.bodyOffset = 0; this.receive(msg)
      }
    } catch (error) { this.reset(); throw error }
  }
  end(): void {
    if (this.failed) throw new Error('LSP decoder is closed')
    const incomplete = this.header.length > 0 || this.body !== undefined
    this.reset(); if (incomplete) throw new Error('Language server closed with an incomplete LSP message')
  }
  private reset(): void { this.failed = true; this.header = []; this.body = undefined; this.bodyOffset = 0 }
  private contentLength(): number {
    if (this.header.some(b => b > 126 || (b < 32 && b !== 9 && b !== 10 && b !== 13))) throw new Error('LSP headers must use printable ASCII')
    let length: number | undefined, contentType = false
    for (const line of String.fromCharCode(...this.header).slice(0, -4).split('\r\n')) {
      const m = /^([A-Za-z0-9-]+):[ \t]*(.*)$/.exec(line); if (!m) throw new Error('Malformed LSP header')
      const name = m[1]!.toLowerCase(), value = m[2]!.trim()
      if (name === 'content-length') {
        if (length !== undefined || !/^[0-9]+$/.test(value)) throw new Error('Invalid or duplicate LSP Content-Length')
        length = Number(value)
        if (!Number.isSafeInteger(length) || length < 1 || length > this.maxBytes) throw new Error('LSP message exceeds the configured byte limit or is empty')
      } else if (name === 'content-type') {
        if (contentType) throw new Error('Duplicate LSP Content-Type'); contentType = true
        const charset = /(?:^|;)\s*charset\s*=\s*"?([^;"\s]+)"?/i.exec(value)?.[1]?.toLowerCase()
        if (charset && charset !== 'utf-8' && charset !== 'utf8') throw new Error('LSP supports UTF-8 content only')
      }
    }
    if (length === undefined) throw new Error('Missing LSP Content-Length')
    return length
  }
}
export function encodeLspMessage(message: unknown): Uint8Array {
  const json = JSON.stringify(message); if (typeof json !== 'string') throw new Error('LSP message cannot be serialized')
  const body = encoder.encode(json); if (body.length > LSP_MESSAGE_LIMIT) throw new Error('LSP message exceeds the byte limit')
  const header = encoder.encode(`Content-Length: ${body.length}\r\n\r\n`), frame = new Uint8Array(header.length + body.length)
  frame.set(header); frame.set(body, header.length); return frame
}
