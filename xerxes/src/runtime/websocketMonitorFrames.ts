// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export class WebSocketMonitorProtocolError extends Error { override readonly name = 'WebSocketMonitorProtocolError' }
interface DecoderCallbacks { readonly onText: (text: string) => void; readonly onPing: (payload: Uint8Array) => void; readonly onClose: (code: number, reason: string) => void }

const TEXT_DECODER = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true }), MAX_ALLOWED_MESSAGE_BYTES = 16 * 1024 * 1024
const VALID_OPCODES = new Set([0, 1, 2, 8, 9, 10])
const protoErr = (m: string): WebSocketMonitorProtocolError => new WebSocketMonitorProtocolError(m)
const isValidCloseCode = (c: number): boolean => (c >= 1000 && c <= 1014 && c !== 1004 && c !== 1005 && c !== 1006) || (c >= 3000 && c <= 4999)
const decodeUtf8 = (b: Uint8Array): string => { try { return TEXT_DECODER.decode(b) } catch { throw protoErr('Invalid UTF-8 in WebSocket text or close reason') } }

export class WebSocketMonitorDecoder {
  private readonly callbacks: DecoderCallbacks; private readonly maxMessageBytes: number; private readonly header = new Uint8Array(14)
  private headerBytes = 0; private headerLength = 0; private headerReady = false; private payloadRemaining = 0; private payloadRead = 0; private payloadOpcode = 0
  private payloadKind: 'text' | 'control' | undefined; private payloadBuffer: Uint8Array | undefined; private messageBuffer: Uint8Array | undefined
  private messageLength = 0; private fragmentedOpcode: 1 | undefined; private stopped = false

  constructor(callbacks: DecoderCallbacks, maxMessageBytes = 65_536) {
    if (!Number.isSafeInteger(maxMessageBytes) || maxMessageBytes < 0 || maxMessageBytes > MAX_ALLOWED_MESSAGE_BYTES) throw new RangeError(`maxMessageBytes must be between 0 and ${MAX_ALLOWED_MESSAGE_BYTES}`)
    this.callbacks = callbacks; this.maxMessageBytes = maxMessageBytes
  }

  get bufferedBytes(): number { return this.messageLength + this.headerBytes + this.payloadRead }

  push(chunk: Uint8Array): void {
    if (this.stopped) return
    let off = 0
    try {
      while (off < chunk.byteLength && !this.stopped) {
        if (!this.headerReady && this.headerBytes < 2) {
          const n = Math.min(2 - this.headerBytes, chunk.byteLength - off)
          this.header.set(chunk.subarray(off, off + n), this.headerBytes); this.headerBytes += n; off += n
          if (this.headerBytes < 2) continue
          this.beginHeader()
        }
        if (!this.headerReady && this.headerBytes < this.headerLength) {
          const n = Math.min(this.headerLength - this.headerBytes, chunk.byteLength - off)
          this.header.set(chunk.subarray(off, off + n), this.headerBytes); this.headerBytes += n; off += n
          if (this.headerBytes < this.headerLength) continue
        }
        if (!this.headerReady) { this.finishHeader(); this.headerReady = true }
        if (this.payloadRemaining > 0) {
          const n = Math.min(this.payloadRemaining, chunk.byteLength - off), slice = chunk.subarray(off, off + n)
          if (this.payloadKind === 'control') this.payloadBuffer?.set(slice, this.payloadRead)
          else if (this.payloadKind === 'text') this.messageBuffer?.set(slice, this.messageLength + this.payloadRead)
          this.payloadRemaining -= n; this.payloadRead += n; off += n
          if (this.payloadRemaining > 0) continue
        }
        this.finishFrame()
      }
    } catch (err) { this.close(); if (err instanceof WebSocketMonitorProtocolError) throw err; throw protoErr(String(err)) }
  }

  close(): void { this.stopped = true; this.resetFrame(); this.messageBuffer = undefined; this.messageLength = 0; this.fragmentedOpcode = undefined }

  private resetFrame(): void {
    this.headerBytes = 0; this.headerLength = 0; this.headerReady = false
    this.payloadRemaining = 0; this.payloadRead = 0; this.payloadBuffer = undefined; this.payloadKind = undefined
  }

  private beginHeader(): void {
    const first = this.header[0] ?? 0, second = this.header[1] ?? 0
    if ((first & 0x70) !== 0) throw protoErr('WebSocket extensions are not supported')
    if ((second & 0x80) !== 0) throw protoErr('Masked server frames are invalid')
    const fin = (first & 0x80) !== 0, opcode = first & 0x0f, len = second & 0x7f
    if (!VALID_OPCODES.has(opcode)) throw protoErr(`Invalid WebSocket opcode: ${opcode}`)
    if (opcode >= 8 && (!fin || len > 125)) throw protoErr('Control frames must be final and at most 125 bytes')
    this.payloadOpcode = opcode; this.headerLength = len < 126 ? 2 : len === 126 ? 4 : 10
  }

  private finishHeader(): void {
    const fin = ((this.header[0] ?? 0) & 0x80) !== 0, opcode = this.payloadOpcode, encoded = this.header[1] ?? 0
    let length: number
    if (encoded < 126) length = encoded
    else if (encoded === 126) { length = ((this.header[2] ?? 0) << 8) | (this.header[3] ?? 0); if (length < 126) throw protoErr('Non-minimal WebSocket payload length encoding') }
    else {
      if ((this.header[2] ?? 0) & 0x80) throw protoErr('WebSocket 64-bit payload length has its MSB set')
      let v = 0n; for (let i = 2; i < 10; i++) v = (v << 8n) | BigInt(this.header[i] ?? 0)
      if (v < 65_536n) throw protoErr('Non-minimal WebSocket payload length encoding')
      if (v > BigInt(this.maxMessageBytes)) throw protoErr('WebSocket payload exceeds configured message limit')
      length = Number(v)
    }
    if (opcode >= 8 && length > 125) throw protoErr('Control frame payload exceeds 125 bytes')
    if (opcode === 2) throw protoErr('Binary WebSocket frames are not supported')
    if (opcode === 0 && this.fragmentedOpcode === undefined) throw protoErr('Unexpected WebSocket continuation frame')
    if (opcode === 1 && this.fragmentedOpcode !== undefined) throw protoErr('Nested fragmented WebSocket text message')
    if (opcode === 1 && !fin) this.fragmentedOpcode = 1
    if (opcode === 1 || opcode === 0) {
      if (length > this.maxMessageBytes - this.messageLength) throw protoErr('Fragmented WebSocket text message exceeds configured limit')
      this.payloadKind = 'text'; this.messageBuffer ??= new Uint8Array(this.maxMessageBytes)
    } else if (opcode >= 8) { this.payloadKind = 'control'; this.payloadBuffer = new Uint8Array(length) }
    else this.payloadKind = undefined
    this.payloadRemaining = length; this.payloadRead = 0
  }

  private finishFrame(): void {
    const opcode = this.payloadOpcode, fin = ((this.header[0] ?? 0) & 0x80) !== 0
    if (this.payloadKind === 'text') {
      this.messageLength += this.payloadRead
      if (fin) {
        const text = decodeUtf8(this.messageBuffer?.subarray(0, this.messageLength) ?? new Uint8Array())
        this.messageLength = 0; this.fragmentedOpcode = undefined
        try { this.callbacks.onText(text) } catch (e) { throw protoErr(`Text callback failed: ${String(e)}`) }
      }
    } else if (opcode === 9) {
      try { this.callbacks.onPing(this.payloadBuffer ?? new Uint8Array()) } catch (e) { throw protoErr(`Ping callback failed: ${String(e)}`) }
    } else if (opcode === 8) {
      const p = this.payloadBuffer ?? new Uint8Array(); let code = 1005, reason = ''
      if (p.byteLength === 1) throw protoErr('WebSocket close payload cannot contain one byte')
      if (p.byteLength >= 2) {
        code = ((p[0] ?? 0) << 8) | (p[1] ?? 0)
        if (!isValidCloseCode(code)) throw protoErr(`Invalid WebSocket close code: ${code}`)
        reason = decodeUtf8(p.subarray(2))
      }
      this.close()
      try { this.callbacks.onClose(code, reason) } catch (e) { throw protoErr(`Close callback failed: ${String(e)}`) }
    }
    this.resetFrame()
  }
}
