// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export const MAX_SSE_RECORD_CHARS = 10 * 1024 * 1024

export interface SSEEvent {
  readonly data: string
  readonly event: string
  readonly id: string
  readonly retry: number | undefined
}

/** Incrementally parse a Server-Sent Events text stream with single-pass line scanning. */
export class SSEParser {
  private buffer = ''
  private completed: SSEEvent[] = []
  private currentData: string[] = []
  private currentEvent = 'message'
  private currentId = ''
  private currentRecordChars = 0
  private currentRetry: number | undefined
  private readonly maxRecordChars: number

  lastEventId = ''

  constructor(options: { readonly maxRecordChars?: number } = {}) {
    this.maxRecordChars = options.maxRecordChars ?? MAX_SSE_RECORD_CHARS
    if (!Number.isSafeInteger(this.maxRecordChars) || this.maxRecordChars <= 0) {
      throw new RangeError('maxRecordChars must be a positive integer')
    }
  }

  feed(chunk: string): void {
    const buf = this.buffer ? this.buffer + chunk : chunk
    const len = buf.length
    let pos = 0
    while (pos < len) {
      const nl = buf.indexOf('\n', pos)
      const cr = buf.indexOf('\r', pos)
      let end = -1
      let skip = 1
      if (nl >= 0 && (cr < 0 || nl < cr)) {
        end = nl
      } else if (cr >= 0) {
        if (cr === len - 1) break
        end = cr
        skip = buf.charCodeAt(cr + 1) === 10 ? 2 : 1
      } else {
        break
      }
      const lineLen = end - pos + skip
      this.ensureRecordSize(this.currentRecordChars + lineLen)
      this.currentRecordChars += lineLen
      this.handleLine(buf.slice(pos, end))
      pos = end + skip
    }
    this.buffer = pos < len ? buf.slice(pos) : ''
    this.ensureRecordSize(this.currentRecordChars + this.buffer.length)
  }

  drain(): SSEEvent[] {
    if (!this.completed.length) return []
    const completed = this.completed
    this.completed = []
    return completed
  }

  private handleLine(line: string): void {
    if (!line) { this.dispatch(); return }
    if (line.charCodeAt(0) === 58) return
    const sep = line.indexOf(':')
    const field = sep < 0 ? line : line.slice(0, sep)
    const raw = sep < 0 ? '' : line.slice(sep + 1)
    const value = raw.charCodeAt(0) === 32 ? raw.slice(1) : raw
    if (field === 'data') this.currentData.push(value)
    else if (field === 'event') this.currentEvent = value
    else if (field === 'id') this.currentId = value
    else if (field === 'retry') {
      const norm = value.trim()
      if (/^[+-]?\d+$/.test(norm)) { const n = Number(norm); if (Number.isSafeInteger(n)) this.currentRetry = n }
    }
  }

  private dispatch(): void {
    if (this.currentData.length) {
      const event: SSEEvent = { event: this.currentEvent, data: this.currentData.join('\n'), id: this.currentId, retry: this.currentRetry }
      this.completed.push(event)
      if (event.id) this.lastEventId = event.id
    }
    this.currentData = []
    this.currentEvent = 'message'
    this.currentId = ''
    this.currentRetry = undefined
    this.currentRecordChars = 0
  }

  private ensureRecordSize(chars: number): void {
    if (chars > this.maxRecordChars) throw new RangeError(`SSE record exceeded maximum size of ${this.maxRecordChars} characters`)
  }
}

export function* parseSseStream(chunks: Iterable<string>): Generator<SSEEvent> {
  const parser = new SSEParser()
  for (const chunk of chunks) { parser.feed(chunk); yield* parser.drain() }
  parser.feed('\n\n')
  yield* parser.drain()
}
