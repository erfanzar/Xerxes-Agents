// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type ThinkingPart = { readonly text: string; readonly type: 'text' | 'thinking' }

export interface ThinkingStreamParser {
  process(chunk: string): readonly ThinkingPart[]
}

const OPEN_TAGS = ['<think>', '<thinking>'] as const
const CLOSE_TAGS = ['</think>', '</thinking>'] as const
const MAX_OPEN_TAIL = 9
const MAX_CLOSE_TAIL = 10

/** Incrementally split `<think>` / `<thinking>` tags across arbitrary stream chunks. */
export class ThinkingParser implements ThinkingStreamParser {
  private buffer = ''
  private inThinking = false
  private thinkingBuffer = ''
  private openTag = ''
  private openedAtLineStart = false
  private lineBlank = true
  private lastChar = ''

  process(chunk: string): ThinkingPart[] {
    if (!this.inThinking && !this.buffer && chunk && !chunk.includes('<')) {
      const nl = chunk.lastIndexOf('\n')
      this.lineBlank = (nl >= 0 || this.lineBlank) && !(nl < 0 ? chunk : chunk.slice(nl + 1)).trim()
      this.lastChar = chunk[chunk.length - 1]!
      return [{ type: 'text', text: chunk }]
    }
    const events: ThinkingPart[] = []
    this.buffer += chunk
    const finalFlush = !chunk

    while (this.buffer) {
      if (!this.inThinking) {
        const [index, tag] = findAny(this.buffer, OPEN_TAGS)
        if (index < 0) {
          const hold = finalFlush ? 0 : partialTail(this.buffer, OPEN_TAGS, MAX_OPEN_TAIL)
          this.text(events, hold ? this.buffer.slice(0, -hold) : this.buffer)
          this.buffer = hold ? this.buffer.slice(-hold) : ''
          break
        }
        const after = this.buffer[index + tag.length]
        if (after === undefined && !finalFlush) {
          this.text(events, this.buffer.slice(0, index))
          this.buffer = this.buffer.slice(index)
          break
        }
        const before = index > 0 ? this.buffer[index - 1] : this.lastChar
        if (before === '`' || after === '`') {
          this.text(events, this.buffer.slice(0, index + tag.length))
          this.buffer = this.buffer.slice(index + tag.length)
          continue
        }
        this.text(events, this.buffer.slice(0, index))
        this.buffer = this.buffer.slice(index + tag.length)
        this.inThinking = true
        this.openTag = tag
        this.openedAtLineStart = this.lineBlank
        this.thinkingBuffer = ''
        continue
      }

      const [index, tag] = findAny(this.buffer, CLOSE_TAGS)
      if (index < 0) {
        const hold = finalFlush ? 0 : partialTail(this.buffer, CLOSE_TAGS, MAX_CLOSE_TAIL)
        this.thinkingBuffer += hold ? this.buffer.slice(0, -hold) : this.buffer
        this.buffer = hold ? this.buffer.slice(-hold) : ''
        break
      }
      const after = this.buffer[index + tag.length]
      if (after === undefined && !finalFlush) {
        if (index > 0) this.thinkingBuffer += this.buffer.slice(0, index)
        this.buffer = this.buffer.slice(index)
        break
      }
      const before = index > 0 ? this.buffer[index - 1] : this.thinkingBuffer.at(-1)
      if (before === '`' || after === '`') {
        this.thinkingBuffer += this.buffer.slice(0, index + tag.length)
        this.buffer = this.buffer.slice(index + tag.length)
        continue
      }
      if (index > 0) this.thinkingBuffer += this.buffer.slice(0, index)
      this.buffer = this.buffer.slice(index + tag.length)
      this.inThinking = false
      if (this.thinkingBuffer) {
        events.push({ type: 'thinking', text: this.thinkingBuffer })
        this.thinkingBuffer = ''
      }
    }

    if (finalFlush && this.inThinking) {
      if (this.openedAtLineStart) {
        if (this.thinkingBuffer) events.push({ type: 'thinking', text: this.thinkingBuffer })
      } else {
        this.text(events, this.openTag + this.thinkingBuffer)
      }
      this.thinkingBuffer = ''
      this.inThinking = false
    }
    return events
  }

  private text(events: ThinkingPart[], text: string): void {
    if (!text) return
    events.push({ type: 'text', text })
    const nl = text.lastIndexOf('\n')
    this.lineBlank = (nl >= 0 || this.lineBlank) && !(nl < 0 ? text : text.slice(nl + 1)).trim()
    this.lastChar = text[text.length - 1]!
  }
}

function findAny(value: string, tags: readonly string[]): readonly [number, string] {
  let earliest = -1
  let matched = ''
  for (let i = 0; i < tags.length; i += 1) {
    const tag = tags[i]!
    const index = value.indexOf(tag)
    if (index >= 0 && (earliest < 0 || index < earliest)) { earliest = index; matched = tag }
  }
  return [earliest, matched]
}

function partialTail(value: string, tags: readonly string[], maxTail: number): number {
  const lt = value.lastIndexOf('<')
  if (lt < 0 || value.length - lt > maxTail) return 0
  const suffix = value.slice(lt)
  for (let i = 0; i < tags.length; i += 1) {
    if (tags[i]!.startsWith(suffix)) return suffix.length
  }
  return 0
}

export function splitThinkingTags(value: string): { readonly thinking: string; readonly visible: string } {
  const parser = new ThinkingParser()
  const parts = [...parser.process(value), ...parser.process('')]
  let visible = ''
  let thinking = ''
  for (const part of parts) {
    if (part.type === 'text') visible += part.text
    else thinking += part.text
  }
  return { visible, thinking: thinking.trim() }
}
