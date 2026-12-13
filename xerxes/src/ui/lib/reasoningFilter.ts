// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
export const SUPPRESSED_OPEN_TAGS = ['<think>', '<thinking>', '<reasoning>', '<reasoning_scratchpad>', '<scratchpad>'] as const
export const SUPPRESSED_CLOSE_TAGS = ['</think>', '</thinking>', '</reasoning>', '</reasoning_scratchpad>', '</scratchpad>'] as const

const TAG_TAIL_LENGTH = 32

export interface ReasoningFilterOptions { caseInsensitive?: boolean }
export interface ReasoningFilterOutput { thinking: string; visible: string }

export class ReasoningFilter {
  thinkingLog = ''
  private buffer = ''
  private inBlock = false
  private readonly caseInsensitive: boolean

  constructor({ caseInsensitive = true }: ReasoningFilterOptions = {}) { this.caseInsensitive = caseInsensitive }

  feed(chunk: string): ReasoningFilterOutput {
    this.buffer += chunk
    let thinking = '', visible = ''
    while (this.buffer) {
      const match = this.findAny(this.buffer, this.inBlock ? SUPPRESSED_CLOSE_TAGS : SUPPRESSED_OPEN_TAGS)
      if (!match) {
        if (this.buffer.length > TAG_TAIL_LENGTH) {
          const head = this.buffer.slice(0, -TAG_TAIL_LENGTH)
          if (this.inBlock) thinking += head; else visible += head
          this.buffer = this.buffer.slice(-TAG_TAIL_LENGTH)
        }
        break
      }
      const before = this.buffer.slice(0, match.index)
      if (this.inBlock) thinking += before; else visible += before
      this.buffer = this.buffer.slice(match.index + match.tag.length)
      this.inBlock = !this.inBlock
    }
    this.thinkingLog += thinking
    return { thinking, visible }
  }

  flush(): ReasoningFilterOutput {
    const thinking = this.inBlock ? this.buffer : '', visible = this.inBlock ? '' : this.buffer
    this.thinkingLog += thinking; this.buffer = ''; this.inBlock = false
    return { thinking, visible }
  }

  private findAny(text: string, tags: readonly string[]): null | { index: number; tag: string } {
    const haystack = this.caseInsensitive ? text.toLowerCase() : text
    let earliest: null | { index: number; tag: string } = null
    for (const tag of tags) {
      const index = haystack.indexOf(tag)
      if (index >= 0 && (!earliest || index < earliest.index)) earliest = { index, tag }
    }
    return earliest
  }
}
