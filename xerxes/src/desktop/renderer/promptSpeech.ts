// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { insertionAt } from './voiceInput.js'

type Prompt = Pick<HTMLTextAreaElement, 'value' | 'selectionStart' | 'selectionEnd' | 'selectionDirection' | 'setRangeText' | 'setSelectionRange' | 'scrollTop' | 'scrollHeight'>

export function promptSpeech(input: Prompt) {
  const { value: original, selectionStart: start, selectionEnd: end, selectionDirection, scrollTop } = input
  let rendered = original, tail = end
  const restore = (): boolean => {
    if (input.value !== rendered) return false
    if (rendered !== original) input.setRangeText(original.slice(start, end), start, tail, 'select')
    input.setSelectionRange(start, end, selectionDirection)
    input.scrollTop = scrollTop
    rendered = original; tail = end
    return true
  }
  return {
    restore,
    update(words: string): boolean {
      if (!words) return restore()
      if (input.value !== rendered) return false
      const next = insertionAt(original, start, end, words.replace(/\r\n?/g, '\n'))
      if (next === rendered.slice(start, tail) && rendered !== original) return true
      input.setRangeText(next, start, tail, 'end')
      tail = input.selectionEnd; rendered = input.value
      if (end === original.length) input.scrollTop = input.scrollHeight
      return true
    },
  }
}
