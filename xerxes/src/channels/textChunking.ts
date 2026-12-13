// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

interface ActiveFence { readonly bodyStart: number; readonly fenceStart: number; readonly marker: string; readonly reopen: string }
const FENCE_OPEN = /^[ ]{0,3}(`{3,}|~{3,})([^\r\n]*)$/
const FENCE_CLOSE = /^[ ]{0,3}(`{3,}|~{3,})[ \t]*$/

/** Slice `text` to at most `maxUnits` UTF-16 code units without splitting a surrogate pair. */
export function sliceWithoutLoneSurrogate(text: string, maxUnits: number): string {
  if (maxUnits <= 0) return ''
  if (text.length <= maxUnits) return text
  return text.slice(0, isSurrogateBoundary(text, maxUnits) ? maxUnits - 1 : maxUnits)
}

/** Split long text into provider-safe chunks while preserving surrogate pairs and fenced code blocks. */
export function chunkText(text: string, limit: number): string[] {
  if (!Number.isSafeInteger(limit) || limit < 1) throw new RangeError('message chunk limit must be a positive safe integer')
  if (text.length <= limit) return [text]
  const chunks: string[] = []
  let remaining = text
  let carryFence: ActiveFence | undefined
  while (remaining.length > limit) {
    const splitAt = findSplitIndex(remaining, limit)
    const openFence = activeCodeFence(remaining.slice(0, splitAt), carryFence)
    if (openFence !== undefined) {
      const split = splitBeforeEmptyFence(remaining, openFence, splitAt, carryFence)
        ?? splitInsideFence(remaining, openFence, limit, carryFence)
      if (split !== undefined) {
        chunks.push(split.chunk)
        remaining = split.remaining
        carryFence = undefined
        if (!remaining) break
        continue
      }
    }
    const chunk = remaining.slice(0, splitAt).trimEnd()
    if (chunk) chunks.push(chunk)
    remaining = remaining.slice(splitAt).trimStart()
    carryFence = openFence ? { marker: openFence.marker, reopen: openFence.reopen, fenceStart: 0, bodyStart: 0 } : undefined
  }
  if (remaining) chunks.push(remaining)
  return chunks.length ? chunks : ['']
}

function splitBeforeEmptyFence(remaining: string, fence: ActiveFence, end: number, carry: ActiveFence | undefined) {
  if ((fence.bodyStart < end ? remaining.slice(fence.bodyStart, end) : '').trim() || fence.fenceStart <= 0) return undefined
  const before = remaining.slice(0, fence.fenceStart).replace(/[ \t\r\n]+$/, '')
  return before.length && !activeCodeFence(before, carry) ? { chunk: before, remaining: remaining.slice(fence.fenceStart) } : undefined
}

function splitInsideFence(remaining: string, openFence: ActiveFence, limit: number, carry: ActiveFence | undefined) {
  const max1 = limit - (openFence.marker.length + 1)
  if (max1 < 2) return undefined
  let splitAt = findSplitIndex(remaining, max1)
  let open = activeCodeFence(remaining.slice(0, splitAt), carry)
  if (open && open.marker.length > openFence.marker.length) {
    const max2 = limit - (open.marker.length + 1)
    if (max2 < 2) return undefined
    splitAt = findSplitIndex(remaining, max2)
    open = activeCodeFence(remaining.slice(0, splitAt), carry)
  }
  if (!open) return undefined
  const head = remaining.slice(0, splitAt).replace(/[ \t\r\n]+$/, '')
  const beforeEmpty = splitBeforeEmptyFence(remaining, open, head.length, carry)
  if (beforeEmpty) return beforeEmpty
  const close = `\n${open.marker}`
  const body = open.bodyStart < head.length ? head.slice(open.bodyStart) : ''
  const minHead = open.fenceStart === 0 && !carry ? open.reopen.length : 0
  if (head.length <= minHead || !body.trim().length || head.length + close.length > limit) return undefined
  const rawTail = remaining.slice(splitAt).replace(/^\r?\n/, '')
  if (!rawTail.trim()) return { chunk: `${head}${close}`, remaining: '' }
  const afterClose = stripLeadingClosingFence(rawTail, open.marker)
  if (afterClose !== undefined) return { chunk: `${head}${close}`, remaining: afterClose }
  const next = `${open.reopen}\n${rawTail}`
  return next.length < remaining.length ? { chunk: `${head}${close}`, remaining: next } : undefined
}

function findSplitIndex(text: string, limit: number): number {
  let idx = text.lastIndexOf('\n', limit)
  if (idx < Math.max(1, Math.floor(limit / 2))) idx = limit
  return idx > 1 && isSurrogateBoundary(text, idx) ? idx - 1 : idx
}

function isSurrogateBoundary(text: string, i: number): boolean {
  if (i <= 0 || i >= text.length) return false
  const hi = text.charCodeAt(i - 1), lo = text.charCodeAt(i)
  return hi >= 0xd800 && hi <= 0xdbff && lo >= 0xdc00 && lo <= 0xdfff
}

function activeCodeFence(prefix: string, initial?: ActiveFence): ActiveFence | undefined {
  let open: ActiveFence | undefined = initial ? { ...initial, fenceStart: 0, bodyStart: 0 } : undefined
  for (let off = 0; off <= prefix.length;) {
    const nl = prefix.indexOf('\n', off)
    const end = nl === -1 ? prefix.length : nl
    const line = end > off && prefix.charCodeAt(end - 1) === 0x0d ? prefix.slice(off, end - 1) : prefix.slice(off, end)
    if (!open) {
      const m = FENCE_OPEN.exec(line)
      if (m && !(m[1]![0] === '`' && (m[2] ?? '').includes('`'))) {
        open = { marker: m[1]!, reopen: `${m[1]!}${(m[2] ?? '').trimEnd()}`, fenceStart: off, bodyStart: nl === -1 ? prefix.length : nl + 1 }
      }
    } else {
      const m = FENCE_CLOSE.exec(line)
      if (m && m[1]![0] === open.marker[0] && m[1]!.length >= open.marker.length) open = undefined
    }
    if (nl === -1) break
    off = nl + 1
  }
  return open
}

function stripLeadingClosingFence(text: string, marker: string): string | undefined {
  const nl = text.indexOf('\n')
  const m = FENCE_CLOSE.exec((nl === -1 ? text : text.slice(0, nl)).replace(/\r$/, ''))
  if (!m || m[1]![0] !== marker[0] || m[1]!.length < marker.length) return undefined
  return nl === -1 ? '' : text.slice(nl + 1).trimStart()
}
