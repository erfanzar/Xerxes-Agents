// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import {
  advanceStreamingMarkdown,
  closesFence,
  EMPTY_STREAMING_PREFIX,
  fenceOpen,
  type StreamingPrefixState,
} from '../../client/markdownAst.js'

export interface StreamSplit { stablePrefix: string; unstableSuffix: string }
export interface StreamingChunks { chunks: readonly string[]; prefix: string }
export interface StreamingRender { chunks: readonly string[]; tail: string; state: StreamingChunks }

export const STREAMING_CHUNKS_EMPTY: StreamingChunks = { chunks: [], prefix: '' }

const PREFIX_STATES = new WeakMap<StreamingChunks, StreamingPrefixState>([[STREAMING_CHUNKS_EMPTY, EMPTY_STREAMING_PREFIX]])

export function fenceOpenAt(s: string, end: number): boolean {
  let open: string | undefined
  for (let i = 0; i < end;) {
    const nl = s.indexOf('\n', i)
    const lineEnd = nl < 0 || nl > end ? end : nl
    const line = s.slice(i, lineEnd)
    if (open !== undefined) {
      if (closesFence(line, open)) open = undefined
    } else {
      open = fenceOpen(line)?.marker
    }
    if (nl < 0 || nl >= end) break
    i = nl + 1
  }
  return open !== undefined
}

export function findStableBoundary(text: string): number {
  const { state } = advanceStreamingMarkdown(text, EMPTY_STREAMING_PREFIX, false)
  return state.offset > 0 ? state.offset : -1
}

export function splitStreaming(text: string, prevPrefix: string): StreamSplit {
  const base = text.startsWith(prevPrefix) ? prevPrefix : ''
  const prevState: StreamingPrefixState = base ? { offset: base.length, chunks: [] } : EMPTY_STREAMING_PREFIX
  const { state } = advanceStreamingMarkdown(text, prevState, false)
  const stablePrefix = state.offset > base.length ? text.slice(0, state.offset) : base
  return { stablePrefix, unstableSuffix: text.slice(stablePrefix.length) }
}

export function splitStreamingRender(text: string, prev: StreamingChunks): StreamingRender {
  const base = text.startsWith(prev.prefix) ? prev : STREAMING_CHUNKS_EMPTY
  const prevState = PREFIX_STATES.get(base) ?? { offset: base.prefix.length, chunks: base.chunks }
  const next = advanceStreamingMarkdown(text, prevState, false)
  if (next.state.offset === prevState.offset && next.chunks === prevState.chunks) {
    return { chunks: base.chunks, tail: next.tail, state: base }
  }
  const state: StreamingChunks = { chunks: next.chunks, prefix: text.slice(0, next.state.offset) }
  PREFIX_STATES.set(state, next.state)
  return { chunks: next.chunks, tail: next.tail, state }
}
