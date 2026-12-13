// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash } from 'node:crypto'

export type Vector = number[]

export interface Embedder {
  readonly dimension: number
  readonly name: string
  embed(text: string): Vector
  embedBatch(texts: readonly string[]): Vector[]
}

/** Dependency-free, deterministic hashed bag-of-words embedder. */
export class HashEmbedder implements Embedder {
  readonly name = 'hash'

  constructor(readonly dimension = 256) {
    if (!Number.isInteger(dimension) || dimension <= 0) throw new Error('HashEmbedder dimension must be a positive integer')
  }

  embed(text: string): Vector {
    const tokens = text.toLowerCase().split(/\s+/).filter(Boolean)
    const vector = Array<number>(this.dimension).fill(0)
    if (tokens.length === 0) return vector
    const step = 1 / tokens.length
    for (const token of tokens) {
      const bucket = createHash('sha256').update(token).digest().readUInt32LE(0) % this.dimension
      vector[bucket] = (vector[bucket] ?? 0) + step
    }
    const norm = Math.sqrt(vector.reduce((sum, v) => sum + v * v, 0))
    return norm === 0 ? vector : vector.map(v => v / norm)
  }

  embedBatch(texts: readonly string[]): Vector[] { return texts.map(t => this.embed(t)) }
}

let defaultEmbedder: Embedder | undefined
export function getDefaultEmbedder(): Embedder { return (defaultEmbedder ??= new HashEmbedder()) }
export function resetDefaultEmbedder(): void { defaultEmbedder = undefined }

export function cosineSimilarity(left: readonly number[], right: readonly number[]): number {
  if (left.length !== right.length || left.length === 0) return 0
  let dot = 0, leftNorm = 0, rightNorm = 0
  for (let i = 0; i < left.length; i += 1) {
    const a = left[i] ?? 0, b = right[i] ?? 0
    dot += a * b; leftNorm += a * a; rightNorm += b * b
  }
  return leftNorm === 0 || rightNorm === 0 ? 0 : dot / Math.sqrt(leftNorm * rightNorm)
}
