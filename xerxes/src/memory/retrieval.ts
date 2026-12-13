// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { cosineSimilarity, getDefaultEmbedder, type Embedder } from './embedders.js'
import type { MemoryItem } from './base.js'

export interface RetrievalWeightsOptions { readonly bm25?: number; readonly recency?: number; readonly semantic?: number }
export interface RetrievalResult {
  readonly bm25Score: number
  readonly item: MemoryItem
  readonly recencyScore: number
  readonly score: number
  readonly semanticScore: number
}

function sanitizeWeight(v: number | undefined, fallback: number): number {
  return v === undefined ? fallback : typeof v === 'number' && Number.isFinite(v) ? Math.max(0, v) : 0
}

export class RetrievalWeights {
  readonly bm25: number
  readonly recency: number
  readonly semantic: number

  constructor(options: RetrievalWeightsOptions = {}) {
    this.semantic = sanitizeWeight(options.semantic, 0.55)
    this.bm25 = sanitizeWeight(options.bm25, 0.3)
    this.recency = sanitizeWeight(options.recency, 0.15)
  }

  normalized(): RetrievalWeights {
    const total = this.semantic + this.bm25 + this.recency
    return !Number.isFinite(total) || total <= 0
      ? new RetrievalWeights()
      : new RetrievalWeights({ semantic: this.semantic / total, bm25: this.bm25 / total, recency: this.recency / total })
  }
}

/** Batch-local hybrid ranking blending semantic similarity, BM25, and recency. */
export class HybridRetriever {
  readonly weights: RetrievalWeights
  private readonly embeddingCache = new WeakMap<MemoryItem, { readonly content: string; readonly embedding: number[] }>()

  constructor(
    readonly embedder: Embedder = getDefaultEmbedder(),
    weights: RetrievalWeights = new RetrievalWeights(),
    readonly recencyHalfLifeDays = 14,
    readonly bm25K1 = 1.5,
    readonly bm25B = 0.75,
  ) {
    this.weights = weights.normalized()
  }

  rank(query: string, items: readonly MemoryItem[], limit = 10, now = new Date()): RetrievalResult[] {
    if (items.length === 0 || !Number.isFinite(limit) || limit <= 0) return []
    const qVec = this.embedder.embed(query)
    const rawBm25 = this.bm25(query, items)
    const maxBm25 = Math.max(0, ...rawBm25)
    const nowMs = now.valueOf()
    const halfLife = Math.max(this.recencyHalfLifeDays, 0.001)
    return items.map((item, i) => {
      const rawSem = cosineSimilarity(qVec, item.embedding ?? this.embeddingFor(item))
      const semanticScore = Number.isFinite(rawSem) ? Math.max(0, rawSem) : 0
      const bm25Score = maxBm25 === 0 ? 0 : (rawBm25[i] ?? 0) / maxBm25
      const itemMs = item.timestamp.valueOf()
      const recencyScore = Number.isFinite(itemMs) && Number.isFinite(nowMs) ? 2 ** (-Math.max(0, (nowMs - itemMs) / 86_400_000) / halfLife) : 0
      const score = this.weights.semantic * semanticScore + this.weights.bm25 * bm25Score + this.weights.recency * recencyScore
      return { item, score, semanticScore, bm25Score, recencyScore }
    }).sort((a, b) => b.score - a.score).slice(0, Math.floor(limit))
  }

  private embeddingFor(item: MemoryItem): number[] {
    const cached = this.embeddingCache.get(item)
    if (cached && cached.content === item.content) return cached.embedding
    const embedding = this.embedder.embed(item.content)
    this.embeddingCache.set(item, { content: item.content, embedding })
    return embedding
  }

  private bm25(query: string, items: readonly MemoryItem[]): number[] {
    const qTerms = [...new Set(tokenize(query))]
    if (qTerms.length === 0) return items.map(() => 0)
    const docs = items.map(item => tokenize(item.content))
    const avgLen = docs.reduce((s, d) => s + d.length, 0) / docs.length || 1
    const df = new Map<string, number>()
    for (const doc of docs) for (const t of new Set(doc)) df.set(t, (df.get(t) ?? 0) + 1)
    return docs.map(doc => {
      const tf = new Map<string, number>()
      for (const t of doc) tf.set(t, (tf.get(t) ?? 0) + 1)
      let score = 0
      for (const term of qTerms) {
        const freq = tf.get(term)
        if (!freq) continue
        const n = df.get(term) ?? 0
        const idf = Math.log(1 + (docs.length - n + 0.5) / (n + 0.5))
        score += idf * (freq * (this.bm25K1 + 1)) / Math.max(freq + this.bm25K1 * (1 - this.bm25B + this.bm25B * doc.length / avgLen), 1e-9)
      }
      return score
    })
  }
}

function tokenize(text: string): string[] {
  return text.toLowerCase().split(/\s+/).map(t => t.replace(/[^\p{L}\p{N}]/gu, '')).filter(Boolean)
}
