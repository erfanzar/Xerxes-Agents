// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Stateful, tool-oriented deep-search demonstration with an explicit offline catalog. */

import { countMatches, divider, optionValue, positiveIntegerOption, runMain, topTerms, writeJsonWhenRequested } from './native_demo_support.js'

export interface SearchResult { readonly excerpt: string; readonly source: string; readonly title: string; readonly url: string }
export interface SearchPort { search(query: string, maxResults: number): Promise<readonly SearchResult[]> | readonly SearchResult[] }
export interface SearchAnalysis { readonly commonTerms: readonly string[]; readonly resultCount: number; readonly sources: readonly string[] }
export interface KnowledgeGraph { readonly edges: readonly { readonly from: string; readonly to: string }[]; readonly nodes: readonly string[] }

export class DeepSearchSession {
  private readonly results: SearchResult[] = []
  private readonly queries: string[] = []

  constructor(readonly topic: string, private readonly searchPort: SearchPort) {}

  initializeSearchSession(): string {
    this.results.length = 0
    this.queries.length = 0
    return `Initialized Bun-native deep-search session for: ${this.topic}`
  }

  generateSearchQueries(strategy = 'comprehensive', maxQueries = 8): string[] {
    if (!Number.isInteger(maxQueries) || maxQueries < 1) throw new Error('maxQueries must be a positive integer')
    const suffixes = ['', ' official documentation', ' architecture', ' benchmarks', ' production case studies', ' risks limitations', ' open source', ' recent developments', ` ${strategy} analysis`]
    this.queries.splice(0, this.queries.length, ...suffixes.slice(0, maxQueries).map(s => `${this.topic}${s}`))
    return [...this.queries]
  }

  async executeSearchBatch(maxResultsPerQuery = 5): Promise<readonly SearchResult[]> {
    if (!Number.isInteger(maxResultsPerQuery) || maxResultsPerQuery < 1) throw new Error('maxResultsPerQuery must be a positive integer')
    const batches = await Promise.all(this.queries.map(query => this.searchPort.search(query, maxResultsPerQuery)))
    const unique = new Map(batches.flat().map(r => [r.url, r] as const))
    this.results.splice(0, this.results.length, ...unique.values())
    return this.results
  }

  analyzeSearchResults(minResults = 1): SearchAnalysis {
    if (this.results.length < minResults) throw new Error(`Need at least ${minResults} results before analysis; found ${this.results.length}`)
    return {
      resultCount: this.results.length,
      sources: [...new Set(this.results.map(r => r.source))].sort(),
      commonTerms: topTerms(this.results.flatMap(r => [r.title, r.excerpt]), 3, 8),
    }
  }

  extractEntitiesFromResults(): string[] {
    return [...new Set(this.results.flatMap(r => `${r.title} ${r.excerpt}`.match(/\b[A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*/g) ?? []))].sort()
  }

  classifyContentSentiment(): { readonly neutral: number; readonly negative: number; readonly positive: number } {
    const totals = { positive: 0, negative: 0, neutral: 0 }
    for (const r of this.results) {
      const text = `${r.title} ${r.excerpt}`
      const score = countMatches(text, ['reliable', 'improved', 'successful', 'safe']) - countMatches(text, ['risk', 'failure', 'limited', 'unsafe'])
      totals[score > 0 ? 'positive' : score < 0 ? 'negative' : 'neutral'] += 1
    }
    return totals
  }

  generateContentSummary(maxLength = 500): string {
    if (!Number.isInteger(maxLength) || maxLength < 40) throw new Error('maxLength must be an integer of at least 40')
    const sourceText = this.results.map(r => `${r.title}: ${r.excerpt}`).join(' ')
    return sourceText.length <= maxLength ? sourceText : `${sourceText.slice(0, maxLength - 1).trimEnd()}…`
  }

  buildKnowledgeGraph(): KnowledgeGraph {
    const entities = this.extractEntitiesFromResults()
    return { nodes: [this.topic, ...entities], edges: entities.map(to => ({ from: this.topic, to })) }
  }

  generateResearchReport(): string {
    const analysis = this.analyzeSearchResults()
    const sentiment = this.classifyContentSentiment()
    return [
      `# Research report: ${this.topic}`,
      '',
      `## Coverage\n- Queries: ${this.queries.length}\n- Unique sources: ${analysis.resultCount}\n- Publishers: ${analysis.sources.join(', ') || 'none'}`,
      `## Common terms\n${analysis.commonTerms.map(t => `- ${t}`).join('\n') || '- none'}`,
      `## Sentiment signals\n- Positive: ${sentiment.positive}\n- Neutral: ${sentiment.neutral}\n- Negative: ${sentiment.negative}`,
      '## Evidence',
      ...this.results.map(r => `- [${r.title}](${r.url}) — ${r.excerpt}`),
      '',
      '> Local demo data is illustrative only. Inject a real search port before treating this report as live research.',
    ].join('\n')
  }

  snapshot(): { readonly queries: readonly string[]; readonly results: readonly SearchResult[]; readonly topic: string } {
    return { topic: this.topic, queries: [...this.queries], results: [...this.results] }
  }
}

export function demoSearchPort(): SearchPort {
  const catalog: readonly SearchResult[] = [
    { title: 'Bun native runtime guide', source: 'Example documentation', url: 'https://example.test/bun-runtime', excerpt: 'A reliable local-first runtime approach can reduce deployment complexity and improve startup behavior.' },
    { title: 'Cortex orchestration architecture', source: 'Example engineering notes', url: 'https://example.test/cortex', excerpt: 'Dependency-aware parallel workers isolate research, analysis, and report-writing stages with explicit boundaries.' },
    { title: 'Agent safety limitations', source: 'Example safety review', url: 'https://example.test/risks', excerpt: 'Any live search workflow has risks: stale evidence, incomplete sources, and unsafe tool access require review.' },
  ]
  return { search: (_query, maxResults) => catalog.slice(0, maxResults) }
}

async function main(): Promise<void> {
  const args = Bun.argv.slice(2)
  const session = new DeepSearchSession(optionValue(args, '--topic') ?? 'Bun-native agent orchestration', demoSearchPort())
  divider('DEEP-SEARCH AGENT (native Bun workflow)')
  console.log(session.initializeSearchSession())
  const queries = session.generateSearchQueries(optionValue(args, '--strategy') ?? 'comprehensive', positiveIntegerOption(args, '--queries', 6))
  console.log(`Generated ${queries.length} queries.`)
  const results = await session.executeSearchBatch(3)
  console.log(`Collected ${results.length} illustrative results.\n`)
  console.log(session.generateResearchReport())
  const written = await writeJsonWhenRequested(args, 'outputs/deepsearch_agent/session.json', { snapshot: session.snapshot(), graph: session.buildKnowledgeGraph() })
  if (written) console.log(`\nWrote requested artifact: ${written}`)
}

if (import.meta.main) runMain(main)
