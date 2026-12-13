// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Scenario 4: real-time native stream events plus an in-memory research notebook. */

import { ShortTermMemory, Xerxes, type StreamEvent } from '../xerxes/src/index.js'
import { divider, exampleLlm, runMain, topTerms } from './native_demo_support.js'

export interface KnowledgeEntry { readonly connections: readonly string[]; readonly facts: readonly string[]; readonly topic: string }

const OUTLINE_SECTIONS = ['Introduction', 'Core concepts', 'Current state', 'Applications', 'Challenges', 'Future directions', 'Related topics', 'Conclusion']

export class ResearchNotebook {
  readonly memory = new ShortTermMemory({ capacity: 500 })
  private readonly topics = new Map<string, KnowledgeEntry>()

  extractKeyPoints(text: string, maxPoints = 5): string[] {
    const points = text.split(/[.!?]+/).map(s => s.trim()).filter(s => s.length > 20).slice(0, maxPoints)
    for (const point of points) this.memory.save(point, { kind: 'key_point' }, { agentId: 'research_assistant', memoryType: 'semantic' })
    return points
  }

  buildKnowledgeGraph(topic: string, facts: readonly string[]): KnowledgeEntry {
    const existing = this.topics.get(topic) ?? { topic, facts: [], connections: [] }
    const knownFacts = [...new Set([...existing.facts, ...facts])]
    const words = new Set(topic.toLowerCase().split(/\s+/))
    const connections = [...this.topics.values()].filter(e => e.topic !== topic && e.topic.toLowerCase().split(/\s+/).some(w => words.has(w))).map(e => e.topic)
    const entry = { topic, facts: knownFacts, connections }
    this.topics.set(topic, entry)
    for (const fact of facts) this.memory.save(`${topic}: ${fact}`, { kind: 'fact' }, { agentId: 'research_assistant', memoryType: 'long_term' })
    return entry
  }

  synthesizeResearch(topics: readonly string[]): string {
    const facts = topics.flatMap(t => this.topics.get(t)?.facts ?? [])
    const themes = topTerms(facts, 4, 5)
    return ['# Research synthesis', `Topics analyzed: ${topics.join(', ')}`, `Total facts gathered: ${facts.length}`, `Common themes: ${themes.join(', ') || 'none yet'}`, 'Insight: this demonstration records facts only through explicit notebook APIs.'].join('\n')
  }

  createResearchOutline(topic: string, depth: 'basic' | 'comprehensive' | 'moderate' = 'moderate'): string {
    const count = { basic: 3, moderate: 5, comprehensive: 8 }[depth]
    return [`# Research outline: ${topic}`, ...OUTLINE_SECTIONS.slice(0, count).map((s, i) => `${i + 1}. ${s}`)].join('\n')
  }

  trackResearchProgress(topic: string): string {
    const factCount = this.topics.get(topic)?.facts.length ?? 0
    return `Research progress for ${topic}: ${factCount} facts, ${Math.min(100, factCount * 20)}% illustrative completeness.`
  }
}

export async function streamResearchResponse(runtime: Xerxes, prompt: string): Promise<{ readonly events: readonly StreamEvent[]; readonly output: string }> {
  const events: StreamEvent[] = []
  const stream = runtime.runStream(prompt, { sessionId: 'streaming-research-demo' })
  while (true) {
    const next = await stream.next()
    if (next.done) return { events, output: next.value.output }
    events.push(next.value)
  }
}

async function main(): Promise<void> {
  const args = Bun.argv.slice(2)
  const notebook = new ResearchNotebook()
  const runtime = new Xerxes({
    model: 'gpt-4o-mini',
    coreTools: false,
    memory: notebook.memory,
    memoryMinChars: 1,
    llm: exampleLlm(args, () => 'Bun-native streaming emits incremental text events while the host owns memory and research tools. A reliable study should separate cited evidence from synthesized conclusions.'),
    systemPrompt: 'You are a concise research assistant. State the boundary between demonstration data and verified evidence.',
  })
  divider('SCENARIO 4: STREAMING RESEARCH ASSISTANT')
  const streamed = await streamResearchResponse(runtime, 'Explain a safe research workflow for Bun-native agents.')
  for (const event of streamed.events) if (event.type === 'text') process.stdout.write(event.text)
  console.log(`\n\nStreamed event types: ${streamed.events.map(e => e.type).join(', ')}`)
  const graph = notebook.buildKnowledgeGraph('Bun-native agents', notebook.extractKeyPoints(streamed.output))
  console.log(`\n${notebook.createResearchOutline(graph.topic)}\n\n${notebook.trackResearchProgress(graph.topic)}\n\n${notebook.synthesizeResearch([graph.topic])}`)
}

if (import.meta.main) runMain(main)
