// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { errorMessage } from '../core/parse.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { optionalString, optionalStringArray } from './inputs.js'
import { sArr, sEnum, sInt, sStr, toolDef } from './schemaKit.js'

const DEFAULT_MAX_LENGTH = 512, DEFAULT_MAX_SENTENCES = 3
const DEFAULT_ST_MODEL = 'all-MiniLM-L6-v2', DEFAULT_OPENAI_MODEL = 'text-embedding-ada-002'
const MAX_EMBEDDING_FEATURES = 100, MAX_RETURNED = 20, MAX_LEVENSHTEIN_CHARS = 20_000, MAX_TEXT_LENGTH = 1_000_000

const STOP_WORDS = new Set('a an and are at but by for have has had in is it of on or the to was were with'.split(' '))
const POSITIVE_WORDS = 'good great excellent amazing wonderful fantastic love best happy joy'.split(' ')
const NEGATIVE_WORDS = 'bad terrible awful horrible hate worst sad angry frustrating disappointing'.split(' ')
const LANGUAGE_INDICATORS: Readonly<Record<string, ReadonlySet<string>>> = {
  english: new Set('the is and to of in that it with for'.split(' ')),
  spanish: new Set('el la de que en los las por con para'.split(' ')),
  french: new Set('le de la et les des en un une pour'.split(' ')),
  german: new Set('der die und das ist den dem mit zu ein'.split(' ')),
  italian: new Set('il di la che e le della per con del'.split(' ')),
}
const TOPIC_KEYWORDS: Readonly<Record<string, readonly string[]>> = {
  technology: 'computer software hardware internet digital data algorithm programming code app'.split(' '),
  business: 'company market sales revenue profit customer product service management strategy'.split(' '),
  science: 'research study experiment hypothesis theory discovery analysis evidence method result'.split(' '),
  health: 'medical health doctor patient treatment disease medicine hospital symptom diagnosis'.split(' '),
  education: 'student teacher school learn education course class university study knowledge'.split(' '),
}
const ENTITY_TYPES = ['emails', 'urls', 'phone_numbers', 'dates', 'times', 'numbers', 'hashtags', 'mentions', 'currency', 'names'] as const
type EntityType = (typeof ENTITY_TYPES)[number]
const ENTITY_TYPE_SET = new Set<string>(ENTITY_TYPES)
const ENTITY_PATTERNS: Readonly<Record<EntityType, RegExp>> = {
  emails: /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/gu, urls: /https?:\/\/[^\s<>"']+/giu,
  phone_numbers: /\+?[(]?[0-9]{1,4}[)]?[-\s.]?[(]?[0-9]{1,4}[)]?[-\s.]?[0-9]{1,4}[-\s.]?[0-9]{1,9}/gu,
  dates: /\b(?:\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|\d{4}[-/]\d{1,2}[-/]\d{1,2})\b/gu,
  times: /\b\d{1,2}:\d{2}(?::\d{2})?(?:\s?[AP]M)?\b/giu, numbers: /\b\d+(?:\.\d+)?\b/gu,
  hashtags: /#\w+/gu, mentions: /(?<![A-Za-z0-9._%+-])@\w+/gu, currency: /[$€£¥][\d,]+(?:\.\d{2})?/gu,
  names: /\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b/gu,
}

export interface TextEmbeddingRequest { readonly model: string; readonly texts: readonly string[] }
export interface TextEmbeddingResponse { readonly embeddings: readonly (readonly number[])[]; readonly model?: string; readonly usage?: JsonObject }
export interface TextEmbeddingProvider { embed(request: TextEmbeddingRequest, signal?: AbortSignal): TextEmbeddingResponse | Promise<TextEmbeddingResponse> }
export interface SemanticSimilarityRequest { readonly text1: string; readonly text2: string }
export interface SemanticSimilarityProvider { similarity(request: SemanticSimilarityRequest, signal?: AbortSignal): number | Promise<number>; readonly model?: string }
export interface AiToolProviders { readonly openaiEmbeddings?: TextEmbeddingProvider; readonly semanticSimilarity?: SemanticSimilarityProvider; readonly sentenceTransformerEmbeddings?: TextEmbeddingProvider }

export const TEXT_EMBEDDER_DEFINITION: ToolDefinition = toolDef(
  'TextEmbedder',
  'Turn one string or an array of strings into vectors. The default method "tfidf" runs locally and is lexical: vectors only reflect shared words across the texts passed in THIS call, so embed everything you want to compare together. "sentence-transformers" and "openai" work only when the host injected an embedding provider; otherwise they return {error: "..."} rather than throwing. Each text is cut to max_length characters (default 512) before embedding.',
  {
    text: { description: 'A text string or an array of text strings.', anyOf: [sStr(), sArr(sStr())] },
    method: sEnum(['tfidf', 'sentence-transformers', 'openai'], undefined, { default: 'tfidf' }),
    model_name: sStr('Optional provider model override.'),
    max_length: sInt(undefined, { minimum: 0, maximum: MAX_TEXT_LENGTH, default: DEFAULT_MAX_LENGTH }),
  },
  ['text'],
)

export const TEXT_SIMILARITY_DEFINITION: ToolDefinition = toolDef(
  'TextSimilarity',
  'Score how similar text1 and text2 are, from 0 to 1 (1 = identical). cosine and jaccard compare words, not meaning, so paraphrases with different wording score low; levenshtein compares characters and refuses inputs over 20000 characters each. method="semantic" needs a host-injected similarity or embedding provider and otherwise returns {error: "..."} rather than throwing, so read `error` before `similarity`.',
  { text1: sStr(), text2: sStr(), method: sEnum(['cosine', 'jaccard', 'levenshtein', 'semantic'], undefined, { default: 'cosine' }) },
  ['text1', 'text2'],
)

export const TEXT_CLASSIFIER_DEFINITION: ToolDefinition = toolDef(
  'TextClassifier',
  'Classify text with fixed word lists, not a model. method="keyword" (default) REQUIRES `categories` and scores each category by how many of its own words appear as substrings of the text; "sentiment" counts built-in positive/negative words; "language" knows only a few languages by common words; "topic" picks from a built-in topic list. Results are rough heuristics: treat low confidence as unknown. Errors come back as {error: "..."}.',
  { text: sStr(), categories: sArr(sStr()), method: sEnum(['keyword', 'sentiment', 'language', 'topic'], undefined, { default: 'keyword' }) },
  ['text'],
)

export const TEXT_SUMMARIZER_DEFINITION: ToolDefinition = toolDef(
  'TextSummarizer',
  'Summarize text locally without a model. "extractive" (default) returns the max_sentences (default 3) highest-scoring original sentences ordered by score, not by position, joined with ". "; max_length cuts the summary and appends "...". "keywords" returns frequent words and two-word phrases; "statistics" returns word, sentence and vocabulary counts. It cannot paraphrase: for a real summary, write it yourself. Errors come back as {error: "..."}.',
  {
    text: sStr(), method: sEnum(['extractive', 'keywords', 'statistics'], undefined, { default: 'extractive' }),
    max_sentences: sInt(undefined, { minimum: 1, default: DEFAULT_MAX_SENTENCES }),
    max_length: sInt(undefined, { minimum: 1, maximum: MAX_TEXT_LENGTH }),
  },
  ['text'],
)

export const ENTITY_EXTRACTOR_DEFINITION: ToolDefinition = toolDef(
  'EntityExtractor',
  'Pull entities out of text with regular expressions: emails, URLs, numbers, dates, capitalized names, and social handles/hashtags, among others listed in entity_types. Omit entity_types to extract every type. Names are just capitalized word runs, so expect false positives and misses. Each type returns at most 20 unique matches in first-seen order; an unknown type returns {error: "..."} rather than throwing.',
  { text: sStr(), entity_types: sArr(sEnum(ENTITY_TYPES)) },
  ['text'],
)

export const AI_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  TEXT_EMBEDDER_DEFINITION, TEXT_SIMILARITY_DEFINITION, TEXT_CLASSIFIER_DEFINITION, TEXT_SUMMARIZER_DEFINITION, ENTITY_EXTRACTOR_DEFINITION,
]

export function registerAiTools(registry: ToolRegistry, providers: AiToolProviders = {}, agentId = 'default'): void {
  registry.register(TEXT_EMBEDDER_DEFINITION, (inputs, _c, signal) => textEmbedder(inputs, providers, signal), agentId)
  registry.register(TEXT_SIMILARITY_DEFINITION, (inputs, _c, signal) => textSimilarity(inputs, providers, signal), agentId)
  registry.register(TEXT_CLASSIFIER_DEFINITION, textClassifier, agentId)
  registry.register(TEXT_SUMMARIZER_DEFINITION, textSummarizer, agentId)
  registry.register(ENTITY_EXTRACTOR_DEFINITION, entityExtractor, agentId)
}

export async function textEmbedder(inputs: JsonObject, providers: AiToolProviders = {}, signal?: AbortSignal): Promise<JsonObject> {
  const texts = embeddingInputTexts(inputs)
  const maxLength = optBoundedInt(inputs, 'max_length', 0, MAX_TEXT_LENGTH) ?? DEFAULT_MAX_LENGTH
  const method = optionalString(inputs, 'method') ?? 'tfidf', modelName = optionalString(inputs, 'model_name')
  const truncated = texts.map(t => t.slice(0, maxLength))
  if (method === 'tfidf') return tfidfEmbeddings(truncated)
  if (method === 'sentence-transformers') {
    if (!providers.sentenceTransformerEmbeddings) return { error: 'sentence-transformers embeddings require an injected sentenceTransformerEmbeddings provider' }
    return embeddingsFromProvider(providers.sentenceTransformerEmbeddings, truncated, modelName ?? DEFAULT_ST_MODEL, 'sentence-transformers', signal)
  }
  if (method === 'openai') {
    if (!providers.openaiEmbeddings) return { error: 'OpenAI embeddings require an injected openaiEmbeddings provider' }
    return embeddingsFromProvider(providers.openaiEmbeddings, truncated, modelName ?? DEFAULT_OPENAI_MODEL, 'OpenAI', signal)
  }
  return { error: 'Unknown embedding method: ' + method }
}

export async function textSimilarity(inputs: JsonObject, providers: AiToolProviders = {}, signal?: AbortSignal): Promise<JsonObject> {
  const text1 = textValue(inputs, 'text1'), text2 = textValue(inputs, 'text2'), method = optionalString(inputs, 'method') ?? 'cosine'
  if (method === 'cosine') return similarityResult(cosineWordSimilarity(text1, text2), 'cosine', '0 to 1 (1 = identical)')
  if (method === 'jaccard') {
    const w1 = new Set(splitWords(text1)), w2 = new Set(splitWords(text2))
    const common = [...w1].filter(w => w2.has(w)).sort(), unionSize = w1.size + w2.size - common.length
    return { ...similarityResult(unionSize === 0 ? 0 : common.length / unionSize, 'jaccard', '0 to 1 (1 = identical)'), common_words: common.slice(0, MAX_RETURNED) }
  }
  if (method === 'levenshtein') {
    if (text1.length > MAX_LEVENSHTEIN_CHARS || text2.length > MAX_LEVENSHTEIN_CHARS) return { error: `Levenshtein inputs must each contain at most ${MAX_LEVENSHTEIN_CHARS} characters` }
    const distance = levenshteinDistance(text1, text2), maxLen = Math.max(text1.length, text2.length)
    return { ...similarityResult(maxLen === 0 ? 1 : 1 - distance / maxLen, 'levenshtein', '0 to 1 (1 = identical)'), distance }
  }
  if (method === 'semantic') return semanticSimilarity(text1, text2, providers, signal)
  return { error: 'Unknown similarity method: ' + method }
}

export function textClassifier(inputs: JsonObject): JsonObject {
  const text = textValue(inputs, 'text'), method = optionalString(inputs, 'method') ?? 'keyword'
  if (method === 'keyword') {
    const categories = optionalStringArray(inputs, 'categories')
    if (categories.length === 0) return { error: 'categories required for keyword classification' }
    const { top, confidence, scores } = scoreBySubstrings(text.toLowerCase(), categories.map(c => [c, splitWords(c)] as const))
    return { category: top, confidence, scores }
  }
  if (method === 'sentiment') {
    const lower = text.toLowerCase(), pos = countIncludes(lower, POSITIVE_WORDS), neg = countIncludes(lower, NEGATIVE_WORDS), total = pos + neg
    const sentiment = pos > neg ? 'positive' : neg > pos ? 'negative' : 'neutral'
    return { sentiment, confidence: sentiment === 'neutral' || total === 0 ? 0.5 : Math.max(pos, neg) / total, positive_score: pos, negative_score: neg }
  }
  if (method === 'language') {
    const words = splitWords(text), scores: JsonObject = {}
    let language = 'english', highest = -1
    for (const [candidate, set] of Object.entries(LANGUAGE_INDICATORS)) {
      let score = 0; for (const w of words) if (set.has(w)) score += 1
      scores[candidate] = score
      if (score > highest) { language = candidate; highest = score }
    }
    return { language, confidence: words.length === 0 ? 0 : highest / words.length, scores }
  }
  if (method === 'topic') {
    const { top, confidence, scores } = scoreBySubstrings(text.toLowerCase(), Object.entries(TOPIC_KEYWORDS))
    return { topic: top, confidence, scores }
  }
  return { error: 'Unknown classification method: ' + method }
}

export function textSummarizer(inputs: JsonObject): JsonObject {
  const text = textValue(inputs, 'text'), method = optionalString(inputs, 'method') ?? 'extractive'
  const maxSentences = optBoundedInt(inputs, 'max_sentences', 1, Number.MAX_SAFE_INTEGER) ?? DEFAULT_MAX_SENTENCES
  const maxLength = optBoundedInt(inputs, 'max_length', 1, MAX_TEXT_LENGTH)
  if (method === 'extractive') {
    const sentences = splitSentences(text)
    if (sentences.length === 0) return { error: 'No sentences found in text' }
    const freq = frequency(tokenize(text).filter(w => !STOP_WORDS.has(w)))
    const scored = sentences.map((sentence, index) => {
      const words = tokenize(sentence)
      let score = 0; for (const w of words) score += freq.get(w) ?? 0
      return { index, score: words.length === 0 ? 0 : score / words.length, sentence }
    }).sort((a, b) => b.score - a.score || a.index - b.index)
    let summary = scored.slice(0, maxSentences).map(s => s.sentence).join('. ')
    if (!summary.endsWith('.')) summary += '.'
    if (maxLength !== undefined && summary.length > maxLength) summary = summary.slice(0, maxLength) + '...'
    return { summary, original_length: text.length, summary_length: summary.length, compression_ratio: text.length === 0 ? 0 : summary.length / text.length }
  }
  if (method === 'keywords') {
    const rawWords = tokenize(text)
    const keywords = mostFrequent(frequency(rawWords.filter(w => !STOP_WORDS.has(w) && w.length > 3)), 10)
    const phrases: string[] = []
    for (let i = 0; i + 1 < rawWords.length; i += 1) {
      const a = rawWords[i]!, b = rawWords[i + 1]!
      if (!STOP_WORDS.has(a) && !STOP_WORDS.has(b)) phrases.push(`${a} ${b}`)
    }
    return { keywords, key_phrases: mostFrequent(frequency(phrases), 5), summary: 'Key topics: ' + keywords.slice(0, 5).join(', ') }
  }
  if (method === 'statistics') {
    const sentences = splitSentences(text), words = text.split(/\s+/u).filter(Boolean), unique = new Set(words.map(w => w.toLowerCase()))
    let longest = 0, shortest = sentences.length ? Infinity : 0
    for (const s of sentences) { const len = s.split(/\s+/u).filter(Boolean).length; if (len > longest) longest = len; if (len < shortest) shortest = len }
    return {
      summary: {
        total_characters: text.length, total_words: words.length, unique_words: unique.size,
        vocabulary_richness: words.length === 0 ? 0 : unique.size / words.length,
        total_sentences: sentences.length, avg_sentence_length: sentences.length === 0 ? 0 : words.length / sentences.length,
        longest_sentence: longest, shortest_sentence: shortest,
      },
    }
  }
  return { error: 'Unknown summarization method: ' + method }
}

export function entityExtractor(inputs: JsonObject): JsonObject {
  const text = textValue(inputs, 'text'), requested = optionalStringArray(inputs, 'entity_types')
  const entityTypes = requested.length === 0 ? ENTITY_TYPES : requested
  const unknown = entityTypes.filter(t => !ENTITY_TYPE_SET.has(t))
  if (unknown.length > 0) return { error: 'Unknown entity types: ' + unknown.join(', ') }
  const entities: JsonObject = {}
  let totalEntities = 0
  for (const type of entityTypes) {
    const et = type as EntityType
    const matches = extractMatches(text, ENTITY_PATTERNS[et], et === 'urls' ? u => u.replace(/[),.!?;:]+$/u, '') : undefined)
    entities[et] = matches
    totalEntities += matches.length
  }
  return { entities, total_entities: totalEntities }
}

export class TextEmbedder {
  static staticCall(text: string | readonly string[], method = 'tfidf', modelName?: string, maxLength = DEFAULT_MAX_LENGTH, providers: AiToolProviders = {}, signal?: AbortSignal): Promise<JsonObject> {
    return textEmbedder({ text: typeof text === 'string' ? text : [...text], method, max_length: maxLength, ...(modelName === undefined ? {} : { model_name: modelName }) }, providers, signal)
  }
}
export class TextSimilarity {
  static staticCall(text1: string, text2: string, method = 'cosine', providers: AiToolProviders = {}, signal?: AbortSignal): Promise<JsonObject> {
    return textSimilarity({ text1, text2, method }, providers, signal)
  }
}
export class TextClassifier {
  static staticCall(text: string, categories?: readonly string[], method = 'keyword'): JsonObject {
    return textClassifier({ text, method, ...(categories === undefined ? {} : { categories: [...categories] }) })
  }
}
export class TextSummarizer {
  static staticCall(text: string, method = 'extractive', maxSentences = DEFAULT_MAX_SENTENCES, maxLength?: number): JsonObject {
    return textSummarizer({ text, method, max_sentences: maxSentences, ...(maxLength === undefined ? {} : { max_length: maxLength }) })
  }
}
export class EntityExtractor {
  static staticCall(text: string, entityTypes?: readonly string[]): JsonObject {
    return entityExtractor({ text, ...(entityTypes === undefined ? {} : { entity_types: [...entityTypes] }) })
  }
}

function scoreBySubstrings(lower: string, entries: readonly (readonly [string, readonly string[]])[]): { top: string; confidence: number; scores: JsonObject } {
  const scores: JsonObject = {}
  let total = 0, top = entries[0]?.[0] ?? '', highest = -1
  for (const [label, words] of entries) {
    const score = countIncludes(lower, words)
    scores[label] = score
    total += score
    if (score > highest) { top = label; highest = score }
  }
  return { top, confidence: total === 0 ? 0 : highest / total, scores }
}

async function embeddingsFromProvider(provider: TextEmbeddingProvider, texts: readonly string[], model: string, label: string, signal?: AbortSignal): Promise<JsonObject> {
  try {
    const res = await provider.embed({ model, texts }, signal)
    const embeddings = validatedEmbeddings(res.embeddings, texts.length)
    return { embeddings, shape: [embeddings.length, embeddings[0]?.length ?? 0], model: res.model ?? model, ...(res.usage === undefined ? {} : { usage: res.usage }) }
  } catch (error) { return { error: `${label} embedding failed: ${errorMessage(error)}` } }
}

async function semanticSimilarity(text1: string, text2: string, providers: AiToolProviders, signal?: AbortSignal): Promise<JsonObject> {
  if (providers.semanticSimilarity) {
    try { return semanticResult(await providers.semanticSimilarity.similarity({ text1, text2 }, signal), providers.semanticSimilarity.model) }
    catch (error) { return { error: 'semantic similarity provider failed: ' + errorMessage(error) } }
  }
  const embedder = providers.sentenceTransformerEmbeddings
  if (!embedder) return { error: 'semantic similarity requires an injected semanticSimilarity or sentenceTransformerEmbeddings provider' }
  try {
    const res = await embedder.embed({ model: DEFAULT_ST_MODEL, texts: [text1, text2] }, signal)
    const [first, second] = validatedEmbeddings(res.embeddings, 2)
    if (!first || !second) return { error: 'semantic similarity provider returned fewer than two embeddings' }
    return semanticResult(cosineVectors(first, second), res.model ?? DEFAULT_ST_MODEL)
  } catch (error) { return { error: 'semantic similarity provider failed: ' + errorMessage(error) } }
}

function semanticResult(score: number, model?: string): JsonObject {
  if (!Number.isFinite(score) || score < -1 || score > 1) return { error: 'semantic similarity provider must return a finite score from -1 to 1' }
  return { ...similarityResult(score, 'semantic', '-1 to 1 (1 = identical)'), ...(model === undefined ? {} : { model }) }
}

function tfidfEmbeddings(texts: readonly string[]): JsonObject {
  const totalFreq = new Map<string, number>(), docFreq = new Map<string, number>()
  const docs = texts.map(text => {
    const tokens = tokenize(text), counts = frequency(tokens)
    for (const [w, c] of counts) { totalFreq.set(w, (totalFreq.get(w) ?? 0) + c); docFreq.set(w, (docFreq.get(w) ?? 0) + 1) }
    return { len: tokens.length, counts }
  })
  const features = mostFrequent(totalFreq, MAX_EMBEDDING_FEATURES)
  const idf = features.map(f => Math.log((1 + texts.length) / (1 + (docFreq.get(f) ?? 0))) + 1)
  const embeddings = docs.map(({ len, counts }) => {
    const raw = features.map((f, i) => { const c = counts.get(f) ?? 0; return c === 0 || len === 0 ? 0 : (c / len) * idf[i]! })
    let sq = 0; for (const v of raw) sq += v * v
    const mag = Math.sqrt(sq)
    return mag === 0 ? raw : raw.map(v => v / mag)
  })
  return { embeddings, shape: [embeddings.length, features.length], features: features.slice(0, MAX_RETURNED) }
}

function validatedEmbeddings(value: readonly (readonly number[])[], expectedLength: number): number[][] {
  if (!Array.isArray(value)) throw new Error('provider response embeddings must be an array')
  if (value.length !== expectedLength) throw new Error(`provider returned ${value.length} embeddings for ${expectedLength} inputs`)
  let dim: number | undefined
  return value.map(vec => {
    if (!Array.isArray(vec)) throw new Error('provider response embedding must be an array of numbers')
    if (dim === undefined) dim = vec.length
    if (vec.length !== dim) throw new Error('provider response embeddings must all have the same dimension')
    return vec.map(n => { if (typeof n !== 'number' || !Number.isFinite(n)) throw new Error('provider response embeddings must contain finite numbers'); return n })
  })
}

const similarityResult = (similarity: number, method: string, scale: string): JsonObject => ({
  similarity, method, scale,
  interpretation: similarity > 0.9 ? 'Very high similarity' : similarity > 0.7 ? 'High similarity' : similarity > 0.5 ? 'Moderate similarity' : similarity > 0.3 ? 'Low similarity' : 'Very low similarity',
})

function cosineWordSimilarity(text1: string, text2: string): number {
  const left = frequency(splitWords(text1)), right = frequency(splitWords(text2))
  let dot = 0, ln = 0, rn = 0
  for (const [w, lv] of left) { ln += lv * lv; const rv = right.get(w); if (rv !== undefined) dot += lv * rv }
  for (const rv of right.values()) rn += rv * rv
  return ln === 0 || rn === 0 ? 0 : dot / Math.sqrt(ln * rn)
}

function cosineVectors(left: readonly number[], right: readonly number[]): number {
  if (left.length !== right.length || left.length === 0) throw new Error('semantic embedding vectors must have one non-zero shared dimension')
  let dot = 0, ln = 0, rn = 0
  for (let i = 0; i < left.length; i += 1) { const a = left[i] ?? 0, b = right[i] ?? 0; dot += a * b; ln += a * a; rn += b * b }
  return ln === 0 || rn === 0 ? 0 : dot / Math.sqrt(ln * rn)
}

function levenshteinDistance(first: string, second: string): number {
  if (first === second) return 0
  const [longer, shorter] = second.length > first.length ? [second, first] : [first, second], m = shorter.length
  let prev = new Int32Array(m + 1), curr = new Int32Array(m + 1)
  for (let j = 0; j <= m; j += 1) prev[j] = j
  for (let i = 0; i < longer.length; i += 1) {
    curr[0] = i + 1
    const src = longer.charCodeAt(i)
    for (let j = 0; j < m; j += 1) {
      const del = curr[j]! + 1, ins = prev[j + 1]! + 1, sub = prev[j]! + (src === shorter.charCodeAt(j) ? 0 : 1)
      curr[j + 1] = del < ins ? (del < sub ? del : sub) : (ins < sub ? ins : sub)
    }
    const tmp = prev; prev = curr; curr = tmp
  }
  return prev[m]!
}

function extractMatches(text: string, pattern: RegExp, transform?: (v: string) => string): string[] {
  const seen = new Set<string>(), out: string[] = []
  for (const m of text.matchAll(pattern)) {
    const v = transform ? transform(m[0]) : m[0]
    if (!v || seen.has(v)) continue
    seen.add(v); out.push(v)
    if (out.length >= MAX_RETURNED) break
  }
  return out
}

const countIncludes = (haystack: string, needles: readonly string[]): number => { let c = 0; for (const n of needles) if (haystack.includes(n)) c += 1; return c }
const splitSentences = (t: string): string[] => t.split(/[.!?]+/u).map(s => s.trim()).filter(Boolean)
const tokenize = (t: string): string[] => t.toLowerCase().match(/[\p{L}\p{N}]+(?:['’-][\p{L}\p{N}]+)*/gu) ?? []
const splitWords = (t: string): string[] => t.toLowerCase().split(/\s+/u).filter(Boolean)
function frequency(values: readonly string[]): Map<string, number> { const map = new Map<string, number>(); for (const v of values) map.set(v, (map.get(v) ?? 0) + 1); return map }
const mostFrequent = (values: ReadonlyMap<string, number>, max: number): string[] =>
  [...values.entries()].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0)).slice(0, max).map(([v]) => v)

function embeddingInputTexts(inputs: JsonObject): string[] {
  const v = inputs.text
  if (typeof v === 'string') return [v]
  if (!Array.isArray(v) || v.some(i => typeof i !== 'string')) throw new ValidationError('text', 'must be a string or an array of strings', v)
  return [...v] as string[]
}
function textValue(inputs: JsonObject, field: string): string { const v = inputs[field]; if (typeof v !== 'string') throw new ValidationError(field, 'must be a string', v); return v }
function optBoundedInt(inputs: JsonObject, field: string, min: number, max: number): number | undefined {
  const v = inputs[field]; if (v === undefined) return undefined
  if (typeof v !== 'number' || !Number.isInteger(v) || v < min || v > max) throw new ValidationError(field, `must be an integer between ${min} and ${max}`, v)
  return v
}
