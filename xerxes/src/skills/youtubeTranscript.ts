// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { asRecord, stringValue } from '../core/parse.js'
import { requireSkillText, skillFetchText, skillJsonArray, skillJsonObject, type SkillFetch, type SkillJsonObject } from './http.js'

export interface YoutubeTranscriptSegment { readonly duration: number; readonly start: number; readonly text: string }
export interface YoutubeTranscriptOptions { readonly languages?: readonly string[]; readonly signal?: AbortSignal }
export interface YoutubeTranscriptClientOptions { readonly fetchImplementation?: SkillFetch; readonly watchUrl?: string }
export interface YoutubeTranscriptSummary {
  readonly duration: string; readonly fullText: string; readonly segmentCount: number
  readonly timestampedText?: string; readonly videoId: string
}

export class YoutubeTranscriptUnavailableError extends Error {
  constructor(message: string, options: { readonly cause?: unknown } = {}) { super(message, options); this.name = 'YoutubeTranscriptUnavailableError' }
}

const YT_USER_AGENT = 'Xerxes/1.0 (youtube-content skill)'
const PLAYER_MARKERS = ['ytInitialPlayerResponse =', 'var ytInitialPlayerResponse =', 'window["ytInitialPlayerResponse"] ='] as const
const YT_URL_RE = /(?:[?&]v=|youtu\.be\/|\/shorts\/|\/embed\/|\/live\/)([A-Za-z0-9_-]{11})(?:[?&#/]|$)/
const YT_ID_RE = /^([A-Za-z0-9_-]{11})$/
const TIMED_TEXT_RE = /<text\b([^>]*)>([\s\S]*?)<\/text\s*>/gi
const START_ATTR_RE = /\bstart\s*=\s*(["'])(.*?)\1/i
const DUR_ATTR_RE = /\bdur\s*=\s*(["'])(.*?)\1/i
const HTML_ENTITIES: Readonly<Record<string, string>> = { '&lt;': '<', '&gt;': '>', '&quot;': '"', '&apos;': "'", '&amp;': '&' }
const HTML_ENTITY_RE = /&(?:#x([\da-f]+)|#(\d+)|lt|gt|quot|apos|amp);/gi

export function extractYoutubeVideoId(urlOrId: string): string {
  const candidate = requireSkillText(urlOrId, 'urlOrId')
  return (YT_URL_RE.exec(candidate) ?? YT_ID_RE.exec(candidate))?.[1] ?? candidate
}

export function formatYoutubeTimestamp(seconds: number): string {
  if (!Number.isFinite(seconds)) throw new RangeError('seconds must be finite')
  const total = Math.trunc(seconds), hours = Math.trunc(total / 3_600), rem = total % 3_600
  const mins = Math.trunc(rem / 60), secs = String(rem % 60).padStart(2, '0')
  return hours > 0 ? `${hours}:${String(mins).padStart(2, '0')}:${secs}` : `${mins}:${secs}`
}

export function summarizeYoutubeTranscript(
  videoId: string, segments: readonly YoutubeTranscriptSegment[], options: { readonly timestamps?: boolean } = {},
): YoutubeTranscriptSummary {
  const normalizedVideoId = requireSkillText(videoId, 'videoId'), last = segments.at(-1)
  const timestampedText = options.timestamps ? segments.map(s => `${formatYoutubeTimestamp(s.start)} ${s.text}`).join('\n') : undefined
  return {
    duration: last === undefined ? '0:00' : formatYoutubeTimestamp(last.start + last.duration),
    fullText: segments.map(s => s.text).join(' '), segmentCount: segments.length,
    ...(timestampedText === undefined ? {} : { timestampedText }), videoId: normalizedVideoId,
  }
}

export function parseYoutubeJson3Transcript(payload: string): readonly YoutubeTranscriptSegment[] {
  let parsed: unknown
  try { parsed = JSON.parse(payload) as unknown }
  catch (error) { throw new YoutubeTranscriptUnavailableError('caption response was not valid json3', { cause: error }) }
  const root = skillJsonObject(parsed, 'YouTube json3 transcript'), segments: YoutubeTranscriptSegment[] = []
  for (const [i, event] of skillJsonArray(root.events ?? [], 'YouTube json3 events').entries()) {
    const rec = skillJsonObject(event, `YouTube json3 event ${i}`)
    const text = skillJsonArray(rec.segs ?? [], `YouTube json3 event ${i} segments`)
      .map((f, fi) => stringValue(skillJsonObject(f, `YouTube json3 event ${i} segment ${fi}`).utf8)).join('')
    if (text) segments.push({ duration: msToSeconds(rec.dDurationMs ?? 0, `YouTube json3 event ${i} dDurationMs`), start: msToSeconds(rec.tStartMs, `YouTube json3 event ${i} tStartMs`), text: cleanText(text) })
  }
  return segments
}

export function parseYoutubeTimedText(payload: string): readonly YoutubeTranscriptSegment[] {
  const segments: YoutubeTranscriptSegment[] = []
  for (const m of payload.matchAll(TIMED_TEXT_RE)) {
    const attrs = m[1] ?? '', start = numericAttr(attrs, START_ATTR_RE)
    if (start !== undefined) segments.push({ duration: numericAttr(attrs, DUR_ATTR_RE) ?? 0, start, text: cleanText(m[2] ?? '') })
  }
  return segments
}

export class YoutubeTranscriptClient {
  private readonly fetchImplementation: SkillFetch
  private readonly watchUrl: string
  constructor(options: YoutubeTranscriptClientOptions = {}) {
    this.fetchImplementation = options.fetchImplementation ?? fetch
    this.watchUrl = (options.watchUrl ?? 'https://www.youtube.com/watch').replace(/\?+$/, '')
  }

  async fetchTranscript(videoOrId: string, options: YoutubeTranscriptOptions = {}): Promise<readonly YoutubeTranscriptSegment[]> {
    const watch = new URL(this.watchUrl), signal = options.signal === undefined ? {} : { signal: options.signal }
    watch.searchParams.set('v', extractYoutubeVideoId(videoOrId))
    const langs = options.languages?.map(l => l.trim()).filter(Boolean) ?? []
    const page = await skillFetchText(this.fetchImplementation, watch, {
      headers: { Accept: 'text/html,application/xhtml+xml', 'Accept-Language': langs.length ? langs.join(',') : 'en-US,en;q=0.9', 'User-Agent': YT_USER_AGENT }, ...signal,
    })
    const track = selectCaptionTrack(captionTracks(extractYoutubePlayerResponse(page)), options.languages)
    if (!track) throw new YoutubeTranscriptUnavailableError(options.languages?.length ? `No transcript found for requested languages: ${options.languages.join(', ')}` : 'No transcript found for this video.')
    const captionsUrl = new URL(track.url.replaceAll('&amp;', '&'))
    captionsUrl.searchParams.set('fmt', 'json3')
    const transcript = await skillFetchText(this.fetchImplementation, captionsUrl, {
      headers: { Accept: 'application/json, text/xml;q=0.9', 'User-Agent': YT_USER_AGENT }, ...signal,
    })
    const segments = transcript.trimStart().startsWith('{') ? parseYoutubeJson3Transcript(transcript) : parseYoutubeTimedText(transcript)
    if (!segments.length) throw new YoutubeTranscriptUnavailableError('No transcript segments found for this video.')
    return segments
  }

  async summarize(videoOrId: string, options: YoutubeTranscriptOptions & { readonly timestamps?: boolean } = {}): Promise<YoutubeTranscriptSummary> {
    const videoId = extractYoutubeVideoId(videoOrId)
    return summarizeYoutubeTranscript(videoId, await this.fetchTranscript(videoId, options), options.timestamps === undefined ? {} : { timestamps: options.timestamps })
  }
}

interface CaptionTrack { readonly languageCode: string; readonly url: string }

function extractYoutubePlayerResponse(page: string): SkillJsonObject {
  for (const marker of PLAYER_MARKERS) {
    const start = page.indexOf(marker), objStart = start < 0 ? -1 : page.indexOf('{', start + marker.length)
    const json = objStart < 0 ? undefined : balancedJsonObject(page, objStart)
    if (json !== undefined) { try { return skillJsonObject(JSON.parse(json) as unknown, 'YouTube player response') } catch {} }
  }
  throw new YoutubeTranscriptUnavailableError('Unable to locate YouTube caption metadata.')
}

function balancedJsonObject(source: string, start: number): string | undefined {
  let depth = 0, escaped = false, quote: '"' | "'" | undefined
  for (let i = start; i < source.length; i += 1) {
    const ch = source[i]
    if (quote !== undefined) { if (escaped) escaped = false; else if (ch === '\\') escaped = true; else if (ch === quote) quote = undefined }
    else if (ch === '"' || ch === "'") quote = ch
    else if (ch === '{') depth += 1
    else if (ch === '}' && --depth === 0) return source.slice(start, i + 1)
  }
  return undefined
}

function captionTracks(response: SkillJsonObject): readonly CaptionTrack[] {
  const renderer = asRecord(asRecord(response.captions)?.playerCaptionsTracklistRenderer)
  return (renderer ? skillJsonArray(renderer.captionTracks ?? [], 'YouTube caption tracks') : []).flatMap((v, i) => {
    const t = skillJsonObject(v, `YouTube caption track ${i}`), url = stringValue(t.baseUrl)
    return url ? [{ languageCode: stringValue(t.languageCode), url }] : []
  })
}

function selectCaptionTrack(tracks: readonly CaptionTrack[], languages: readonly string[] | undefined): CaptionTrack | undefined {
  if (!languages?.length) return tracks[0]
  for (const req of languages) { const hit = tracks.find(t => t.languageCode.toLowerCase() === req.trim().toLowerCase()); if (hit) return hit }
  return undefined
}

const msToSeconds = (value: unknown, context: string): number => {
  const n = typeof value === 'number' ? value : typeof value === 'string' ? Number(value) : Number.NaN
  if (!Number.isFinite(n)) throw new YoutubeTranscriptUnavailableError(`${context} must be numeric`)
  return n / 1_000
}
const numericAttr = (attrs: string, re: RegExp): number | undefined => {
  const raw = re.exec(attrs)?.[2], n = raw === undefined ? Number.NaN : Number(raw)
  return Number.isFinite(n) ? n : undefined
}
const cleanText = (value: string): string =>
  value.replace(HTML_ENTITY_RE, (w, h?: string, d?: string) => {
    if (h === undefined && d === undefined) return HTML_ENTITIES[w.toLowerCase()] ?? w
    const c = Number.parseInt(h ?? d ?? '', h !== undefined ? 16 : 10)
    return Number.isSafeInteger(c) && c > 0 && c <= 0x10ffff && (c < 0xd800 || c > 0xdfff) ? String.fromCodePoint(c) : w
  }).replace(/\s+/g, ' ').trim()
