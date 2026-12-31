// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { parseFactoryRun, validateFactoryBrief, type FactoryAction, type FactoryBrief, type FactoryRun } from '../../client/factory.js'
import { parseUnifiedDiff, type DiffLine } from '../../ui/lib/gitDiff.js'

// Only substitute an automatic placeholder on a known private build. A name
// like “Factory · monthly reports” is a real title, not a legacy timestamp.
const datedTitle = /^Factory · [A-Z][a-z]{2} \d{1,2}(?: at|,)? \d{1,2}:\d{2}(?:\s[AP]M)?$/
export function factoryDisplayTitle(saved: string, generated?: string): string {
  if (saved.trim() && saved !== 'Darius Immortals' && !datedTitle.test(saved)) return saved
  return generated ?? 'Darius Immortals'
}
export const unnamedFactoryTitle = (title: string): boolean => factoryDisplayTitle(title) === 'Darius Immortals'

// Discussion temporarily unmounts the editor. The checks and the owner's gates
// are one unsent draft, kept in this renderer only until Start or a new proposal.
export interface FactoryBuildOptions { fullReview: boolean; render: boolean; localAccess: boolean; waitingFor: string }
interface BriefState { options?: FactoryBuildOptions; failedCheck?: number; wish?: string }
const edits = new Map<string, BriefState & { original: string; draft: FactoryBrief }>()
const draftKey = (run: FactoryRun) => JSON.stringify([run.sessionId, run.id])

export function rememberFactoryBrief(run: FactoryRun, draft: FactoryBrief | null, state: BriefState = {}): void {
  const key = draftKey(run)
  edits.delete(key)
  const original = run.brief ?? run.proposal
  if (!draft || run.stage !== 'brief' || run.status !== 'ready' || !original) return
  if (edits.size >= 64) edits.delete(edits.keys().next().value!)
  edits.set(key, { original: JSON.stringify(original), draft, ...state })
}

export function factoryBriefEdit(run: FactoryRun) {
  const edit = edits.get(draftKey(run))
  return edit && edit.original === JSON.stringify(run.brief ?? run.proposal) ? edit : undefined
}

/** Explain the shared parser's refusal without maintaining a second command allow-list. */
export function factoryBriefError(brief: FactoryBrief): string {
  return validateFactoryBrief(brief).problem?.message ?? ''
}

/** Count the real patch, not the shared viewer's bounded/shortened rows. Git
 * prefixes every source line, so a literal diff header in a hunk is harmless. */
export interface FactoryFile { path: string; status: 'new' | 'deleted' | 'changed'; additions: number; deletions: number; patch: string }
export function factoryFiles(diff: string): FactoryFile[] {
  const starts = Array.from(diff.matchAll(/(?:^|\n)(?=diff --git )/g), m => m.index + m[0].length)
  return starts.map((start, index) => {
    const patch = diff.slice(start, starts[index + 1])
    const header = patch.split('\n', 1)[0]!
    const parsed = parseUnifiedDiff(header)
    const path = parsed.truncated ? header : parsed.lines[0]?.text ?? header
    let additions = 0, deletions = 0
    const hunk = patch.indexOf('\n@@ ')
    if (hunk >= 0) {
      for (let i = hunk; i < patch.length; i++) {
        if (patch[i] !== '\n') continue
        if (patch[i + 1] === '+') additions++
        if (patch[i + 1] === '-') deletions++
      }
    }
    const head = hunk < 0 ? patch : patch.slice(0, hunk)
    const status = head.includes('\nnew file mode ') ? 'new' as const : head.includes('\ndeleted file mode ') ? 'deleted' as const : 'changed' as const
    return { path, status, additions, deletions, patch }
  })
}

/** Every line of one file's patch for the coloured view, or null when that view would leave something out
 * (binary data, say). Never ask an owner to approve content the page did not show. */
export function factoryFileLines(patch: string): DiffLine[] | null {
  const { lines, truncated } = parseUnifiedDiff(patch, { maxBytes: Infinity, maxLines: Infinity, maxRowChars: Infinity })
  const hunk = patch.indexOf('\n@@ '), head = hunk < 0 ? patch : patch.slice(0, hunk)
  const text = (rows: readonly string[]): number => rows.filter(row => row.trim()).length
  const names = head.split('\n').filter(row => /^(?:---|\+\+\+)/.test(row)).length
  if (truncated || !lines.length || text(patch.split('\n')) - names !== text(lines.map(line => line.text))) return null
  // The header already names the file and says whether it is new or gone. An unusual mode still shows.
  return lines.filter(line => line.kind !== 'file' && !(line.kind === 'meta' && /^(?:index |new file mode 100644$|deleted file mode )/.test(line.text)))
}

/** An earlier review never authorizes a replacement patch or a changed destination. */
export function factoryApplyAction(run: FactoryRun, viewed: FactoryRun | null): FactoryAction | null {
  if (!viewed || run.stage !== 'handoff' || run.status !== 'ready' || !run.reviewId || !run.destinationState
    || viewed.stage !== 'handoff' || viewed.status !== 'ready' || viewed.id !== run.id || viewed.sessionId !== run.sessionId
    || viewed.revision !== run.revision || viewed.workspaceId !== run.workspaceId || viewed.diff !== run.diff
    || viewed.reviewId !== run.reviewId || viewed.destinationState !== run.destinationState || !parseFactoryRun(run)) return null
  return { action: 'apply', reviewId: run.reviewId, destinationState: run.destinationState }
}

interface PreviewBlock { heading: boolean; text: string }
const entities = new Map([['amp', '&'], ['lt', '<'], ['gt', '>'], ['quot', '"'], ['apos', "'"], ['nbsp', ' ']])

/** Text outline only. Never hand source to a browser parser (even detached documents
 * can fetch resources). No input tag name, attribute or URL becomes a React prop. */
export function factoryHtmlBlocks(source: string): PreviewBlock[] {
  const blocks: PreviewBlock[] = []
  let heading = false, skip = '', text = ''
  const flush = (): void => {
    const value = text.trim().replace(/\s+/g, ' ').replace(/&(\w+);/g, (entity, name: string) => entities.get(name) ?? entity)
    if (value) blocks.push({ heading, text: value })
    text = ''
  }
  for (const [token] of source.matchAll(/<[^<>]*>|[^<]+|</g)) {
    if (blocks.length >= 512) return [] // Fall back to the bounded plain source.
    if (!token.startsWith('<') || token === '<') {
      if (!skip) text += token
      continue
    }
    const tag = /^<(\/?)([\w:-]+)/.exec(token)
    const name = tag?.[2]?.toLowerCase()
    if (!name) continue
    const closing = tag?.[1] === '/'
    if (skip) {
      if (closing && name === skip) skip = ''
    } else if (!closing && /^(head|script|style|template|svg|math|iframe|object|noscript)$/.test(name)) {
      if (!token.endsWith('/>')) skip = name
    } else if (/^(h[1-6]|p|br|div|section|article|main|header|footer|li|tr|td|th|pre|hr)$/.test(name)) {
      flush()
      heading = !closing && /^h[1-6]$/.test(name)
    }
  }
  flush()
  return blocks
}

const structural = /^\s*(?:[-*+]\s|\d+[.)]\s|#{1,6}\s|>|\||\s{2,}\S)/
const opening = /^(\s*(?:(?:[-*+]|\d+[.)])\s+)?)(\p{Lu}[\p{L} ]{2,31}:)(?=\s|$)/u

/** Requests and briefs are plain text in which every line stands alone. Keep those breaks and stress "Label:" openings. */
export function factoryMarkdown(text: string): string {
  const out: string[] = []
  let fenced = false
  for (const line of text.replaceAll('\r\n', '\n').split('\n')) {
    const fence = /^\s*(?:```|~~~)/.test(line)
    if (fenced || fence) { out.push(line); if (fence) fenced = !fenced; continue }
    if (line.trim() && !structural.test(line) && out.at(-1)?.trim()) out.push('')
    out.push(line.replace(opening, '$1**$2**'))
  }
  return out.join('\n')
}
