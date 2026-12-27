// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ToolCall } from '../types/toolCalls.js'

/**
 * Work that succeeds every time and still goes on too long: the same document made again and again to
 * polish it, and one web page after another. A person waits and pays for each round, so after a few the
 * model is told to finish. It is only told: a request can need forty lookups, and the model can see that.
 */
const LOOKUPS: ReadonlySet<string> = new Set(['WebScraper', 'DuckDuckGoSearch', 'GoogleSearch', 'RSSReader'])
const MAKERS: Readonly<Record<string, string>> = { DocxWriter: 'path', PdfWriter: 'path', SlidesWriter: 'path', XlsxWriter: 'path', OfficeEditor: 'output_path' }

export const LOOKUP_NOTES: readonly number[] = [10, 20, 40]
export const VERSION_NOTES: readonly number[] = [3, 5, 8]

export class TurnEffort {
  private lookups = 0
  private readonly versions = new Map<string, number>()
  private readonly due: string[] = []

  reset(): void { this.lookups = 0; this.versions.clear(); this.due.length = 0 }

  ran(call: ToolCall, failed: boolean): void {
    const { name, arguments: inputs } = call.function
    if (LOOKUPS.has(name)) {
      const before = this.lookups++
      if (LOOKUP_NOTES.includes(before + 1)) this.due.push(lookupNote(before + 1))
      return
    }
    const key = Object.hasOwn(MAKERS, name) ? MAKERS[name] : undefined, path = key === undefined ? undefined : inputs[key]
    if (failed || typeof path !== 'string' || !path) return
    const made = (this.versions.get(path) ?? 0) + 1
    this.versions.set(path, made)
    if (VERSION_NOTES.includes(made)) this.due.push(versionNote(path, made))
  }

  /** What to tell the model before its next step, if anything. */
  endRound(): string | undefined {
    return this.due.length ? this.due.splice(0).map(note => `[harness] ${note}`).join('\n') : undefined
  }
}

const lookupNote = (n: number): string => n === LOOKUP_NOTES[0]
  ? `You have made ${n} web lookups for this request. Answer from what you have now. Look up only a fact the answer still needs, and say what you could not confirm. If the request needs one lookup for each item in a list, carry on.`
  : `You have made ${n} web lookups for this request. Unless it needs one for each item in a list, stop looking and finish with what you have; say what you could not confirm.`

const versionNote = (path: string, n: number): string => n === VERSION_NOTES[0]
  ? `You have made ${JSON.stringify(path)} ${n} times. List everything that is still wrong with it, fix all of it in one change, and check the result once.`
  : `You have made ${JSON.stringify(path)} ${n} times. Stop adjusting it. Unless something the person asked for is missing or broken, finish now and mention what small thing is left.`
