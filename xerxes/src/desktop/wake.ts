// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { LookScope } from './screenLookShared.js'

export type WakeName = 'Artemis' | 'Xerxes' | 'both'
/** One spoken name. 'both' is a listening preference, never what was heard. */
export type WakeWord = Exclude<WakeName, 'both'>

/** The name an utterance woke with, or undefined unless it is a listened-for name on its own. */
export function wakeWordIn(words: string, name: WakeName = 'Artemis'): WakeWord | undefined {
  const phrase = words.trim().replace(/^hey[\s,]+/iu, '').replace(/[.!?…]+$/u, '')
  if (name !== 'Xerxes' && /^(?:artemis|artimus|artimuses|art\s+miss|artem\s+is|artemiss|artemys)$/iu.test(phrase)) return 'Artemis'
  if (name !== 'Artemis' && /^xerxes$/iu.test(phrase)) return 'Xerxes'
  return undefined
}
export function wakeMatches(words: string, name: WakeName = 'Artemis'): boolean {
  return wakeWordIn(words, name) !== undefined
}

/** A spoken control the call handles itself. It never reaches the model. */
export type VoiceControl = 'end' | 'mute' | 'unmute'

// Fillers and forms of address around a command, never inside it.
const CONTROL_LEAD = /^(?:(?:hey|hi|ok|okay|alright|all right|right|so|well|please|thanks|thank you|uh+|um+|erm+|hmm+|xerxes|artemis|can you|could you|would you|will you|lets) )+/u
const CONTROL_TAIL = /(?: (?:please|now|then|thanks|thank you|xerxes|artemis|for now|for today))+$/u
const MIC = '(?:the )?(?:mic|microphone)'
const UNMUTE = new RegExp(`^(?:un ?mute(?: your ?self| me| ${MIC})?|(?:start|resume) listening|turn (?:back )?on ${MIC}|turn ${MIC} (?:back )?on)$`, 'u')
const MUTE = new RegExp(`^(?:(?:mute|moot)(?: your ?self| me| ${MIC})?|go on mute|stop (?:listening|listing)(?: to me)?|turn off ${MIC}|turn ${MIC} off)$`, 'u')
// Common recognizer slips: "buy"/"by" for "bye", "clothes" for "close", "and the" for "end the".
const END = new RegExp('^(?:' + [
  '(?:good ?)?(?:bye|buy|by)(?: ?(?:bye|buy|by))?',
  'hang up(?: the call)?',
  '(?:end|close|clothes|closed|cloze|exit|quit|leave|stop|finish)(?: (?:the|this|our|my))? ' +
    '(?:voice (?:overlay|over lay|orb)|overlay|over lay|overlays|orb|voice(?: mode| chat| call)?|live voice|call|conversation)',
  // "and" stands in for "end", but "and call" can be the tail of a paused request ("…and call Sam"),
  // so a call needs an article after "and".
  'and(?: (?:the|this))? (?:conversation|overlay|live voice)',
  'and (?:the|this) call',
].join('|') + ')$', 'u')

/** A short utterance that is only a call control, tolerant of punctuation,
 * fillers and common recognizer slips. Any other content, such as "mute the
 * notifications" or "don't close the overlay", returns undefined. */
export function voiceControl(words: string): VoiceControl | undefined {
  const phrase = words.toLowerCase().replace(/['’]/gu, '').replace(/[^\p{L}\p{N}]+/gu, ' ').trim()
    .replace(CONTROL_LEAD, '').replace(CONTROL_TAIL, '')
  if (UNMUTE.test(phrase)) return 'unmute'
  if (MUTE.test(phrase)) return 'mute'
  return END.test(phrase) ? 'end' : undefined
}

export function handsFreeCommand(words: string): 'end' | 'mute' | 'ignore' | 'send' {
  const phrase = words.trim().replace(/[.!?…]+$/u, '')
  const control = voiceControl(phrase)
  // Hands-free mute turns wake off. A muted call ends, so a spoken unmute is only swallowed.
  if (control === 'mute' || /^turn off wake word$/iu.test(phrase)) return 'mute'
  // Without a foreground turn to cancel, a bare stop or cancel ends the call.
  if (control === 'end' || /^(?:stop|cancel)$/iu.test(phrase)) return 'end'
  return !phrase || control === 'unmute' || wakeMatches(phrase, 'both') ? 'ignore' : 'send'
}

export function commandPhrase(words: string): string {
  return words.trim().toLowerCase().replace(/’/gu, "'").replace(/\s+/gu, ' ')
    .replace(/[.!?…]+$/u, '').replace(/^(?:hey )?(?:artemis|xerxes)[, ]+/u, '')
    .replace(/^(?:(?:please|can you|could you|would you)[, ]+)+/u, '').replace(/,? please$/u, '')
}

/** A whole phrase may open a picker, never grant capture. Prefer a window for vague references. */
export function screenScope(words: string): LookScope | undefined {
  const phrase = commandPhrase(words)
  if (/^(?:look at this|what(?:'s| is) this|explain this|what am i looking at|explain (?:the|this) error on (?:my|the) screen)$/u.test(phrase)) return 'window'
  const match = /^(?:see|look at|check|read|explain|describe|what(?:'s| is)(?: on)?|tell me (?:about|what(?:'s| is) on)) (?:my|the|this|a) (screen|display|window|page|(?:selected )?(?:region|area))$/u.exec(phrase)
  if (!match) return undefined
  if (match[1] === 'display' || match[1] === 'screen') return 'display'
  return match[1] === 'window' || match[1] === 'page' ? 'window' : 'region'
}

export const screenRequest = (words: string): boolean => screenScope(words) !== undefined
