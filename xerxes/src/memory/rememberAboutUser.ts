// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ProfileDraft } from '../client/personalization.js'
import { extractProfileDrafts, isMomentary, profileTextProblem, searchable } from '../client/personalizationRecall.js'
import { searchTerms } from '../client/textRank.js'
import type { JsonObject } from '../types/toolCalls.js'
import { PersonalizationError, type PersonalizationStore, type ProfileContext } from './personalization.js'

export type RememberAboutUser = (note: ProfileDraft) => Promise<JsonObject>
/** One turn's access to the owner's notes. `saved` turns true once a requested fact is in them. */
export interface RememberTurn { readonly save: RememberAboutUser; readonly saved: () => boolean }

// A longer message is probably a pasted document, whose words are not the user's own request.
const MAX_REQUEST_CHARS = 2_000
const NOT_A_REQUEST = /\b(?:don't|do not|never)\s+(?:remember|memori[sz]e|save|note|add|keep)\b[^.!?\n]*|\b(?:(?:do|did|don't|didn't)\s+(?:you|i|we|they)|i|we|they|not|can't|cannot)\s+(?:still\s+|even\s+|really\s+)?remember\b|\bremember\s+(?:when|what|how|why|where|if|whether)\b/gi
const REQUEST = /\b(?:remember|memori[sz]e|keep in mind|don't forget|do not forget|save (?:this|that|it|my)|note (?:this|that|down|my)|add\b.{0,80}\bto (?:your|my) (?:memory|notes|profile))\b|یادت (?:باشه|باشد|نره|نرود|بمونه|بماند)|به (?:خاطر|یاد) (?:بسپار|داشته باش)|یادداشت کن|فراموش نکن/iu
// Words a model may add while turning "remember I'm vegetarian" into a full sentence.
const CONNECTING = new Set(searchTerms("user prefer like want use don doesn isn aren didn won ve re ll"))
const NEGATION = /\b(?:not|no|never|without|cannot|[a-z]+n't)\b/i
const FORGET_REQUEST = /\b(?:don't|do not|never) forget\b/gi
const FIRST_PERSON = /\b(?:i|my|mine)\b|(?:^|[\s،])من(?=[\s،.!]|$)|م(?=[\s،.!]|$)/iu
// "I want a blue button" asks for work. "I always want short answers" is a standing preference.
const WORK_REQUEST = /\bi(?:'d| would)? (?:want|need|wanna|like you to|like to)\b/i
const STANDING = /\b(?:always|never|every time|from now on|in general|usually)\b/i
const THIS_PROJECT = /\b(?:this|the current) (?:project|repo|repository|codebase|workspace)\b/i

/** Quoted lines and code are someone else's words, even when the user pasted them. */
function ownWords(message: string): string | undefined {
  if (message.length > MAX_REQUEST_CHARS) return undefined
  return searchable(message).replace(/```[\s\S]*?(?:```|$)/g, ' ').replace(/^\s*>.*$/gm, ' ')
}

export function asksToRemember(message: string): boolean {
  const own = ownWords(message)
  return own !== undefined && REQUEST.test(own.replace(NOT_A_REQUEST, ' '))
}

/** True when the note adds nothing to what the user typed and keeps its "not", so web pages and files cannot supply a fact. */
export function usesOwnWords(note: string, message: string): boolean {
  const own = ownWords(message)
  if (own === undefined || NEGATION.test(searchable(note)) !== NEGATION.test(own.replace(FORGET_REQUEST, ' '))) return false
  const typed = new Set(searchTerms(own))
  const terms = searchTerms(note).filter(term => (term.length > 1 || /\p{N}/u.test(term)) && !CONNECTING.has(term))
  return terms.length > 0 && terms.every(term => typed.has(term))
}

/** Stricter than usesOwnWords, for facts nobody asked to save: one sentence must state it about the user as a lasting fact. */
export function statesOwnFact(note: string, message: string): boolean {
  return (ownWords(message) ?? '').split(/(?<=[.!?؟])\s+|\n+/u).some(sentence => !/[?؟]\s*$/u.test(sentence)
    && FIRST_PERSON.test(sentence) && (!WORK_REQUEST.test(sentence) || STANDING.test(sentence))
    && !isMomentary(sentence) && usesOwnWords(note, sentence))
}

/** Plain self-reports in what the user typed, such as "I prefer Bun for tests." Quotes, code and long pastes are skipped. */
export function statedFacts(message: string): ProfileDraft[] {
  return extractProfileDrafts(ownWords(message) ?? '', 'chat', 'global')
    .map(fact => THIS_PROJECT.test(fact.text) ? { ...fact, scope: 'project' } : fact)
}

const refused = (error: string): JsonObject => ({ ok: false, error })

/** The host decides from the typed message whether to save or refuse. Results never contain other saved notes. */
export function rememberTurn(
  turn: { readonly text: string; readonly context: ProfileContext; readonly store: Pick<PersonalizationStore, 'get' | 'learn' | 'remember'> },
  allowed: () => boolean,
): RememberTurn {
  let saved = false
  const { text, context, store } = turn
  return {
    saved: () => saved,
    async save(note) {
      const problem = profileTextProblem(note.text)
      if (problem) return refused(`Not saved. ${problem}`)
      if (!allowed()) return refused('Not saved. This chat can no longer change personal notes.')
      try {
        const profile = await store.get(context)
        if (profile.chatOff) return refused('Not saved. Personal memory is off for this chat, so do not save this anywhere else.')
        const asked = asksToRemember(text)
        if (!profile.enabled) {
          return refused(asked ? 'Not saved as a note, because personal memory is off and it would not be used. Save this fact to the global USER.md instead.'
            : 'Not saved. Personal memory is off and the user did not ask you to remember this. Do not save it elsewhere.')
        }
        if (asked) {
          if (!usesOwnWords(note.text, text)) {
            return refused('Not saved. Write the note using only words from the user\'s message, keep any "not" or "never", and do not add facts from other sources.')
          }
          const outcome = await store.remember(context, note, allowed)
          saved = true
          return { ok: true, status: outcome, scope: note.scope, message: 'Tell the user what you saved. They can change or forget it in Settings, Personalization.' }
        }
        if (!profile.learning) return refused('Not saved. The user did not ask you to remember this, and automatic saving is off. Do not save it elsewhere.')
        if (!statesOwnFact(note.text, text)) {
          return refused('Not saved. Without a request to remember, save only a lasting fact the user states about themselves in this message, in their own words. Do not save it elsewhere.')
        }
        const [outcome] = await store.learn(context, [note], allowed)
        if (outcome === 'forgotten') return refused('Not saved. The user removed this note before. Save it again only if they ask. Do not save it elsewhere.')
        if (outcome !== 'saved' && outcome !== 'updated' && outcome !== 'already_saved') return refused('Not saved. Personal memory is full or was just turned off.')
        return { ok: true, status: outcome, scope: note.scope, message: 'No approval is needed. The user can change or forget it in Settings, Personalization.' }
      } catch (error) {
        return refused(error instanceof PersonalizationError ? `Not saved. ${error.message}` : 'Not saved. Personal notes are unavailable.')
      }
    },
  }
}
