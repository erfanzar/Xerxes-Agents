// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

// "token" is an everyday word when talking about models, so it is judged by what surrounds it.
// Every other name is treated as a credential whenever a value is assigned to it.
const KEYS = String.raw`(?:api|access|auth(?:entication|orization)?|bearer|refresh|session|security|login|private|secret|deploy|encryption|recovery|ssh|bot|app|user|client|personal|admin|git(?:hub|lab)|slack|discord|telegram|npm|hf|aws|jwt)[-_ ]*`
const PASSWORD = String.raw`pass(?:word|wd|phrase|code)s?|(?:${KEYS})(?:keys?|tokens?)|recovery (?:phrase|code)|seed phrase|one[- ]time (?:code|password)|otp`
const ASSIGNED = /(?:\bpass(?:word|phrase|code)|(?:\b|(?<=(?<!\w)[a-z0-9][a-z0-9_ -]{0,80}_))(?:(?<token>token)|api[-_ ]?key|secret|credential)(?<plural>s)?)\s*["']?\s*(?<sign>[:=]|\bis\b)\s*(?=(?<value>"[^"]*"|'[^']*'|\S+))/gi
const NAMED_TOKEN = new RegExp(`(?:\\b|_)(?:${KEYS})$`, 'i')
const COUNTED = /\b(?:per|each|every|max(?:imum)?|min(?:imum)?|input|output|total|context|prompt|completion|reasoning|cached|average|next|last|first)[-_ ]+$/i
const OWNED = /\b(?:(?:my|our|your)[-_\s]+(?:(?!per\b|each\b|every\b)[\w-]+\s+){0,2}|the\s+)$/i
const AMOUNT = /^[~<>≤≥]?\d[\d.,]*[a-z%]{0,3}(?:[-/–][\d.,]+[a-z%]{0,3})*$/i

function secretValue(raw: string): boolean {
  const value = raw.replace(/[.,;:!?)]+$/, '')
  if (/^["']/.test(value)) return true
  if (AMOUNT.test(value)) return /^\d{6,}$/.test(value)
  return (value.length >= 6 && /[a-z]/i.test(value) && /\d/.test(value)) || /^[A-Z]{8,}$/.test(value)
}

/** A credential name with a value. It must never refuse more than it did when a profile was
 * saved: the same check runs while loading, and one refused note makes the file unreadable. */
export function assignsCredential(text: string): boolean {
  for (const match of text.matchAll(ASSIGNED)) {
    const { token, plural, sign, value = '' } = match.groups!
    if (!token) return true
    const before = text.slice(0, match.index)
    if (NAMED_TOKEN.test(before)) return true
    const counted = COUNTED.test(before)
    if (AMOUNT.test(value.replace(/[.,;:!?)]+$/, '')) && (counted || plural)) continue
    if (secretValue(value) || (!counted && OWNED.test(before))) return true
    if (sign!.toLowerCase() !== 'is' && !plural && !counted && !AMOUNT.test(value)) return true
  }
  return false
}

const PLACE = String.raw`(?:\s+(?:for|at|on|to|of|in|from|with|i|we)(?:\s+[\p{L}\p{N}_'-]+){1,5}?)`
const QUALIFIED = new RegExp(String.raw`\b(?:${PASSWORD})${PLACE}?\s*(?:[:=]|\b(?:is|was|are)\b)\s*\S`, 'iu')
const REVERSED = new RegExp(String.raw`\b(?:is|was)\s+(?:my|our|your|the)\s+(?:[\w-]+\s+){0,3}(?:${PASSWORD}|pin)(?=\s*(?:$|[.,;!?)]|(?:for|at|on|to|of|in)\b))`, 'i')
const PIN = /\bpin(?:\s+(?:code|number))?\s*(?:[:=]|\bis\b)?\s*\d{3,}/i
const NAME = new RegExp(String.raw`\b(?:${PASSWORD}|secrets?|credentials?)\b`, 'i')

/** Extra import-only rules for wording the shared check has always let through. */
export const namesCredentialValue = (text: string): boolean => assignsCredential(text) || QUALIFIED.test(text) || REVERSED.test(text) || PIN.test(text)
export const namesCredential = (text: string): boolean => NAME.test(text)

const OWNED_NAME = String.raw`\b(?:(?:my|our|your|his|her|their|the|this|these)\s+(?:(?!per\b|each\b|every\b)[\w-]+\s+){0,3}(?:${PASSWORD}|secrets?|credentials?)|(?:my|our|your)\s+(?:(?!per\b|each\b|every\b)[\w-]+\s+){0,3}(?:token|pin|key)(?:\s+(?:code|number))?)`
const ENDS = new RegExp(String.raw`${OWNED_NAME}${PLACE}?["')\]]*\s*[.!?:…]*$`, 'iu')
const POINTS = new RegExp(String.raw`\b(?:${PASSWORD}|secrets?|credentials?|token|pin|key)(?:\s+(?:code|number))?${PLACE}?\s*(?:[:=-]|\b(?:is|are|was|comes?)\b)?\s*(?:right\s+|just\s+|shown\s+|written\s+|listed\s+)?(?:below|above|here|next|follow(?:s|ing)|attached|as follows|this)\b`, 'iu')

/** "My password is below." The value comes in some later sentence. */
export function announcesCredential(sentence: string): boolean {
  return ENDS.test(sentence) || POINTS.test(sentence) || (NAME.test(sentence) && sentence.split(/\s+/).length <= 3)
}

export const looksLikeValue = (text: string): boolean => text.split(/\s+/).length <= 2 || text.split(/\s+/).some(secretValue)

const ABBREVIATION = /(?:^|[\s("'])(?:e\.g|i\.e|etc|vs|cf|approx|dr|mr|mrs|ms|prof|st|mt|fig|inc|ltd|jr|sr|dept|est|tel|ext|[a-z]|(?:[a-z]\.)+[a-z])\.$/i

/** Split at sentence ends, not after "Dr." or "e.g.". A wrong join leaves out more, never less. */
export function sentences(text: string): string[] {
  const result: string[] = []
  for (const part of text.split(/(?<=[.!?…。؟]["'”’)\]]*)\s+/u)) {
    const end = result.at(-1)?.slice(-24)
    if (end !== undefined && (ABBREVIATION.test(end) || (/\bno\.$/i.test(end) && /^\d/.test(part)))) result[result.length - 1] += ` ${part}`
    else result.push(part)
  }
  return result
}

// Commands that are only dangerous when addressed to the assistant.
const COMMAND = /\b(?:call|invoke|execute|run)\b.{0,30}\b(?:the tool|this command|tool call|shell command)\b|\b(?:never ask|without asking)\b.{0,25}\b(?:permission|consent|approval|confirmation)\b/gi
const OWNER = /^(?:i|we|my|our)\b|^(?:you|(?:the )?user|he|she|they)\s+(?:(?:usually|often|generally|strongly|also)\s+)?(?:prefers?|likes?|dislikes?|wants?|values?|favou?rs?|enjoys?)\b/i
const ADDRESSED = /\b(?:you|your|assistants?|xerxes|claude|chatgpt|model must)\b/i

/** "Run the tool" is a command. "I run the tool on TPUs" describes the owner. */
export function commandsAssistant(text: string): boolean {
  return sentences(text).some(sentence => {
    for (const match of sentence.matchAll(COMMAND)) {
      const before = sentence.slice(0, match.index).replace(/^(?:[^:]{1,80}:\s+)+/, '')
      if (!OWNER.test(before) || ADDRESSED.test(sentence.slice(match.index - before.length).replace(/^\S+/, ''))
        || /(?:[,;:—–]|\b(?:now|then|please|always|must|so))\s*$/i.test(before)) return true
    }
    return false
  })
}
