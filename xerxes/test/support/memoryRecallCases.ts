// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { ProfileCategory, ProfileNote, ProfileScope } from '../../src/client/personalization.js'

/** One message and the notes a person would expect the model to know when answering it. */
export interface RecallCase {
  readonly group: 'indirect' | 'wording' | 'direct' | 'project' | 'persian' | 'small' | 'oversized'
  readonly message: string
  readonly notes: readonly ProfileNote[]
  readonly needs: readonly string[]
  readonly never?: readonly string[]
  readonly contextLimit?: number
}

function note(id: string, category: ProfileCategory, text: string, scope: ProfileScope = 'global', updatedAt = 1_000): ProfileNote {
  return { id, category, text, scope, source: 'chatgpt', createdAt: updatedAt, updatedAt }
}

/** About the size and shape of one imported ChatGPT answer. */
export const TYPICAL: readonly ProfileNote[] = [
  note('music', 'preference', 'My favorite music is Daft Punk.'),
  note('food', 'preference', 'I am vegetarian and allergic to peanuts.'),
  note('tea', 'preference', 'I like green tea more than coffee.'),
  note('travel', 'preference', 'I like window seats and short layovers.'),
  note('dark', 'preference', 'I prefer dark interfaces with very little decoration.'),
  note('short', 'communication', 'I prefer short answers with code first.'),
  note('plain', 'communication', 'I dislike marketing language and filler.'),
  note('bun', 'workflow', 'I use Bun instead of Node for JavaScript projects.'),
  note('commits', 'workflow', 'I want small commits with a clear reason in each message.'),
  note('mac', 'workflow', 'My daily computer is a MacBook Pro with an M3 Max chip.'),
  note('home', 'background', 'I live in Toronto.'),
  note('partner', 'background', 'My partner is called Sara and her birthday is in March.'),
  note('job', 'background', 'I work as a machine learning engineer.'),
  note('startup', 'background', 'I am building an agent harness called Xerxes.'),
  note('dog', 'background', 'My dog Pixel is a border collie.'),
  note('jax', 'experience', 'I have years of experience with JAX and TPU training.'),
  note('swift', 'experience', 'I am new to Swift.'),
  note('goal', 'background', 'My goal this year is to run a half marathon.'),
]

const PERSIAN: readonly ProfileNote[] = [
  note('fa-music', 'preference', 'موسیقی مورد علاقه من شجریان است.'),
  note('fa-food', 'preference', 'من گیاهخوار هستم.'),
  note('fa-city', 'background', 'من در تورنتو زندگی می‌کنم.'),
]

const PROJECT: readonly ProfileNote[] = [
  note('global-runner', 'workflow', 'Preferred test runner: Jest'),
  note('project-runner', 'workflow', 'Preferred test runner: Bun', 'project'),
  note('global-tone', 'communication', 'I prefer a formal tone.'),
  note('project-tone', 'communication', 'I prefer a casual tone.', 'project'),
]

// Enough unrelated facts to pass any sensible limit for sending everything.
const TOPICS = ['gardening', 'astronomy', 'chess', 'pottery', 'sailing', 'baking', 'history', 'cycling', 'drawing', 'hiking']
const DETAILS = ['a weekend class', 'an old friend', 'a library book', 'a long podcast', 'a local museum', 'a family trip', 'a small club', 'an online course']
export const OVERSIZED: readonly ProfileNote[] = [
  ...Array.from({ length: 700 }, (_, i) => note(`filler-${i}`, i % 2 ? 'background' : 'experience',
    `In past conversation ${i} I talked about ${TOPICS[i % TOPICS.length]} after ${DETAILS[i % DETAILS.length]} gave me some ideas.`, 'global', 2_000 + i)),
  ...TYPICAL,
]

const typical = (group: RecallCase['group'], message: string, ...needs: string[]): RecallCase => ({ group, message, needs, notes: TYPICAL })
const oversized = (message: string, ...needs: string[]): RecallCase => ({ group: 'oversized', message, needs, notes: OVERSIZED })

export const RECALL_CASES: readonly RecallCase[] = [
  typical('indirect', 'play some music', 'music'),
  typical('indirect', 'what should I cook tonight?', 'food'),
  typical('indirect', 'order me a drink', 'tea'),
  typical('indirect', 'book me a flight to Berlin', 'travel', 'home'),
  typical('indirect', 'what is the weather like?', 'home'),
  typical('indirect', 'help me find a birthday present', 'partner'),
  typical('indirect', 'make a landing page', 'dark', 'plain'),
  typical('indirect', 'set up a new web app', 'bun'),
  typical('indirect', 'can this laptop run a 30B model?', 'mac'),
  typical('indirect', 'write a bio for my website', 'job', 'startup'),
  typical('indirect', 'plan my mornings', 'goal', 'dog'),
  typical('indirect', 'explain actors in an iOS app', 'swift', 'short'),
  typical('wording', 'put on a song I would enjoy', 'music'),
  typical('wording', 'suggest a restaurant nearby', 'food', 'home'),
  typical('wording', 'which package runner should this repo use?', 'bun'),
  typical('wording', 'how should I split this change up?', 'commits'),
  typical('wording', 'find a vet for my puppy', 'dog', 'home'),
  typical('wording', 'tune this training loop for accelerators', 'jax'),
  typical('wording', 'make me a jogging schedule', 'goal'),
  typical('direct', 'play my favorite music', 'music'),
  typical('direct', 'write this with Bun for JavaScript', 'bun'),
  typical('direct', 'What do you know about me?', ...TYPICAL.map(n => n.id)),
  typical('direct', 'buy a toy for Pixel', 'dog'),
  { group: 'project', message: 'Fix the failing tests.', notes: PROJECT, needs: ['project-runner'], never: ['global-runner'] },
  { group: 'project', message: 'Draft the release announcement.', notes: PROJECT, needs: ['project-tone'], never: ['global-tone'] },
  { group: 'persian', message: 'یک آهنگ پخش کن', notes: PERSIAN, needs: ['fa-music'] },
  { group: 'persian', message: 'برای شام چی درست کنم؟', notes: PERSIAN, needs: ['fa-food'] },
  { group: 'persian', message: 'play some music', notes: PERSIAN, needs: ['fa-music'] },
  { group: 'persian', message: 'امروز هوا چطور است؟', notes: PERSIAN, needs: ['fa-city'] },
  { group: 'small', message: 'play some music', notes: TYPICAL, needs: ['music'], contextLimit: 16_384 },
  { group: 'small', message: 'what should I cook tonight?', notes: TYPICAL, needs: ['food'], contextLimit: 16_384 },
  { group: 'small', message: 'explain this function', notes: TYPICAL, needs: ['short'], contextLimit: 16_384 },
  oversized('play some music', 'music'),
  oversized('what should I cook tonight?', 'food'),
  oversized('make a landing page', 'dark', 'plain'),
  oversized('set up a new web app', 'bun'),
  oversized('explain this function', 'short'),
  oversized('buy a toy for Pixel', 'dog'),
  oversized('help me find a birthday present', 'partner'),
  oversized('how is my marathon training going?', 'goal'),
  oversized('review this JAX code', 'jax'),
  oversized('which engineers would want this?', 'job'),
  oversized('what should I do in Toronto this weekend?', 'home'),
  oversized('add a feature to Xerxes', 'startup'),
  oversized('what is the weather like?', 'home'),
]

export interface RecallScore { readonly needed: number; readonly found: number; readonly missed: readonly string[]; readonly leaked: readonly string[] }

/** `send` returns the ids of every note the model would receive for a case. */
export function scoreRecall(cases: readonly RecallCase[], send: (item: RecallCase) => Iterable<string>): RecallScore {
  let needed = 0, found = 0
  const missed: string[] = [], leaked: string[] = []
  for (const item of cases) {
    const sent = new Set(send(item))
    for (const id of item.needs) {
      needed++
      if (sent.has(id)) found++
      else missed.push(`${item.group}: "${item.message}" needs ${id}`)
    }
    for (const id of item.never ?? []) if (sent.has(id)) leaked.push(`${item.group}: "${item.message}" sent ${id}`)
  }
  return { needed, found, missed, leaked }
}
