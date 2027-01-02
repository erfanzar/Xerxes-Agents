// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Ranked word search for short private texts. It compares words, not meaning, and needs no model or network. */

const FUNCTION_WORDS = new Set(`a about after again all also am an and any are as at be been before being but by can could did do does doing done for from get had has have he her here hers him his how i if in into is it its just let like me more most my no nor not now of off on once only or our out over own please she should so some such than that the their them then there these they this those to too under until up us very was we were what when where which while who whom why will with would you your`.split(' '))
// Written without spaces, so a whole phrase would otherwise count as one word.
const UNSPACED = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}]/u
const K1 = 1.5
const B = 0.75

/** Joins simple English forms: engineers/engineer, baking/bake, movies/movie. Other words are unchanged. */
function stem(word: string): string {
  if (!/^[a-z]{4,}$/.test(word)) return word
  let base = word
  if (base.endsWith('ies')) base = `${base.slice(0, -3)}y`
  else if (/(?:s|x|z|ch|sh)es$/.test(base)) base = base.slice(0, -2)
  else if (/[^su]s$/.test(base)) base = base.slice(0, -1)
  const cut = base.replace(/(?:ing|(?<!e)ed)$/, '')
  if (cut.length >= 3 && /[aeiouy]/.test(cut)) base = cut
  return base.replace(/([^aeiou])\1$/, '$1').replace(/(?<=..)e$/, '').replace(/y$/, 'i')
}

/** Searchable words in order. Function words are left out unless the text has nothing else. */
export function searchTerms(text: string): string[] {
  const words = (text.normalize('NFKC').toLowerCase().match(/[\p{L}\p{N}][\p{L}\p{M}\p{N}]*/gu) ?? []).flatMap(word => {
    if (!UNSPACED.test(word)) return [word]
    const chars = [...word]
    return chars.length < 2 ? chars : chars.slice(1).map((char, i) => chars[i]! + char)
  })
  const content = words.filter(word => !FUNCTION_WORDS.has(word))
  return (content.length ? content : words).map(stem)
}

/** One BM25 score per text, in the same order. Zero means no word is shared with the query. */
export function rankTexts(query: string, texts: readonly string[]): number[] {
  const wanted = new Set(searchTerms(query))
  if (!wanted.size || !texts.length) return texts.map(() => 0)
  const documents = texts.map(text => {
    const terms = searchTerms(text), counts = new Map<string, number>()
    for (const term of terms) if (wanted.has(term)) counts.set(term, (counts.get(term) ?? 0) + 1)
    return { length: terms.length, counts }
  })
  const average = documents.reduce((sum, doc) => sum + doc.length, 0) / documents.length || 1
  const containing = new Map<string, number>()
  for (const { counts } of documents) for (const term of counts.keys()) containing.set(term, (containing.get(term) ?? 0) + 1)
  return documents.map(({ length, counts }) => {
    let score = 0
    for (const [term, count] of counts) {
      const n = containing.get(term)!
      const rarity = Math.log(1 + (documents.length - n + 0.5) / (n + 0.5))
      score += rarity * count * (K1 + 1) / (count + K1 * (1 - B + B * length / average))
    }
    return score
  })
}
