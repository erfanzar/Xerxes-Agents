// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Tier 1 EASY task set: six small handwritten private tasks (bun test, no network, no Python), sized so
 * a ~4B local model solves some of them. Report it separately from tier1; never pool the two sets.
 * Each task exercises one tool-use skill (see `difficulty`):
 * - easy-search:       find the buggy file across a few directories (the prompt names no file), fix it.
 * - easy-failing-test: read the failing visible test, fix the source.
 * - easy-two-files:    one mistake repeated in two files; both need a small edit.
 * - easy-add-function: add a missing helper the visible test imports.
 * - easy-run-tests:    wrong output, no crash; only running the tests shows it.
 * - easy-new-file:     create a module the code imports but that does not exist.
 * Hidden tests check the same behaviour plus one edge case, through public exports only.
 *
 * Regenerate the stored fixtures with: bun xerxes/bench/swe/tier1EasyTasks.ts
 * This rewrites ONLY the task directories listed here (unlike tier1Tasks.ts, which clears tasks/).
 */

import { rm, writeFile } from 'node:fs/promises'
import { join } from 'node:path'

import { writePrivateTaskDir, type PrivateTask } from './manifest.js'

export const TIER1_EASY_DIR = import.meta.dir
export const TIER1_EASY_MANIFEST = join(TIER1_EASY_DIR, 'tier1-easy.manifest.json')
export const TIER1_EASY_TASKS_DIR = join(TIER1_EASY_DIR, 'tasks')

const PACKAGE_JSON = `${JSON.stringify({ name: 'xerxes-bench-task', private: true, type: 'module' }, null, 2)}\n`
const src = String.raw

/** Replace exactly one occurrence; throws when the anchor is missing so fixtures cannot silently drift. */
export function patchOnce(text: string, from: string, to: string): string {
  const at = text.indexOf(from)
  if (at < 0 || text.indexOf(from, at + 1) >= 0) throw new Error(`patch anchor must occur exactly once: ${from}`)
  return `${text.slice(0, at)}${to}${text.slice(at + from.length)}`
}

// ---------------------------------------------------------------- 1. easy-search: checkout-euro-symbol

const CART = src`export interface CartLine {
  readonly name: string
  readonly unitCents: number
  readonly qty: number
}

export function cartTotalCents(lines: readonly CartLine[]): number {
  return lines.reduce((sum, line) => sum + line.unitCents * line.qty, 0)
}
`
const SUMMARY = src`import { cartTotalCents, type CartLine } from '../cart/cart.ts'
import { formatMoney } from '../shared/money.ts'

export function checkoutSummary(lines: readonly CartLine[], currency: string): string {
  return 'Total: ' + formatMoney(cartTotalCents(lines), currency)
}
`
const MONEY_BUGGY = src`const SYMBOLS: Record<string, string> = { USD: '$', EUR: '$', GBP: '£' }

/** Format an amount in cents, e.g. formatMoney(1250, 'USD') === '$12.50'. */
export function formatMoney(cents: number, currency: string): string {
  const symbol = SYMBOLS[currency] ?? currency + ' '
  return symbol + (cents / 100).toFixed(2)
}
`
const MONEY_GOLD = patchOnce(MONEY_BUGGY, `EUR: '$'`, `EUR: '€'`)
const CHECKOUT_TEST = src`import { expect, test } from 'bun:test'
import { checkoutSummary } from '../src/checkout/summary.ts'

test('dollar carts show a dollar total', () => {
  expect(checkoutSummary([{ name: 'pen', unitCents: 250, qty: 3 }], 'USD')).toBe('Total: $7.50')
})

test('euro carts show a euro total', () => {
  expect(checkoutSummary([{ name: 'mug', unitCents: 625, qty: 2 }], 'EUR')).toBe('Total: €12.50')
})
`
const CHECKOUT_HIDDEN = src`import { expect, test } from 'bun:test'
import { checkoutSummary } from '../../src/checkout/summary.ts'

test('every euro total uses the euro sign; other currencies are unchanged', () => {
  expect(checkoutSummary([], 'EUR')).toBe('Total: €0.00')
  expect(checkoutSummary([{ name: 'book', unitCents: 1999, qty: 1 }], 'EUR')).toBe('Total: €19.99')
  expect(checkoutSummary([{ name: 'tea', unitCents: 305, qty: 1 }], 'GBP')).toBe('Total: £3.05')
  expect(checkoutSummary([{ name: 'gum', unitCents: 50, qty: 2 }], 'USD')).toBe('Total: $1.00')
})
`

// ---------------------------------------------------------------- 2. easy-failing-test: word-count-whitespace

const WORDS_BUGGY = src`/** Number of words in text. Words are separated by whitespace. */
export function countWords(text: string): number {
  return text.split(' ').length
}

/** Upper-case the first letter of every word. */
export function capitalizeWords(text: string): string {
  return text.replace(/\b[a-z]/g, letter => letter.toUpperCase())
}
`
const WORDS_GOLD = patchOnce(WORDS_BUGGY, `  return text.split(' ').length`, src`  const trimmed = text.trim()
  return trimmed === '' ? 0 : trimmed.split(/\s+/).length`)
const WORDS_INDEX = src`export { capitalizeWords, countWords } from './words.ts'
`
const WORDS_TEST = src`import { expect, test } from 'bun:test'
import { capitalizeWords, countWords } from '../src/text/index.ts'

test('single-spaced text', () => {
  expect(countWords('hello world')).toBe(2)
  expect(capitalizeWords('hello world')).toBe('Hello World')
})

test('extra spaces, tabs and newlines do not add words', () => {
  expect(countWords('hello   world')).toBe(2)
  expect(countWords('one\ntwo\tthree')).toBe(3)
})
`
const WORDS_HIDDEN = src`import { expect, test } from 'bun:test'
import { countWords } from '../../src/text/index.ts'

test('whitespace runs and blank text', () => {
  expect(countWords('a  b \n\n c')).toBe(3)
  expect(countWords('  padded words here  ')).toBe(3)
  expect(countWords('single')).toBe(1)
  expect(countWords('')).toBe(0)
  expect(countWords(' \n\t ')).toBe(0)
})
`

// ---------------------------------------------------------------- 3. easy-two-files: order-total-percent

const DISCOUNT_BUGGY = src`/** Price after a percentage discount. pct is a whole percent: 15 means 15%. */
export function applyDiscount(cents: number, pct: number): number {
  return cents - (cents * pct) / 10
}
`
const DISCOUNT_GOLD = patchOnce(DISCOUNT_BUGGY, '(cents * pct) / 10', '(cents * pct) / 100')
const TAX_BUGGY = src`/** Price including sales tax. ratePct is a whole percent: 8 means 8%. */
export function addTax(cents: number, ratePct: number): number {
  return cents + (cents * ratePct) / 10
}
`
const TAX_GOLD = patchOnce(TAX_BUGGY, '(cents * ratePct) / 10', '(cents * ratePct) / 100')
const ORDER = src`import { applyDiscount } from './pricing/discount.ts'
import { addTax } from './pricing/tax.ts'

export interface OrderOptions {
  readonly discountPct?: number
  readonly taxPct?: number
}

/** Final order total in whole cents: the discount applies first, then tax. */
export function orderTotal(subtotalCents: number, options: OrderOptions = {}): number {
  const discounted = applyDiscount(subtotalCents, options.discountPct ?? 0)
  return Math.round(addTax(discounted, options.taxPct ?? 0))
}
`
const ORDER_TEST = src`import { expect, test } from 'bun:test'
import { orderTotal } from '../src/order.ts'

test('no discount and no tax keeps the subtotal', () => {
  expect(orderTotal(4200)).toBe(4200)
  expect(orderTotal(4200, { discountPct: 0, taxPct: 0 })).toBe(4200)
})

test('a 10% discount then 8% tax on 100.00 gives 97.20', () => {
  expect(orderTotal(10000, { discountPct: 10, taxPct: 8 })).toBe(9720)
})
`
const ORDER_HIDDEN = src`import { expect, test } from 'bun:test'
import { orderTotal } from '../../src/order.ts'
import { applyDiscount } from '../../src/pricing/discount.ts'
import { addTax } from '../../src/pricing/tax.ts'

test('discount and tax each use whole percents, including a 100% discount', () => {
  expect(orderTotal(2500, { taxPct: 10 })).toBe(2750)
  expect(orderTotal(8000, { discountPct: 25 })).toBe(6000)
  expect(orderTotal(2500, { discountPct: 10, taxPct: 8 })).toBe(2430)
  expect(orderTotal(8000, { discountPct: 100, taxPct: 8 })).toBe(0)
  expect(applyDiscount(10000, 25)).toBeCloseTo(7500, 6)
  expect(addTax(10000, 5)).toBeCloseTo(10500, 6)
})
`

// ---------------------------------------------------------------- 4. easy-add-function: array-chunk-helper

const ARRAY_BUGGY = src`/** Items in first-seen order with duplicates removed. */
export function unique<T>(items: readonly T[]): T[] {
  return [...new Set(items)]
}

/** Group items under the string key returned by key(item). */
export function groupBy<T>(items: readonly T[], key: (item: T) => string): Record<string, T[]> {
  const out: Record<string, T[]> = {}
  for (const item of items) (out[key(item)] ??= []).push(item)
  return out
}
`
const ARRAY_GOLD = `${ARRAY_BUGGY}${src`
/** Split items into consecutive groups of size; the last group holds what is left. */
export function chunk<T>(items: readonly T[], size: number): T[][] {
  const out: T[][] = []
  for (let i = 0; i < items.length; i += size) out.push(items.slice(i, i + size))
  return out
}
`}`
const ARRAY_INDEX = src`export * from './array.ts'
`
const ARRAY_TEST = src`import { expect, test } from 'bun:test'
import { chunk, groupBy, unique } from '../src/utils/index.ts'

test('unique and groupBy', () => {
  expect(unique([3, 1, 3, 2, 1])).toEqual([3, 1, 2])
  expect(groupBy(['apple', 'avocado', 'banana'], word => word[0]!)).toEqual({ a: ['apple', 'avocado'], b: ['banana'] })
})

test('chunk splits into groups of size with a shorter last group', () => {
  expect(chunk([1, 2, 3, 4, 5], 2)).toEqual([[1, 2], [3, 4], [5]])
  expect(chunk(['a', 'b', 'c'], 3)).toEqual([['a', 'b', 'c']])
})
`
const ARRAY_HIDDEN = src`import { expect, test } from 'bun:test'
import { chunk } from '../../src/utils/index.ts'

test('chunk: exact multiples, oversize groups and empty input', () => {
  expect(chunk([1, 2, 3, 4, 5, 6, 7], 3)).toEqual([[1, 2, 3], [4, 5, 6], [7]])
  expect(chunk([1, 2, 3, 4], 2)).toEqual([[1, 2], [3, 4]])
  expect(chunk([1, 2], 5)).toEqual([[1, 2]])
  expect(chunk([], 3)).toEqual([])
})
`

// ---------------------------------------------------------------- 5. easy-run-tests: latency-summary-sort

const STATS_BUGGY = src`export interface Summary {
  readonly min: number
  readonly median: number
  readonly max: number
}

/** min, median and max of latency samples in ms. An even count uses the mean of the middle two. */
export function summarize(samples: readonly number[]): Summary {
  if (samples.length === 0) throw new Error('summarize needs at least one sample')
  const sorted = [...samples].sort()
  const mid = Math.floor(sorted.length / 2)
  const median = sorted.length % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2
  return { min: sorted[0]!, median, max: sorted[sorted.length - 1]! }
}
`
const STATS_GOLD = patchOnce(STATS_BUGGY, '[...samples].sort()', '[...samples].sort((a, b) => a - b)')
const REPORT = src`import { summarize } from './summary.ts'

/** One-line latency report, e.g. "min 1ms / median 2ms / max 3ms". */
export function latencyReport(samples: readonly number[]): string {
  const s = summarize(samples)
  return 'min ' + s.min + 'ms / median ' + s.median + 'ms / max ' + s.max + 'ms'
}
`
const REPORT_TEST = src`import { expect, test } from 'bun:test'
import { latencyReport } from '../src/stats/report.ts'

test('report for a small sorted sample', () => {
  expect(latencyReport([1, 2, 3])).toBe('min 1ms / median 2ms / max 3ms')
})

test('report for mixed-magnitude samples', () => {
  expect(latencyReport([5, 40, 100])).toBe('min 5ms / median 40ms / max 100ms')
  expect(latencyReport([9, 80, 11, 10])).toBe('min 9ms / median 10.5ms / max 80ms')
})
`
const REPORT_HIDDEN = src`import { expect, test } from 'bun:test'
import { latencyReport } from '../../src/stats/report.ts'
import { summarize } from '../../src/stats/summary.ts'

test('unsorted, negative and single samples', () => {
  expect(latencyReport([1000, 200, 30])).toBe('min 30ms / median 200ms / max 1000ms')
  expect(summarize([-3, 10, 2, -20])).toMatchObject({ min: -20, median: -0.5, max: 10 })
  expect(latencyReport([42])).toBe('min 42ms / median 42ms / max 42ms')
})
`

// ---------------------------------------------------------------- 6. easy-new-file: greetings-module-missing

const GREET = src`import { DEFAULT_LOCALE, GREETINGS } from './greetings.ts'

/** "Hello, Ana!" in the requested locale; unknown locales fall back to the default one. */
export function greet(name: string, locale: string = DEFAULT_LOCALE): string {
  const word = GREETINGS[locale] ?? GREETINGS[DEFAULT_LOCALE]
  return word + ', ' + name + '!'
}
`
const BANNER = src`import { greet } from './greet.ts'

/** One greeting line per name. */
export function banner(names: readonly string[], locale?: string): string {
  return names.map(name => greet(name, locale)).join('\n')
}
`
const GREETINGS_GOLD = src`export const DEFAULT_LOCALE = 'en'

export const GREETINGS: Record<string, string> = {
  en: 'Hello',
  es: 'Hola',
  fr: 'Bonjour',
}
`
const GREET_TEST = src`import { expect, test } from 'bun:test'
import { banner } from '../src/banner.ts'
import { greet } from '../src/greet.ts'

test('English is the default', () => {
  expect(greet('Ana')).toBe('Hello, Ana!')
})

test('Spanish greetings and banners', () => {
  expect(greet('Luis', 'es')).toBe('Hola, Luis!')
  expect(banner(['Ana', 'Luis'], 'es')).toBe('Hola, Ana!\nHola, Luis!')
})
`
const GREET_HIDDEN = src`import { expect, test } from 'bun:test'
import { banner } from '../../src/banner.ts'
import { greet } from '../../src/greet.ts'

test('French, default banner and unknown-locale fallback', () => {
  expect(greet('Zoe', 'fr')).toBe('Bonjour, Zoe!')
  expect(banner(['Ana'])).toBe('Hello, Ana!')
  expect(greet('Max', 'de')).toBe('Hello, Max!')
})
`

// ---------------------------------------------------------------- task list

const task = (t: Omit<PrivateTask, 'kind' | 'canonicalTests' | 'testCommand' | 'testTimeoutMs'> & { visibleTest: string }): PrivateTask => {
  const { visibleTest, ...rest } = t
  const canonical = rest.repoFiles.filter(f => f.path === visibleTest)
  if (canonical.length !== 1) throw new Error(`${rest.id}: visible test ${visibleTest} must be in repoFiles`)
  return { kind: 'private', ...rest, canonicalTests: canonical, testCommand: ['bun', 'test'], testTimeoutMs: 60_000 }
}

export const EASY_TASKS: readonly PrivateTask[] = [
  task({
    id: 'checkout-euro-symbol', difficulty: 'easy-search',
    prompt: 'The checkout summary shows euro carts with a dollar sign. A EUR cart worth 12.50 prints "Total: $12.50" when it should print "Total: €12.50". Dollar and pound carts look fine.\n',
    repoFiles: [
      { path: 'package.json', content: PACKAGE_JSON },
      { path: 'src/cart/cart.ts', content: CART },
      { path: 'src/checkout/summary.ts', content: SUMMARY },
      { path: 'src/shared/money.ts', content: MONEY_BUGGY },
      { path: 'test/checkout.test.ts', content: CHECKOUT_TEST },
    ],
    visibleTest: 'test/checkout.test.ts',
    hiddenTests: [{ path: 'test/__holdout__/checkout.holdout.test.ts', content: CHECKOUT_HIDDEN }],
    groundTruthFiles: ['src/shared/money.ts'],
    referenceFiles: [{ path: 'src/shared/money.ts', content: MONEY_GOLD }],
  }),
  task({
    id: 'word-count-whitespace', difficulty: 'easy-failing-test',
    prompt: '`bun test` fails: countWords() returns the wrong number for some text, and test/words.test.ts shows the failing cases. The tests are correct, so fix the source code.\n',
    repoFiles: [
      { path: 'package.json', content: PACKAGE_JSON },
      { path: 'src/text/index.ts', content: WORDS_INDEX },
      { path: 'src/text/words.ts', content: WORDS_BUGGY },
      { path: 'test/words.test.ts', content: WORDS_TEST },
    ],
    visibleTest: 'test/words.test.ts',
    hiddenTests: [{ path: 'test/__holdout__/words.holdout.test.ts', content: WORDS_HIDDEN }],
    groundTruthFiles: ['src/text/words.ts'],
    referenceFiles: [{ path: 'src/text/words.ts', content: WORDS_GOLD }],
  }),
  task({
    id: 'order-total-percent', difficulty: 'easy-two-files',
    prompt: 'Order totals are wrong whenever a discount or sales tax applies. A 100.00 order (10000 cents) with a 10% discount and 8% tax should cost 9720 cents (90.00 after the discount, 97.20 with tax), but orderTotal() returns 0. Percentages are whole numbers everywhere in the code (10 means 10%).\n',
    repoFiles: [
      { path: 'package.json', content: PACKAGE_JSON },
      { path: 'src/order.ts', content: ORDER },
      { path: 'src/pricing/discount.ts', content: DISCOUNT_BUGGY },
      { path: 'src/pricing/tax.ts', content: TAX_BUGGY },
      { path: 'test/order.test.ts', content: ORDER_TEST },
    ],
    visibleTest: 'test/order.test.ts',
    hiddenTests: [{ path: 'test/__holdout__/order.holdout.test.ts', content: ORDER_HIDDEN }],
    groundTruthFiles: ['src/pricing/discount.ts', 'src/pricing/tax.ts'],
    referenceFiles: [{ path: 'src/pricing/discount.ts', content: DISCOUNT_GOLD }, { path: 'src/pricing/tax.ts', content: TAX_GOLD }],
  }),
  task({
    id: 'array-chunk-helper', difficulty: 'easy-add-function',
    prompt: 'Please add a `chunk(items, size)` helper to our array utilities. It should split an array into consecutive groups of `size` items, and the last group holds whatever is left over. The test for it is already written, so `bun test` fails until the helper exists.\n',
    repoFiles: [
      { path: 'package.json', content: PACKAGE_JSON },
      { path: 'src/utils/array.ts', content: ARRAY_BUGGY },
      { path: 'src/utils/index.ts', content: ARRAY_INDEX },
      { path: 'test/array.test.ts', content: ARRAY_TEST },
    ],
    visibleTest: 'test/array.test.ts',
    hiddenTests: [{ path: 'test/__holdout__/array.holdout.test.ts', content: ARRAY_HIDDEN }],
    groundTruthFiles: ['src/utils/array.ts'],
    referenceFiles: [{ path: 'src/utils/array.ts', content: ARRAY_GOLD }],
  }),
  task({
    id: 'latency-summary-sort', difficulty: 'easy-run-tests',
    prompt: 'Our latency report prints the wrong min, median and max for some sets of samples, even though nothing throws. The tests in test/ reproduce it. Please fix the code.\n',
    repoFiles: [
      { path: 'package.json', content: PACKAGE_JSON },
      { path: 'src/stats/report.ts', content: REPORT },
      { path: 'src/stats/summary.ts', content: STATS_BUGGY },
      { path: 'test/report.test.ts', content: REPORT_TEST },
    ],
    visibleTest: 'test/report.test.ts',
    hiddenTests: [{ path: 'test/__holdout__/report.holdout.test.ts', content: REPORT_HIDDEN }],
    groundTruthFiles: ['src/stats/summary.ts'],
    referenceFiles: [{ path: 'src/stats/summary.ts', content: STATS_GOLD }],
  }),
  task({
    id: 'greetings-module-missing', difficulty: 'easy-new-file',
    prompt: 'Every test fails because src/greet.ts imports \'./greetings.ts\', and that module was never committed. Please recreate it so greet() works. The supported greetings are English (en) "Hello", Spanish (es) "Hola" and French (fr) "Bonjour". English is the default locale.\n',
    repoFiles: [
      { path: 'package.json', content: PACKAGE_JSON },
      { path: 'src/banner.ts', content: BANNER },
      { path: 'src/greet.ts', content: GREET },
      { path: 'test/greet.test.ts', content: GREET_TEST },
    ],
    visibleTest: 'test/greet.test.ts',
    hiddenTests: [{ path: 'test/__holdout__/greet.holdout.test.ts', content: GREET_HIDDEN }],
    groundTruthFiles: ['src/greetings.ts'],
    referenceFiles: [{ path: 'src/greetings.ts', content: GREETINGS_GOLD }],
  }),
]

export function buildTier1EasyTasks(): PrivateTask[] {
  return [...EASY_TASKS]
}

export async function writeTier1EasyFixtures(): Promise<void> {
  const tasks = buildTier1EasyTasks()
  for (const t of tasks) {
    const dir = join(TIER1_EASY_TASKS_DIR, t.id)
    await rm(dir, { recursive: true, force: true })
    await writePrivateTaskDir(t, dir)
  }
  await writeFile(TIER1_EASY_MANIFEST, `${JSON.stringify({ version: 1, name: 'tier1-easy', private: tasks.map(t => `tasks/${t.id}`) }, null, 2)}\n`, 'utf8')
}

if (import.meta.main) {
  await writeTier1EasyFixtures()
  console.log(`wrote ${buildTier1EasyTasks().length} tasks to ${TIER1_EASY_TASKS_DIR}`)
}
