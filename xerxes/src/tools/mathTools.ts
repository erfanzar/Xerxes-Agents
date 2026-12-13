// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ValidationError } from '../core/errors.js'
import { errorMessage, isRecord } from '../core/parse.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import type { JsonObject, JsonValue, ToolDefinition } from '../types/toolCalls.js'
import { optionalString, requiredString } from './inputs.js'
import { sArr, sEnum, sInt, sNum, sRec, sStr, toolDef } from './schemaKit.js'

const MAX_EXPRESSION_LENGTH = 10_000, MAX_EXPRESSION_TOKENS = 1_000, MAX_EXPRESSION_DEPTH = 100
const MAX_FACTORIAL_INPUT = 5_000, MAX_SEQUENCE_LENGTH = 1_000
const MAX_FACTORIZATION_INPUT = 10_000_000_000, MAX_PRIME_INPUT = 1_000_000_000_000

type NumericParameters = Readonly<Record<string, number>>

export const CALCULATOR_DEFINITION: ToolDefinition = toolDef(
  'Calculator',
  'Evaluate one arithmetic expression with a safe parser (no JavaScript is executed), or apply a named aggregate `operation` to `operands`. `expression` wins when both are given. Expressions support + - * / // % ** parentheses, pi, e and a fixed set of functions; anything else is a syntax error. Bad input does NOT throw: the result is {error: "..."}, so read `error` before using `result`. `precision` is only range-checked and does not round the result. For more than a few numbers, a script via exec_command is usually clearer.',
  {
    expression: sStr('Arithmetic expression using +, -, *, /, //, %, **, pi, e, and approved functions.'),
    operation: sEnum(['add', 'multiply', 'mean', 'median', 'mode', 'stdev', 'variance', 'min', 'max', 'range', 'sum_of_squares', 'root_mean_square', 'geometric_mean', 'harmonic_mean']),
    operands: sArr(sNum()), precision: sInt('Validated for compatibility with the Python tool.', { default: 10 }),
  },
)

export const STATISTICAL_ANALYZER_DEFINITION: ToolDefinition = toolDef(
  'StatisticalAnalyzer',
  'Descriptive, distribution, or correlation statistics over one flat numeric array. For analysis_type="correlation" the array is split in HALF: the first half is x and the second half is y, so pass [x1..xn, y1..yn], never interleaved pairs, and an odd length is refused. Zero variance yields an error inside `correlation`. confidence_level must be strictly between 0 and 1. Empty data and unknown analysis types return {error: "..."} rather than throwing.',
  { data: sArr(sNum()), analysis_type: sEnum(['descriptive', 'distribution', 'correlation'], undefined, { default: 'descriptive' }), confidence_level: sNum(undefined, { default: 0.95 }) },
  ['data'],
)

export const MATHEMATICAL_FUNCTIONS_DEFINITION: ToolDefinition = toolDef(
  'MathematicalFunctions',
  'Apply one named function to input_value. Trigonometric functions work in RADIANS, not degrees. `parameters` carries extras: base for log (default e), exponent for pow (default 2), decimals for round. round uses half-to-even (2.5 -> 2). factorial accepts non-negative integers up to 5000; large results come back as a decimal string, not a number. Domain errors (log of 0, asin outside [-1, 1]) and a missing input_value return {error: "..."} rather than throwing.',
  {
    function: sEnum(['sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'log', 'log10', 'exp', 'sqrt', 'abs', 'floor', 'ceil', 'round', 'factorial', 'pow', 'sinh', 'cosh', 'tanh']),
    input_value: sNum(), parameters: sRec('Optional numeric parameters such as base, exponent, or decimals.', { additionalProperties: { type: 'number' } }),
  },
  ['function'],
)

export const NUMBER_THEORY_DEFINITION: ToolDefinition = toolDef(
  'NumberTheory',
  'Integer operations: prime (|number| up to 1e12), factors (|number| up to 1e10; returns all divisors and prime factors), gcd and lcm (need `numbers` with at least 2 entries), fibonacci (`number` is the sequence length, 0 to 1000), and collatz (positive start). prime/factors/fibonacci/collatz read `number`; gcd/lcm read `numbers`, and passing the other field leaves the required one missing. Large values come back as decimal strings. Missing or out-of-range input returns {error: "..."} rather than throwing.',
  { operation: sEnum(['prime', 'factors', 'gcd', 'lcm', 'fibonacci', 'collatz']), number: sInt(), numbers: sArr(sInt()) },
  ['operation'],
)

export const UNIT_CONVERTER_DEFINITION: ToolDefinition = toolDef(
  'UnitConverter',
  'Convert a value between two units of the same category: length, weight, volume, area, speed, or temperature (celsius/c, fahrenheit/f, kelvin/k). Unit names are matched case-insensitively against a fixed table; an unknown unit or a cross-category pair (meters to kilograms) returns {error: "..."} rather than throwing, so check `error` first. `category` is inferred when omitted. Currency and data sizes are not supported.',
  { value: sNum(), from_unit: sStr(), to_unit: sStr(), category: sEnum(['length', 'weight', 'volume', 'area', 'speed', 'temperature']) },
  ['value', 'from_unit', 'to_unit'],
)

export const MATH_TOOL_DEFINITIONS: readonly ToolDefinition[] = [
  CALCULATOR_DEFINITION, STATISTICAL_ANALYZER_DEFINITION, MATHEMATICAL_FUNCTIONS_DEFINITION, NUMBER_THEORY_DEFINITION, UNIT_CONVERTER_DEFINITION,
]

export function registerMathTools(registry: ToolRegistry): void {
  registry.register(CALCULATOR_DEFINITION, calculator)
  registry.register(STATISTICAL_ANALYZER_DEFINITION, statisticalAnalyzer)
  registry.register(MATHEMATICAL_FUNCTIONS_DEFINITION, mathematicalFunctions)
  registry.register(NUMBER_THEORY_DEFINITION, numberTheory)
  registry.register(UNIT_CONVERTER_DEFINITION, unitConverter)
}

export function calculator(inputs: JsonObject): JsonObject {
  const expression = optionalString(inputs, 'expression'), operation = optionalString(inputs, 'operation')
  const operands = inputs.operands === undefined ? undefined : checkedNumArray(inputs, 'operands', Number.isFinite, 'finite numbers')
  const precision = optionalStrictInt(inputs, 'precision', 10)
  if (precision < 1 || precision > 1_000) throw new ValidationError('precision', 'must be between 1 and 1000', precision)
  if (expression) {
    try {
      const value = safeEvaluateExpression(expression)
      return { expression, result: value, decimal_result: Object.is(value, -0) ? '-0' : String(value) }
    } catch (error) { return { error: 'Invalid expression: ' + errorMessage(error) } }
  }
  if (!operation || !operands?.length) return { error: 'Either expression or operation with operands required' }
  try {
    const fn = Object.hasOwn(NAMED_OPERATIONS, operation) ? NAMED_OPERATIONS[operation] : undefined
    if (!fn) return { error: 'Unknown operation: ' + operation }
    const val = fn(operands)
    return typeof val === 'number' ? { operation, operands: [...operands], result: assertFinite(val), count: operands.length } : val
  } catch (error) { return { error: 'Calculation failed: ' + errorMessage(error) } }
}

export function statisticalAnalyzer(inputs: JsonObject): JsonObject {
  const data = checkedNumArray(inputs, 'data', Number.isFinite, 'finite numbers')
  if (data.length === 0) return { error: 'Data cannot be empty' }
  const analysisType = optionalString(inputs, 'analysis_type') ?? 'descriptive'
  const cl = optionalFiniteNumber(inputs, 'confidence_level')
  if (cl !== undefined && (cl <= 0 || cl >= 1)) throw new ValidationError('confidence_level', 'must be greater than 0 and less than 1', cl)
  if (analysisType === 'descriptive') return descriptiveStatistics(data)
  if (analysisType === 'distribution') return distributionStatistics(data)
  if (analysisType === 'correlation') return correlationStatistics(data)
  return { error: 'Unknown analysis type: ' + analysisType }
}

export function mathematicalFunctions(inputs: JsonObject): JsonObject {
  const fnName = requiredString(inputs, 'function')
  const inputValue = optionalFiniteNumber(inputs, 'input_value')
  if (inputValue === undefined) return { error: 'input_value required' }
  const parameters = optionalNumericParameters(inputs, 'parameters')
  try {
    const fn = Object.hasOwn(NAMED_FUNCTIONS, fnName) ? NAMED_FUNCTIONS[fnName] : undefined
    if (!fn) throw new RangeError('Unknown function: ' + fnName)
    return { function: fnName, input: inputValue, result: fn(inputValue, parameters), ...(parameters ? { parameters } : {}) }
  } catch (error) { return { error: 'Function evaluation failed: ' + errorMessage(error) } }
}

export function numberTheory(inputs: JsonObject): JsonObject {
  const op = requiredString(inputs, 'operation')
  const n = optionalSafeInteger(inputs, 'number')
  const nums = inputs.numbers === undefined ? undefined : checkedNumArray(inputs, 'numbers', Number.isSafeInteger, 'safe integers')
  if (op === 'prime') {
    if (n === undefined) return { error: 'number required for prime check' }
    if (Math.abs(n) > MAX_PRIME_INPUT) return { error: 'Prime checks are limited to absolute values at most ' + MAX_PRIME_INPUT }
    const prime = isPrime(n)
    return { number: n, is_prime: prime, type: prime ? 'prime' : n > 1 ? 'composite' : 'neither' }
  }
  if (op === 'factors') {
    if (n === undefined) return { error: 'number required for factorization' }
    if (Math.abs(n) > MAX_FACTORIZATION_INPUT) return { error: 'Factorization is limited to absolute values at most ' + MAX_FACTORIZATION_INPUT }
    const abs = Math.abs(n), factors = factorsOf(abs)
    return { number: n, factors, prime_factors: primeFactorsOf(abs), factor_count: factors.length }
  }
  if (op === 'gcd') {
    if (!nums || nums.length < 2) return { error: 'At least 2 numbers required for GCD' }
    return { numbers: nums, gcd: integerResult(nums.map(BigInt).reduce(gcd)) }
  }
  if (op === 'lcm') {
    if (!nums || nums.length < 2) return { error: 'At least 2 numbers required for LCM' }
    return { numbers: nums, lcm: integerResult(nums.map(BigInt).reduce((a, b) => (a === 0n || b === 0n ? 0n : absBigInt(a * b) / gcd(a, b)))) }
  }
  if (op === 'fibonacci') {
    if (n === undefined) return { error: 'number required for Fibonacci sequence' }
    if (n < 0 || n > MAX_SEQUENCE_LENGTH) return { error: 'Fibonacci length must be between 0 and ' + MAX_SEQUENCE_LENGTH }
    return fibonacciResult(n)
  }
  if (op === 'collatz') {
    if (n === undefined) return { error: 'number required for Collatz sequence' }
    if (n <= 0) return { error: 'Collatz starting number must be positive' }
    return collatzResult(n)
  }
  return { error: 'Unknown operation: ' + op }
}

export function unitConverter(inputs: JsonObject): JsonObject {
  const value = requiredFiniteNumber(inputs, 'value')
  const fromUnit = requiredString(inputs, 'from_unit'), toUnit = requiredString(inputs, 'to_unit')
  const reqCat = optionalString(inputs, 'category')?.toLowerCase()
  const source = fromUnit.toLowerCase(), target = toUnit.toLowerCase()
  const srcTemp = TEMPERATURE_UNITS.has(source), dstTemp = TEMPERATURE_UNITS.has(target)
  if (srcTemp || dstTemp || reqCat === 'temperature') {
    if (!srcTemp || !dstTemp) return { error: 'Temperature conversions require both units to be celsius, fahrenheit, or kelvin' }
    if (reqCat && reqCat !== 'temperature') return { error: 'Temperature units cannot use category ' + reqCat }
    return { value, from_unit: fromUnit, to_unit: toUnit, result: convertTemperature(value, source, target), category: 'temperature' }
  }
  const category = reqCat ?? findCategory(source, target)
  if (!category) return { error: `Could not determine category for units ${fromUnit} and ${toUnit}` }
  const table = Object.hasOwn(UNIT_CONVERSIONS, category) ? UNIT_CONVERSIONS[category] : undefined
  if (!table) return { error: 'Unknown category: ' + category }
  const srcF = Object.hasOwn(table, source) ? table[source] : undefined
  const dstF = Object.hasOwn(table, target) ? table[target] : undefined
  if (srcF === undefined) return { error: `Unknown unit: ${fromUnit} in category ${category}` }
  if (dstF === undefined) return { error: `Unknown unit: ${toUnit} in category ${category}` }
  return { value, from_unit: fromUnit, to_unit: toUnit, result: value * srcF / dstF, category }
}

/** Evaluate a restricted arithmetic grammar without executing JavaScript source. */
export function safeEvaluateExpression(expression: string): number { return new ExpressionParser(expression).parse() }

const NAMED_OPERATIONS: Readonly<Record<string, (xs: readonly number[]) => number | JsonObject>> = {
  add: sum, multiply: xs => xs.reduce((p, x) => p * x, 1), mean: xs => sum(xs) / xs.length,
  median: xs => sortedMedian([...xs].sort((a, b) => a - b)), mode,
  stdev: xs => (xs.length > 1 ? Math.sqrt(sampleVariance(xs)) : 0),
  variance: xs => (xs.length > 1 ? sampleVariance(xs) : 0),
  min: xs => minMax(xs)[0], max: xs => minMax(xs)[1], range: xs => { const [lo, hi] = minMax(xs); return hi - lo },
  sum_of_squares: xs => xs.reduce((t, x) => t + x * x, 0),
  root_mean_square: xs => Math.sqrt(xs.reduce((t, x) => t + x * x, 0) / xs.length),
  geometric_mean: xs => {
    let total = 0
    for (const x of xs) { if (x <= 0) return { error: 'Geometric mean requires positive numbers' }; total += Math.log(x) }
    return Math.exp(total / xs.length)
  },
  harmonic_mean: xs => {
    let inv = 0, hasZero = false
    for (const x of xs) { if (x < 0) return { error: 'Harmonic mean requires non-negative numbers' }; if (x === 0) hasZero = true; else inv += 1 / x }
    return hasZero ? 0 : xs.length / inv
  },
}

function descriptiveStatistics(data: readonly number[]): JsonObject {
  const sorted = [...data].sort((a, b) => a - b)
  const q1 = exclusiveQuantile(sorted, 0.25), q2 = exclusiveQuantile(sorted, 0.5), q3 = exclusiveQuantile(sorted, 0.75)
  const iqr = q3 - q1, lowerBound = q1 - 1.5 * iqr, upperBound = q3 + 1.5 * iqr
  const outliers = data.filter(x => x < lowerBound || x > upperBound)
  const total = sum(data), avg = total / data.length
  const statistics: JsonObject = {
    count: data.length, mean: avg, median: sortedMedian(sorted),
    min: sorted[0]!, max: sorted.at(-1)!, range: sorted.at(-1)! - sorted[0]!, sum: total, mode: mode(data),
  }
  if (data.length > 1) { const v = sampleVariance(data, avg); statistics.std_dev = Math.sqrt(v); statistics.variance = v }
  return {
    data_points: data.length, statistics, quartiles: { Q1: q1, Q2: q2, Q3: q3, IQR: iqr },
    outliers: { count: outliers.length, values: outliers.slice(0, 20), lower_bound: lowerBound, upper_bound: upperBound },
  }
}

function distributionStatistics(data: readonly number[]): JsonObject {
  const result: JsonObject = { data_points: data.length }
  const avg = sum(data) / data.length
  if (data.length > 2) {
    const stdDev = Math.sqrt(sampleVariance(data, avg))
    if (stdDev === 0) { result.skewness = 0; result.kurtosis = 0 }
    else {
      let m3 = 0, m4 = 0
      for (const x of data) { const d = x - avg, d2 = d * d; m3 += d2 * d; m4 += d2 * d2 }
      result.skewness = m3 / (data.length * stdDev ** 3)
      result.kurtosis = m4 / (data.length * stdDev ** 4) - 3
    }
  }
  const binsCount = Math.min(10, new Set(data).size)
  if (binsCount > 1) {
    const [minimum, maximum] = minMax(data), binWidth = (maximum - minimum) / binsCount, bins: JsonObject[] = []
    for (let i = 0; i < binsCount; i += 1) {
      const start = minimum + i * binWidth, end = start + binWidth, last = i === binsCount - 1
      let count = 0
      for (const x of data) if ((x >= start && x < end) || (last && x === end)) count += 1
      bins.push({ range: `${start.toFixed(2)} - ${end.toFixed(2)}`, count, frequency: count / data.length })
    }
    result.frequency_distribution = bins
  }
  return result
}

function correlationStatistics(data: readonly number[]): JsonObject {
  if (data.length % 2 !== 0) return { error: 'Correlation analysis requires paired data (even number of values)' }
  const mid = data.length / 2
  let sumX = 0, sumY = 0
  for (let i = 0; i < mid; i += 1) { sumX += data[i]!; sumY += data[mid + i]! }
  const meanX = sumX / mid, meanY = sumY / mid
  let num = 0, ssX = 0, ssY = 0
  for (let i = 0; i < mid; i += 1) {
    const dx = data[i]! - meanX, dy = data[mid + i]! - meanY
    num += dx * dy; ssX += dx * dx; ssY += dy * dy
  }
  if (ssX * ssY === 0) return { data_points: data.length, correlation: { error: 'Cannot calculate correlation (zero variance)' } }
  const r = num / Math.sqrt(ssX * ssY), absR = Math.abs(r)
  return {
    data_points: data.length,
    correlation: {
      pearson_r: r, r_squared: r * r,
      strength: absR > 0.7 ? 'strong' : absR > 0.4 ? 'moderate' : 'weak',
      direction: r > 0 ? 'positive' : r < 0 ? 'negative' : 'none',
    },
  }
}

const NAMED_FUNCTIONS: Readonly<Record<string, (x: number, p?: NumericParameters) => JsonValue>> = {
  sin: x => assertFinite(Math.sin(x)), cos: x => assertFinite(Math.cos(x)), tan: x => assertFinite(Math.tan(x)),
  asin: x => { if (x < -1 || x > 1) throw new RangeError('asin input must be between -1 and 1'); return Math.asin(x) },
  acos: x => { if (x < -1 || x > 1) throw new RangeError('acos input must be between -1 and 1'); return Math.acos(x) },
  atan: Math.atan, exp: x => assertFinite(Math.exp(x)), abs: Math.abs, floor: Math.floor, ceil: Math.ceil,
  sinh: x => assertFinite(Math.sinh(x)), cosh: x => assertFinite(Math.cosh(x)), tanh: Math.tanh,
  log10: x => { if (x <= 0) throw new RangeError('log10 input must be positive'); return Math.log10(x) },
  sqrt: x => { if (x < 0) throw new RangeError('sqrt input must be non-negative'); return Math.sqrt(x) },
  pow: (x, p) => boundedPower(x, p?.exponent ?? 2),
  log: (x, p) => {
    if (x <= 0) throw new RangeError('log input must be positive')
    const base = p?.base ?? Math.E
    if (base <= 0 || base === 1) throw new RangeError('log base must be positive and not equal to 1')
    return assertFinite(Math.log(x) / Math.log(base))
  },
  round: (x, p) => {
    const d = p?.decimals ?? 0
    if (!Number.isInteger(d) || d < -15 || d > 15) throw new RangeError('round decimals must be an integer between -15 and 15')
    return roundHalfEven(x, d)
  },
  factorial: x => {
    if (!Number.isSafeInteger(x) || x < 0) throw new RangeError('factorial input must be non-negative integer')
    if (x > MAX_FACTORIAL_INPUT) throw new RangeError('factorial input must be at most ' + MAX_FACTORIAL_INPUT)
    let res = 1n
    for (let c = 2n; c <= BigInt(x); c += 1n) res *= c
    return integerResult(res)
  },
}

function fibonacciResult(length: number): JsonObject {
  const sequence: JsonValue[] = []
  let prev = 0n, cur = 1n
  for (let i = 0; i < length; i += 1) { sequence.push(integerResult(prev)); const next = prev + cur; prev = cur; cur = next }
  return { length, sequence, ...(length > 0 ? { nth_fibonacci: sequence.at(-1)! } : {}) }
}

function collatzResult(startingNumber: number): JsonObject {
  let cur = BigInt(startingNumber), maxVal = cur
  const sequence: (number | string)[] = [integerResult(cur)]
  while (cur !== 1n && sequence.length <= 1_000) {
    cur = cur % 2n === 0n ? cur / 2n : cur * 3n + 1n
    if (cur > maxVal) maxVal = cur
    sequence.push(integerResult(cur))
  }
  return { starting_number: startingNumber, sequence, steps: sequence.length - 1, max_value: integerResult(maxVal) }
}

function isPrime(v: number): boolean {
  if (v < 2) return false
  if (v <= 3) return true
  if (v % 2 === 0 || v % 3 === 0) return false
  for (let d = 5; d * d <= v; d += 6) if (v % d === 0 || v % (d + 2) === 0) return false
  return true
}

function factorsOf(v: number): number[] {
  if (v === 0) return []
  const small: number[] = [], large: number[] = []
  for (let d = 1; d * d <= v; d += 1) if (v % d === 0) { small.push(d); const c = v / d; if (c !== d) large.push(c) }
  return small.concat(large.reverse())
}

function primeFactorsOf(v: number): number[] {
  const factors: number[] = []
  let rem = v
  while (rem > 1 && rem % 2 === 0) { factors.push(2); rem /= 2 }
  for (let d = 3; d * d <= rem; d += 2) while (rem % d === 0) { factors.push(d); rem /= d }
  if (rem > 1) factors.push(rem)
  return factors
}

function gcd(left: bigint, right: bigint): bigint {
  let a = absBigInt(left), b = absBigInt(right)
  while (b !== 0n) { const next = a % b; a = b; b = next }
  return a
}

const absBigInt = (v: bigint): bigint => (v < 0n ? -v : v)
const integerResult = (v: bigint): number | string => { const n = Number(v); return Number.isSafeInteger(n) ? n : v.toString() }

function boundedPower(base: number, exponent: number): number {
  if (base !== 0 && Math.abs(exponent) * Math.log10(Math.max(Math.abs(base), 1)) > 308) throw new RangeError('Exponent too large')
  return assertFinite(Math.pow(base, exponent))
}

function exclusiveQuantile(sorted: readonly number[], quantile: number): number {
  if (sorted.length === 1) return sorted[0]!
  const pos = quantile * (sorted.length + 1), lo = Math.floor(pos) - 1
  if (lo < 0) return sorted[0]! + pos * (sorted[1]! - sorted[0]!)
  if (lo >= sorted.length - 1) { const last = sorted.at(-1)!; return last + (pos - sorted.length) * (last - sorted.at(-2)!) }
  return sorted[lo]! + (pos - Math.floor(pos)) * (sorted[lo + 1]! - sorted[lo]!)
}

const sortedMedian = (s: readonly number[]): number => { const m = Math.floor(s.length / 2); return s.length % 2 === 0 ? (s[m - 1]! + s[m]!) / 2 : s[m]! }

function mode(values: readonly number[]): number {
  const counts = new Map<number, number>()
  let best = values[0]!, maxCount = 0
  for (const v of values) { const c = (counts.get(v) ?? 0) + 1; counts.set(v, c); if (c > maxCount) { maxCount = c; best = v } }
  return best
}

function sampleVariance(values: readonly number[], avg = sum(values) / values.length): number {
  let acc = 0; for (const v of values) { const d = v - avg; acc += d * d }
  return acc / (values.length - 1)
}

function sum(values: readonly number[]): number { let t = 0; for (const v of values) t += v; return t }

function minMax(values: readonly number[]): [number, number] {
  let lo = values[0]!, hi = lo
  for (let i = 1; i < values.length; i += 1) { const v = values[i]!; if (v < lo) lo = v; if (v > hi) hi = v }
  return [lo, hi]
}

function roundHalfEven(value: number, decimals: number): number {
  const factor = 10 ** decimals, scaled = value * factor, lower = Math.floor(scaled)
  const eps = Number.EPSILON * Math.max(1, Math.abs(scaled)) * 4
  return (Math.abs(scaled - lower - 0.5) <= eps ? (lower % 2 === 0 ? lower : lower + 1) : Math.round(scaled)) / factor
}

function assertFinite(value: number): number { if (!Number.isFinite(value)) throw new RangeError('result is not finite'); return value }

function requiredFiniteNumber(inputs: JsonObject, name: string): number {
  const v = inputs[name]; if (typeof v !== 'number' || !Number.isFinite(v)) throw new ValidationError(name, 'must be a finite number', v); return v
}
const optionalFiniteNumber = (inputs: JsonObject, name: string): number | undefined =>
  (inputs[name] === undefined ? undefined : requiredFiniteNumber(inputs, name))

function optionalStrictInt(inputs: JsonObject, name: string, fallback: number): number {
  const v = inputs[name]; if (v === undefined) return fallback
  if (typeof v !== 'number' || !Number.isInteger(v)) throw new ValidationError(name, 'must be an integer', v)
  return v
}

function optionalSafeInteger(inputs: JsonObject, name: string): number | undefined {
  const v = inputs[name]; if (v === undefined) return undefined
  if (typeof v !== 'number' || !Number.isSafeInteger(v)) throw new ValidationError(name, 'must be a safe integer', v)
  return v
}

function checkedNumArray(inputs: JsonObject, name: string, pred: (x: number) => boolean, label: string): number[] {
  const v = inputs[name]
  if (!Array.isArray(v) || v.some(x => typeof x !== 'number' || !pred(x))) throw new ValidationError(name, `must be an array of ${label}`, v)
  return [...v] as number[]
}

function optionalNumericParameters(inputs: JsonObject, name: string): NumericParameters | undefined {
  const v = inputs[name]; if (v === undefined) return undefined
  if (!isRecord(v)) throw new ValidationError(name, 'must be an object with finite numeric values', v)
  const out: Record<string, number> = {}
  for (const [k, item] of Object.entries(v)) {
    if (typeof item !== 'number' || !Number.isFinite(item)) throw new ValidationError(name, 'must be an object with finite numeric values', v)
    out[k] = item
  }
  return out
}

type TokenKind = 'comma' | 'identifier' | 'left_parenthesis' | 'number' | 'operator' | 'right_parenthesis' | 'end'
interface ExpressionToken { readonly kind: TokenKind; readonly position: number; readonly value?: string }

const EXPRESSION_CONSTANTS: Readonly<Record<string, number>> = { pi: Math.PI, e: Math.E }
const EXPRESSION_FUNCTIONS: Readonly<Record<string, { readonly arity: number; readonly call: (a: readonly number[]) => number }>> = {
  sin: { arity: 1, call: a => Math.sin(a[0]!) }, cos: { arity: 1, call: a => Math.cos(a[0]!) },
  tan: { arity: 1, call: a => Math.tan(a[0]!) }, log: { arity: 1, call: a => Math.log(a[0]!) },
  sqrt: { arity: 1, call: a => Math.sqrt(a[0]!) }, abs: { arity: 1, call: a => Math.abs(a[0]!) },
  exp: { arity: 1, call: a => Math.exp(a[0]!) }, pow: { arity: 2, call: a => boundedPower(a[0]!, a[1]!) },
}

class ExpressionParser {
  private readonly tokens: readonly ExpressionToken[]
  private index = 0
  private depth = 0

  constructor(source: string) {
    if (!source.trim()) throw new SyntaxError('expression must not be empty')
    if (source.length > MAX_EXPRESSION_LENGTH) throw new RangeError(`expression exceeds ${MAX_EXPRESSION_LENGTH} characters`)
    this.tokens = tokenize(source)
  }

  parse(): number {
    const result = this.parseAdditive()
    if (this.peek().kind !== 'end') throw this.syntax('unexpected token ' + tokenLabel(this.peek()))
    return assertFinite(result)
  }

  private parseAdditive(): number {
    let result = this.parseMultiplicative()
    while (this.peekOp('+') || this.peekOp('-')) {
      const op = this.consume().value!, right = this.parseMultiplicative()
      result = assertFinite(op === '+' ? result + right : result - right)
    }
    return result
  }

  private parseMultiplicative(): number {
    let result = this.parseUnary()
    while (this.peekOp('*') || this.peekOp('/') || this.peekOp('//') || this.peekOp('%')) {
      const op = this.consume().value!, right = this.parseUnary()
      result = assertFinite(op === '*' ? result * right : op === '/' ? result / right : op === '//' ? Math.floor(result / right) : result % right)
    }
    return result
  }

  private parseUnary(): number {
    if (this.peekOp('+')) { this.consume(); return this.parseUnary() }
    if (this.peekOp('-')) { this.consume(); return -this.parseUnary() }
    return this.parsePower()
  }

  private parsePower(): number {
    const base = this.parsePrimary()
    if (!this.peekOp('**')) return base
    this.consume()
    return boundedPower(base, this.parseUnary())
  }

  private parsePrimary(): number {
    const token = this.consume()
    if (token.kind === 'number') return Number(token.value)
    if (token.kind === 'identifier') {
      if (this.peek().kind === 'left_parenthesis') return this.parseFunctionCall(token.value!)
      const c = Object.hasOwn(EXPRESSION_CONSTANTS, token.value!) ? EXPRESSION_CONSTANTS[token.value!] : undefined
      if (c === undefined) throw this.syntax(`Name ${JSON.stringify(token.value)} is not allowed`)
      return c
    }
    if (token.kind === 'left_parenthesis') {
      this.enterDepth()
      const res = this.parseAdditive()
      this.expect('right_parenthesis')
      this.depth -= 1
      return res
    }
    throw this.syntax('expected a number, name, or parenthesized expression')
  }

  private parseFunctionCall(name: string): number {
    const fn = Object.hasOwn(EXPRESSION_FUNCTIONS, name) ? EXPRESSION_FUNCTIONS[name] : undefined
    if (!fn) throw this.syntax(`Function ${JSON.stringify(name)} is not allowed`)
    this.expect('left_parenthesis')
    this.enterDepth()
    const args: number[] = []
    if (this.peek().kind !== 'right_parenthesis') {
      args.push(this.parseAdditive())
      while (this.peek().kind === 'comma') { this.consume(); args.push(this.parseAdditive()) }
    }
    this.expect('right_parenthesis')
    this.depth -= 1
    if (args.length !== fn.arity) throw this.syntax(`${name} received an invalid number of arguments`)
    return assertFinite(fn.call(args))
  }

  private enterDepth(): void { if ((this.depth += 1) > MAX_EXPRESSION_DEPTH) throw this.syntax('expression nesting exceeds ' + MAX_EXPRESSION_DEPTH) }
  private expect(kind: TokenKind): ExpressionToken { const t = this.consume(); if (t.kind !== kind) throw this.syntax(`expected ${kind}, found ${tokenLabel(t)}`); return t }
  private peek(): ExpressionToken { return this.tokens[this.index]! }
  private peekOp(v: string): boolean { const t = this.peek(); return t.kind === 'operator' && t.value === v }
  private syntax(msg: string): SyntaxError { return new SyntaxError(`${msg} at character ${this.peek().position}`) }
  private consume(): ExpressionToken { const t = this.peek(); if (t.kind === 'end') throw this.syntax('unexpected end of expression'); this.index += 1; return t }
}

function tokenize(source: string): ExpressionToken[] {
  const numRe = /(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?/y, idRe = /[A-Za-z_][A-Za-z0-9_]*/y
  const tokens: ExpressionToken[] = []
  let pos = 0
  while (pos < source.length) {
    const ch = source[pos]!
    if (/\s/.test(ch)) { pos += 1; continue }
    numRe.lastIndex = pos
    const num = numRe.exec(source)
    if (num) {
      if (!Number.isFinite(Number(num[0]))) throw new SyntaxError('numeric literal must be finite at character ' + pos)
      tokens.push({ kind: 'number', position: pos, value: num[0] }); pos += num[0].length
    } else {
      idRe.lastIndex = pos
      const id = idRe.exec(source)
      if (id) { tokens.push({ kind: 'identifier', position: pos, value: id[0] }); pos += id[0].length }
      else if (source.startsWith('**', pos) || source.startsWith('//', pos)) { tokens.push({ kind: 'operator', position: pos, value: source.slice(pos, pos + 2) }); pos += 2 }
      else if ('+-*/%'.includes(ch)) { tokens.push({ kind: 'operator', position: pos, value: ch }); pos += 1 }
      else if (ch === '(') { tokens.push({ kind: 'left_parenthesis', position: pos }); pos += 1 }
      else if (ch === ')') { tokens.push({ kind: 'right_parenthesis', position: pos }); pos += 1 }
      else if (ch === ',') { tokens.push({ kind: 'comma', position: pos }); pos += 1 }
      else throw new SyntaxError(`unsupported character ${JSON.stringify(ch)} at character ${pos}`)
    }
    if (tokens.length > MAX_EXPRESSION_TOKENS) throw new RangeError(`expression exceeds ${MAX_EXPRESSION_TOKENS} tokens`)
  }
  tokens.push({ kind: 'end', position: pos })
  return tokens
}

const tokenLabel = (t: ExpressionToken): string => (t.value ? JSON.stringify(t.value) : t.kind)
const TEMPERATURE_UNITS = new Set(['celsius', 'c', 'fahrenheit', 'f', 'kelvin', 'k'])

function buildUnits(spec: Readonly<Record<string, readonly (readonly [string, number])[]>>): Readonly<Record<string, Readonly<Record<string, number>>>> {
  const out: Record<string, Record<string, number>> = {}
  for (const [cat, entries] of Object.entries(spec)) {
    const table: Record<string, number> = {}
    for (const [names, factor] of entries) for (const name of names.split(',')) table[name] = factor
    out[cat] = table
  }
  return out
}

const UNIT_CONVERSIONS = buildUnits({
  length: [['meter,meters,m', 1], ['centimeter,centimeters,cm', 0.01], ['millimeter,millimeters,mm', 0.001], ['kilometer,kilometers,km', 1_000], ['inch,inches,in', 0.0254], ['foot,feet,ft', 0.3048], ['yard,yards,yd', 0.9144], ['mile,miles,mi', 1_609.344]],
  weight: [['gram,grams,g', 1], ['kilogram,kilograms,kg', 1_000], ['pound,pounds,lb', 453.592], ['ounce,ounces,oz', 28.3495], ['stone', 6_350.29], ['ton,tonne', 1_000_000]],
  volume: [['liter,liters,litre,litres,l', 1], ['milliliter,milliliters,millilitre,millilitres,ml', 0.001], ['gallon,gallons,gal', 3.78541], ['quart,quarts,qt', 0.946353], ['pint,pints,pt', 0.473176], ['cup,cups', 0.236588], ['fluid_ounce,fl_oz', 0.0295735]],
  area: [['square_meter,square_meters,m2', 1], ['square_centimeter,square_centimeters,cm2', 0.0001], ['square_kilometer,square_kilometers,km2', 1_000_000], ['square_foot,square_feet,ft2', 0.092903], ['acre,acres', 4_046.86], ['hectare,hectares', 10_000]],
  speed: [['meter_per_second,meters_per_second,mps', 1], ['kilometer_per_hour,kilometers_per_hour,kmh,kph', 0.277778], ['mile_per_hour,miles_per_hour,mph', 0.44704], ['knot,knots,kt', 0.514444]],
})

const findCategory = (src: string, dst: string): string | undefined =>
  Object.entries(UNIT_CONVERSIONS).find(([, c]) => Object.hasOwn(c, src) && Object.hasOwn(c, dst))?.[0]

function convertTemperature(value: number, src: string, dst: string): number {
  const c = src === 'fahrenheit' || src === 'f' ? (value - 32) * 5 / 9 : src === 'kelvin' || src === 'k' ? value - 273.15 : value
  return dst === 'fahrenheit' || dst === 'f' ? c * 9 / 5 + 32 : dst === 'kelvin' || dst === 'k' ? c + 273.15 : c
}
