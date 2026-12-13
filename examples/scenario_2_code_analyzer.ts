// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Scenario 2: concurrent TypeScript code analysis through native tool ports. */

import { ToolRegistry, type JsonObject } from '../xerxes/src/index.js'
import { divider, runMain, stringTool } from './native_demo_support.js'

export interface CodeAnalysis {
  readonly complexity: number
  readonly issues: readonly string[]
  readonly statistics: Readonly<Record<string, number>>
  readonly suggestions: readonly string[]
}

const count = (value: string, re: RegExp): number => value.match(re)?.length ?? 0

export function analyzeTypeScriptCode(code: string): CodeAnalysis {
  const statistics = {
    classes: count(code, /\bclass\s+[A-Za-z_$]/g),
    conditions: count(code, /\bif\s*\(/g) + count(code, /\bswitch\s*\(/g),
    functions: count(code, /\b(?:async\s+)?function\s+[A-Za-z_$]/g) + count(code, /=>/g),
    imports: count(code, /\bimport\s/g),
    loops: count(code, /\b(?:for|while)\s*\(/g),
  }
  const issues = /\bany\b/.test(code) ? ['Avoid broad any; model the boundary with unknown or a concrete type.'] : []
  const suggestions = [
    ...(/console\.log\(/.test(code) ? ['Consider structured logging for production paths.'] : []),
    ...(/catch\s*\{/.test(code) ? ['Preserve a caught error when recovery needs context.'] : []),
    ...(!/\b(?:describe|test|it)\s*\(/.test(code) ? ['Add focused tests for observable behavior.'] : []),
  ]
  return { statistics, complexity: statistics.loops + statistics.conditions, issues, suggestions }
}

const SECURITY_PATTERNS: ReadonlyArray<readonly [RegExp, string]> = [
  [/\beval\s*\(/, 'eval() executes arbitrary code.'],
  [/\b(?:exec|spawn)\s*\([^)]*shell\s*:\s*true/, 'shell: true can introduce command injection.'],
  [/\b(?:apiKey|password|secret)\s*[:=]\s*['"][^'"]+['"]/i, 'Hard-coded credential-like value detected.'],
  [/\bfetch\s*\(\s*['"]http:/, 'Plain HTTP request may expose data in transit.'],
  [/\bnew Function\s*\(/, 'Dynamic Function construction executes arbitrary code.'],
]

export function findSecurityIssues(code: string): string[] {
  return SECURITY_PATTERNS.filter(([p]) => p.test(code)).map(([, msg]) => msg)
}

export function suggestRefactoring(code: string): string[] {
  const s = [
    ...(code.split('\n').length > 40 ? ['Split the large unit into small named helpers with testable inputs and outputs.'] : []),
    ...(count(code, /\bif\s*\(/g) > 3 ? ['Use early returns or a strategy map to reduce conditional nesting.'] : []),
    ...(/\b(?:let|var)\b/.test(code) ? ['Prefer const for values that are not reassigned.'] : []),
  ]
  return s.length ? s : ['The example is already small; keep the API boundary explicit.']
}

export function generateTests(code: string): string {
  const names = [...code.matchAll(/\b(?:async\s+)?function\s+([A-Za-z_$][\w$]*)/g)].map(m => m[1]).filter(Boolean)
  return (names.length ? names : ['targetFunction'])
    .map(n => `test('${n} returns the expected value', () => {\n  expect(${n}(/* fixture */)).toEqual(/* expected */)\n})`)
    .join('\n\n')
}

export function checkBestPractices(code: string): { readonly failed: readonly string[]; readonly passed: readonly string[] } {
  const passed: string[] = []
  const failed: string[] = []
  const check = (ok: boolean, passMsg: string, failMsg: string) => (ok ? passed : failed).push(ok ? passMsg : failMsg)
  check(/\bimport\s/.test(code), 'Uses explicit module imports.', 'Use explicit module imports.')
  check(!/\bany\b/.test(code), 'Avoids broad any annotations.', 'Replace any with a concrete type or unknown at untrusted boundaries.')
  check(/\btry\s*\{/.test(code), 'Contains explicit error handling.', 'Add contextual error handling where operations can fail.')
  return { passed, failed }
}

const ANALYSIS_TOOLS: ReadonlyArray<readonly [string, string, (code: string) => unknown]> = [
  ['analyze_typescript_code', 'Analyze TypeScript source for structural quality.', analyzeTypeScriptCode],
  ['find_security_issues', 'Find obvious security hazards in TypeScript source.', findSecurityIssues],
  ['suggest_refactoring', 'Suggest behavior-preserving refactoring steps.', suggestRefactoring],
  ['generate_tests', 'Generate a small Bun test skeleton.', generateTests],
  ['check_best_practices', 'Check a few portable TypeScript practices.', checkBestPractices],
]

export function createCodeAnalysisRegistry(): ToolRegistry {
  const registry = new ToolRegistry()
  for (const [name, desc, fn] of ANALYSIS_TOOLS) registry.register(stringTool(name, desc), (i: JsonObject) => fn(String(i.code ?? '')))
  return registry
}

export const SAMPLE_CODE = `import { spawn } from 'node:child_process'\n\nclass DataProcessor {\n  apiKey = 'example-not-a-real-key'\n  process(data: number[]): number[] {\n    return data.map(item => item > 100 ? item * 2 : item)\n  }\n  execute(command: string): void {\n    spawn(command, { shell: true })\n  }\n}\n\nfunction average(values: number[]): number {\n  if (values.length === 0) return 0\n  return values.reduce((total, value) => total + value, 0) / values.length\n}`

async function main(): Promise<void> {
  divider('SCENARIO 2: INTELLIGENT CODE ANALYSIS AGENT')
  const registry = createCodeAnalysisRegistry()
  const names = ANALYSIS_TOOLS.map(([n]) => n)
  const results = await Promise.all(names.map(name => registry.execute({ id: `analysis-${name}`, type: 'function', function: { name, arguments: { code: SAMPLE_CODE } } }, { metadata: {} })))
  for (const [i, result] of results.entries()) console.log(`\n${names[i]}\n${'-'.repeat(48)}\n${result}`)
  console.log('\nAll analyses ran concurrently through the native ToolRegistry; no model or provider is needed.')
}

if (import.meta.main) runMain(main)
