// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
import { relative, resolve } from 'node:path'
import { isRecord } from '../core/parse.js'
import type { ToolExecutor } from '../executors/toolRegistry.js'
import { inspectPatchTargets } from '../tools/applyPatchTool.js'
import type { LspAdapter } from '../tools/claudeTools/search.js'
import { EditDiagnostics, diagnosticKey, formatEditDiagnostics, type Diagnostic } from './editDiagnostics.js'

const WRITES = new Set(['AppendFile', 'ApplyPatchTool', 'Edit', 'FileEditTool', 'NotebookEditTool', 'Write', 'WriteFile', 'append_file', 'apply_patch', 'edit_file', 'write_file'])

/** Turn-owned baselines. A server failure never suppresses the independent checker report. */
export class EditFeedback {
  private readonly before = new Map<string, readonly Diagnostic[] | undefined>()
  private readonly changed = new Set<string>()
  constructor(private readonly cwd: string, private readonly checker = new EditDiagnostics(cwd), private readonly lsp?: LspAdapter) {}

  wrap(executor: ToolExecutor): ToolExecutor {
    return {
      execute: async (call, context, signal) => {
        const name = call.function.name, inputs = call.function.arguments
        const paths = !WRITES.has(name) || !isRecord(inputs) ? []
          : (name === 'ApplyPatchTool' || name === 'apply_patch') && typeof inputs.patch === 'string'
            ? inspectPatchTargets(inputs.patch).writePaths.filter(t => t.trim()).map(t => resolve(this.cwd, t))
            : (() => { const c = inputs.file_path ?? inputs.path ?? inputs.notebook_path; return typeof c === 'string' && c.trim() ? [resolve(this.cwd, c)] : [] })()
        for (const path of paths) {
          await this.checker.noteFileWillChange(path)
          if (this.lsp && !this.before.has(path) && this.before.size < 32) { this.before.set(path, undefined); this.before.set(path, await this.collect(path, signal)) }
          if (signal?.aborted) throw new DOMException('Edit cancelled', 'AbortError')
        }
        const result = await executor.execute(call, context, signal)
        for (const path of paths) if (this.changed.size < 128) this.changed.add(path)
        return result
      },
    }
  }

  async report(signal?: AbortSignal): Promise<string> {
    if (!this.changed.size) return ''
    const checker = await this.checker.report().catch(() => undefined)
    const reports = checker?.text ? [checker.text] : []
    if (!this.lsp || signal?.aborted) return reports.join('\n\n')
    let unconfirmed = 0
    for (const path of [...this.changed].slice(0, 8)) {
      if (signal?.aborted) break
      const after = await this.collect(path, signal)
      if (!after) { unconfirmed++; continue }
      const baseline = this.before.get(path), keys = new Set(baseline?.map(diagnosticKey))
      const added = after.filter(item => !keys.has(diagnosticKey(item)))
      const formatted = added.length ? formatEditDiagnostics([{ path, diagnostics: added }], { cwd: this.cwd, source: 'lsp', maxChars: 1500 }).text : ''
      if (formatted) reports.push(baseline ? formatted : formatted.replace('new problem(s)', 'current problem(s) (pre-edit baseline unconfirmed)'))
    }
    if (unconfirmed) reports.push(`[lsp] Diagnostics unconfirmed for ${unconfirmed} edited file(s); server unavailable, unsupported, or no matching-version publication. Checker results above are independent.`)
    if (this.changed.size > 8) reports.push('[lsp] Diagnostic report limited to 8 edited files.')
    return reports.join('\n\n').slice(0, 6000)
  }

  private async collect(path: string, signal?: AbortSignal): Promise<readonly Diagnostic[] | undefined> {
    try {
      const abort = AbortSignal.any([AbortSignal.timeout(1500), ...(signal ? [signal] : [])])
      const res = await this.lsp!.execute({ action: 'diagnostics', filePath: relative(this.cwd, path), line: 0, character: 0, diagnosticsWaitMs: 1000 }, abort)
      if (!isRecord(res) || res.fresh !== true || !Array.isArray(res.diagnostics)) return undefined
      const diagnostics: Diagnostic[] = []
      for (const item of res.diagnostics) {
        if (!isRecord(item) || typeof item.message !== 'string' || !isRecord(item.range) || !isRecord(item.range.start) || !isRecord(item.range.end)) return undefined
        const { start, end } = item.range
        if (![start.line, start.character, end.line, end.character].every(v => Number.isSafeInteger(v) && Number(v) >= 0)) return undefined
        if (item.severity === 3 || item.severity === 4) continue
        diagnostics.push({
          source: 'lsp', code: '', severity: item.severity === 2 ? 'warning' : 'error', message: item.message,
          range: { startLine: Number(start.line) + 1, startColumn: Number(start.character) + 1, endLine: Number(end.line) + 1, endColumn: Number(end.character) + 1 },
        })
      }
      return diagnostics
    } catch { return undefined }
  }
}
