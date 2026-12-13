// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { appendFile, mkdir } from 'node:fs/promises'
import { dirname } from 'node:path'

import type { SafetyEvaluationReport, SafetyEvaluationReportStore, SafetyReportFilesystemPort } from './types.js'

export const bunSafetyReportFilesystem: SafetyReportFilesystemPort = {
  appendText: async (path, text) => { await appendFile(path, text, 'utf8') },
  dirname,
  ensureDirectory: async path => { await mkdir(path, { recursive: true }) },
}

export const serializeSafetyEvaluationReport = (report: SafetyEvaluationReport): string => `${JSON.stringify(report)}\n`

export class JsonlSafetyReportStore implements SafetyEvaluationReportStore {
  constructor(
    private readonly path: string,
    private readonly filesystem: SafetyReportFilesystemPort = bunSafetyReportFilesystem,
  ) {
    if (path.trim() === '') throw new RangeError('report path must not be empty')
  }

  async save(report: SafetyEvaluationReport): Promise<void> {
    await this.filesystem.ensureDirectory(this.filesystem.dirname(this.path))
    await this.filesystem.appendText(this.path, serializeSafetyEvaluationReport(report))
  }
}
