// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdir } from 'node:fs/promises'
import { join } from 'node:path'

import type { OcrDocumentFilesystemPort } from './types.js'

export const bunOcrDocumentFilesystem: OcrDocumentFilesystemPort = {
  ensureDirectory: async path => { await mkdir(path, { recursive: true }) },
  join,
  writeFile: async (path, bytes) => { await Bun.write(path, bytes) },
}
