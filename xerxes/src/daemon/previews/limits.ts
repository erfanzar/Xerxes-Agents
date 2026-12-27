// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

const MiB = 1024 * 1024

export const PREVIEW_FILE_LIMITS = Object.freeze({
  image: 10 * MiB, pdf: 10 * MiB, table: 32 * MiB, sheet: 32 * MiB, document: 32 * MiB, html: 4 * MiB, slides: 200 * MiB, page: 32 * MiB,
})
export const PREVIEW_PART_LIMIT = 64 * MiB

export interface TableLimits {
  readonly maxRows: number; readonly maxColumns: number; readonly maxCellChars: number; readonly maxChars: number
}
export const TABLE_LIMITS: TableLimits = Object.freeze({ maxRows: 1000, maxColumns: 100, maxCellChars: 1000, maxChars: 2 * MiB })

export interface DocumentLimits {
  readonly maxBlocks: number; readonly maxChars: number; readonly maxTableRows: number; readonly maxTableColumns: number
}
export const DOCUMENT_LIMITS: DocumentLimits = Object.freeze({ maxBlocks: 5000, maxChars: 2 * MiB, maxTableRows: 500, maxTableColumns: 50 })

export const capCell = (value: string, max: number): string =>
  value.length > max ? `${value.slice(0, Math.max(0, max - 1))}…` : value
