// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** The documents a reply made or changed, as sent on `turn_end` and kept with the chat. Pure: no Node, Bun or DOM. */

export interface MadeFile {
  /** Relative to the task's folder, or absolute for a file saved somewhere else. */
  readonly path: string
  readonly size: number
  readonly modified_at: number
  readonly status: 'new' | 'updated'
}

/** A reply that just ended in the open chat, and the document it left to look at. */
export interface FinishedReply { readonly revision: number; readonly sessionId: string; readonly path?: string }

export const MAX_MADE_FILES = 12

/** Formats people hand to each other. In a code project only these count: its pages, tables and pictures are source. */
const OFFICE = /\.(?:pdf|pptx?|key|docx?|pages|rtf|xlsx?|xlsm|numbers|epub)$/i
const OTHER = /\.(?:html?|md|markdown|txt|csv|tsv|png|jpe?g|gif|webp|svg|mp3|m4a|wav|mp4|mov|zip)$/i

export const isOfficeFile = (path: string): boolean => OFFICE.test(path)
export const isMadeFileType = (path: string): boolean => OFFICE.test(path) || OTHER.test(path)
/** Types the side panel can show, so opening one by itself never lands on "no preview". */
export const isPreviewable = (path: string): boolean => /\.(?:pdf|pptx?|docx?|xls[xm]|csv|tsv|html?|md|markdown|txt|png|jpe?g|gif|webp|svg)$/i.test(path)
export const madeFileName = (path: string): string => path.split(/[\\/]/).filter(Boolean).at(-1) ?? path
export const isElsewhere = (path: string): boolean => path.startsWith('/') || /^[A-Za-z]:[\\/]/.test(path)

const TYPES: readonly (readonly [RegExp, string])[] = [
  [/\.pptx?$/i, 'PowerPoint'], [/\.key$/i, 'Keynote'], [/\.pdf$/i, 'PDF'], [/\.docx?$/i, 'Word document'], [/\.pages$/i, 'Pages document'],
  [/\.rtf$/i, 'Text document'], [/\.xls[xm]?$/i, 'Excel workbook'], [/\.numbers$/i, 'Numbers sheet'], [/\.(?:csv|tsv)$/i, 'Table'],
  [/\.html?$/i, 'Web page'], [/\.(?:md|markdown|txt)$/i, 'Document'], [/\.(?:png|jpe?g|gif|webp|svg)$/i, 'Image'],
  [/\.(?:mp3|m4a|wav)$/i, 'Audio'], [/\.(?:mp4|mov)$/i, 'Video'], [/\.epub$/i, 'Book'], [/\.zip$/i, 'Zip archive'],
]
export const madeFileType = (path: string): string => TYPES.find(([type]) => type.test(path))?.[1] ?? 'File'

export function readMadeFiles(value: unknown): MadeFile[] {
  if (!Array.isArray(value)) return []
  return value.slice(0, MAX_MADE_FILES).flatMap((raw): MadeFile[] => {
    if (!raw || typeof raw !== 'object') return []
    const { path, size, modified_at: modifiedAt, status } = raw as Record<string, unknown>
    if (typeof path !== 'string' || !path || path.length > 4096 || /[\x00-\x1f\x7f]/.test(path)) return []
    if (typeof size !== 'number' || !(size >= 0) || typeof modifiedAt !== 'number' || !Number.isFinite(modifiedAt)) return []
    return [{ path, size, modified_at: modifiedAt, status: status === 'updated' ? 'updated' : 'new' }]
  })
}
