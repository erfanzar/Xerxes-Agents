// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type DocumentJsonValue = string | number | boolean | null | DocumentJsonObject | readonly DocumentJsonValue[]
export interface DocumentJsonObject { readonly [key: string]: DocumentJsonValue }
export type MaybePromise<T> = T | Promise<T>

export interface PdfExtractedTable { readonly headers: readonly string[]; readonly rows: readonly (readonly (string | number | boolean | null)[])[] }
export interface PdfEmbeddedImage { readonly bytes: Uint8Array }

export interface PdfTextPagePort {
  extractImages?(): MaybePromise<readonly PdfEmbeddedImage[]>
  extractTables?(): MaybePromise<readonly PdfExtractedTable[]>
  extractText(): MaybePromise<string>
}

export interface PdfSourceMetadata {
  readonly author?: string | null; readonly creator?: string | null; readonly format?: string | null
  readonly producer?: string | null; readonly subject?: string | null; readonly title?: string | null
}

export interface PdfTextDocumentPort {
  readonly metadata: PdfSourceMetadata; readonly pageCount: number
  close?(): MaybePromise<void>; page(index: number): MaybePromise<PdfTextPagePort>
}

export interface PdfTextConversionPort {
  open(path: string): MaybePromise<PdfTextDocumentPort>
  toMarkdown?(path: string, pages?: readonly number[]): MaybePromise<string>
}

export interface OcrDocumentPage { readonly markdown: string; readonly metadata?: DocumentJsonObject; readonly pageNumber: number; readonly text?: string }
export interface OcrConvertedDocument { readonly images?: Readonly<Record<string, Uint8Array>>; readonly markdown: string; readonly metadata?: DocumentJsonObject; readonly pages?: readonly OcrDocumentPage[] }
export interface OcrConversionRequest { readonly path: string; readonly useLlm: boolean }
export interface OcrConversionPort { convert(request: OcrConversionRequest): MaybePromise<OcrConvertedDocument> }

export interface OcrDocumentFilesystemPort {
  ensureDirectory(path: string): MaybePromise<void>
  join(directory: string, name: string): string
  writeFile(path: string, bytes: Uint8Array): MaybePromise<void>
}

export interface OcrDocumentDiskSpacePort { freeBytes(path: string): MaybePromise<number> }
