// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export class OfficePackageError extends Error {
  constructor(message: string, options: { readonly cause?: unknown } = {}) { super(message, options); this.name = 'OfficePackageError' }
}
export class OfficePackagePartNotFoundError extends OfficePackageError {
  readonly partName: string
  constructor(partName: string) { super(`Office package part not found: ${partName}`); this.name = 'OfficePackagePartNotFoundError'; this.partName = partName }
}
export class UnsupportedOfficeOperationError extends OfficePackageError {
  constructor(message: string) { super(message); this.name = 'UnsupportedOfficeOperationError' }
}
export class OfficePackageValidationError extends OfficePackageError {
  constructor(message: string) { super(message); this.name = 'OfficePackageValidationError' }
}
export class AmbiguousTrackedChangeAuthorError extends OfficePackageError {
  constructor(message: string) { super(message); this.name = 'AmbiguousTrackedChangeAuthorError' }
}
export class UnsupportedOfficeZipError extends OfficePackageError {
  constructor(message: string) { super(message); this.name = 'UnsupportedOfficeZipError' }
}
export class OfficeZipEntryTooLargeError extends UnsupportedOfficeZipError {
  readonly entry: string; readonly limit: number
  constructor(entry: string, limit: number) {
    super(`ZIP entry ${entry} is larger than ${limit} bytes`); this.name = 'OfficeZipEntryTooLargeError'; this.entry = entry; this.limit = limit
  }
}
