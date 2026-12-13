// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { errorMessage } from '../../core/parse.js'
import { OfficePackageValidationError, UnsupportedOfficeOperationError } from './errors.js'
import { BunOfficePackageDirectory, bunOfficeFileOutput, relationshipTargetPartName, type OfficeBinaryOutputPort, type OfficePackagePort } from './package.js'
import { condenseOoxmlXml, parseOoxmlRelationships } from './xml.js'
import { createOfficeZip, openOfficeZip, type OfficeZipEntry } from './zip.js'

const ENC = new TextEncoder()
const SCHEME_RE = /^[A-Za-z][A-Za-z0-9+.-]*:/
const MAIN_PART: Readonly<Record<OfficePackageKind, string>> = { pptx: 'ppt/presentation.xml', docx: 'word/document.xml', xlsx: 'xl/workbook.xml' }

export type OfficePackageKind = 'docx' | 'pptx' | 'xlsx'
export interface OfficeValidationReport { readonly message?: string; readonly repairs?: number; readonly valid: boolean }
export interface OfficePackageValidator { validate(request: OfficeValidationRequest): Promise<OfficeValidationReport> }
export interface OfficeValidationRequest { readonly kind: OfficePackageKind; readonly originalPackage?: Uint8Array; readonly packageDirectory: OfficePackagePort }
export interface PackOfficePackageOptions { readonly kind: OfficePackageKind; readonly originalPackage?: Uint8Array; readonly validate?: boolean; readonly validator?: OfficePackageValidator }
export interface PackOfficeDirectoryOptions { readonly originalPackage?: Uint8Array; readonly output?: OfficeBinaryOutputPort; readonly validate?: boolean; readonly validator?: OfficePackageValidator }
export interface PackedOfficePackage { readonly bytes: Uint8Array; readonly kind: OfficePackageKind; readonly message: string; readonly validation?: OfficeValidationReport }

export async function packOfficePackage(packageDirectory: OfficePackagePort, options: PackOfficePackageOptions): Promise<PackedOfficePackage> {
  const validation = await validateForPack(packageDirectory, options)
  const entries: OfficeZipEntry[] = []
  for (const partName of await packageDirectory.listParts()) {
    const data = partName.endsWith('.xml') || partName.endsWith('.rels')
      ? ENC.encode(condenseOoxmlXml(await packageDirectory.readText(partName)))
      : await packageDirectory.readBytes(partName)
    entries.push({ data, name: partName })
  }
  return {
    bytes: createOfficeZip(entries),
    kind: options.kind,
    message: `Successfully packed ${entries.length} Office parts as .${options.kind}`,
    ...(validation === undefined ? {} : { validation }),
  }
}

export async function packOfficeDirectory(inputDirectory: string, outputFile: string, options: PackOfficeDirectoryOptions = {}): Promise<PackedOfficePackage> {
  const kind = officePackageKindFromPath(outputFile)
  const packed = await packOfficePackage(new BunOfficePackageDirectory(inputDirectory), {
    kind,
    ...(options.originalPackage === undefined ? {} : { originalPackage: options.originalPackage }),
    ...(options.validate === undefined ? {} : { validate: options.validate }),
    ...(options.validator === undefined ? {} : { validator: options.validator }),
  })
  await (options.output ?? bunOfficeFileOutput).writeBytes(outputFile, packed.bytes)
  return packed
}

export function officePackageKindFromPath(outputFile: string): OfficePackageKind {
  if (typeof outputFile !== 'string' || !outputFile.trim()) throw new TypeError('outputFile must be a non-empty string')
  const ext = outputFile.trim().split('.').at(-1)?.toLowerCase()
  if (ext === 'docx' || ext === 'pptx' || ext === 'xlsx') return ext
  throw new UnsupportedOfficeOperationError(`${outputFile} must end in .docx, .pptx, or .xlsx`)
}

async function validateForPack(packageDirectory: OfficePackagePort, options: PackOfficePackageOptions): Promise<OfficeValidationReport | undefined> {
  if (options.validate === false) return undefined
  const request: OfficeValidationRequest = {
    kind: options.kind, packageDirectory,
    ...(options.originalPackage === undefined ? {} : { originalPackage: options.originalPackage }),
  }
  const report = options.validator === undefined ? await validateNativeOfficeStructure(request) : await options.validator.validate(request)
  if (!report.valid) throw new OfficePackageValidationError(report.message ?? `Office .${options.kind} validation failed`)
  return report
}

async function validateNativeOfficeStructure(request: OfficeValidationRequest): Promise<OfficeValidationReport> {
  const required = ['[Content_Types].xml', '_rels/.rels', MAIN_PART[request.kind]] as const
  const missing = (await Promise.all(required.map(async p => (await request.packageDirectory.hasPart(p) ? undefined : p)))).filter((p): p is string => p !== undefined)
  if (missing.length) return { message: `Missing required Office part(s): ${missing.join(', ')}`, valid: false }
  const relErr = await validateInternalRelationships(request.packageDirectory)
  if (relErr !== undefined) return { message: relErr, valid: false }
  if (request.originalPackage === undefined) return { message: 'Native OOXML structural validation passed', valid: true }
  let baselineNames: Set<string>
  try { baselineNames = new Set(openOfficeZip(request.originalPackage).names) }
  catch (error) { return { message: `Could not read original Office archive for structural validation: ${errorMessage(error)}`, valid: false } }
  const missingBaseline = required.filter(p => !baselineNames.has(p))
  if (missingBaseline.length) return { message: `Original Office archive is missing required part(s): ${missingBaseline.join(', ')}`, valid: false }
  return { message: 'Native OOXML structural validation passed for package and baseline; schema, rendering, and auto-repair validation are not performed.', valid: true }
}

async function validateInternalRelationships(packageDirectory: OfficePackagePort): Promise<string | undefined> {
  for (const partName of await packageDirectory.listParts()) {
    if (!partName.endsWith('.rels')) continue
    let xml: string
    try { xml = condenseOoxmlXml(await packageDirectory.readText(partName)) }
    catch (error) { return `Invalid relationship XML in ${partName}: ${errorMessage(error)}` }
    for (const rel of parseOoxmlRelationships(xml)) {
      if (rel.targetMode?.toLowerCase() === 'external') continue
      if (SCHEME_RE.test(rel.target) || rel.target.startsWith('//')) return `External relationship ${rel.id} in ${partName} is missing TargetMode="External"`
      try { relationshipTargetPartName(partName, rel.target) }
      catch (error) { return `Unsafe relationship ${rel.id} in ${partName}: ${errorMessage(error)}` }
    }
  }
  return undefined
}
