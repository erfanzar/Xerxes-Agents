// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Slides, Word pages and first-page pictures through macOS's own Quick Look, the reader behind a press of Space in Finder. Nothing
 * is installed, nothing leaves the computer, and PowerPoint or Keynote does not have to be there.
 */

import { mkdtemp, readdir, readFile, rm, stat } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { basename, extname, join } from 'node:path'

import { appName, OPENS_WITH_JXA, readerOf } from '../../core/fileOpeners.js'
import { sniffImageMediaType } from '../../core/multimodal.js'
import { DEFAULT_OSASCRIPT_PATH, runPdfCommand, type PdfCommandRunner } from '../../tools/pdfRender.js'
import { withPieCharts } from './pieCharts.js'

export interface QuickLookOptions {
  readonly platform?: NodeJS.Platform; readonly runner?: PdfCommandRunner; readonly qlmanagePath?: string; readonly osascriptPath?: string
  readonly tempRoot?: string; readonly timeoutMs?: number
}
/** Each slide is markup laid out in CSS pixels; `css` and `images` (by the name in `src`) are shared by all of them. */
export interface SlideDeck {
  readonly width: number; readonly height: number; readonly css: string; readonly slides: readonly string[]
  readonly images: Readonly<Record<string, string>>; readonly totalSlides: number
}

/** A word-processing file laid out on one long sheet of paper, in the same form as a slide. */
export interface PaperPage { readonly width: number; readonly css: string; readonly html: string; readonly images: Readonly<Record<string, string>> }

const QLMANAGE = '/usr/bin/qlmanage', TIMEOUT_MS = 40_000
export const MAX_SLIDES = 200
/** A reply travels in one 16 MiB frame, so the slides and their pictures stay well below it. */
const MAX_HTML_BYTES = 24 * 1024 * 1024, MAX_MARKUP_CHARS = 3 * 1024 * 1024, MAX_IMAGE_BYTES = 8 * 1024 * 1024, HEAVY_IMAGE_BYTES = 600 * 1024

/** Redraws what a browser cannot show (Quick Look writes shapes as small PDFs) at twice its size, and shrinks huge photos. */
const REDRAW_JXA = `ObjC.import('AppKit')
function run(argv) {
  var max = 2000
  argv.forEach(function (path) {
    var rep = $.NSImageRep.imageRepWithContentsOfFile(path)
    if (rep.isNil()) return
    var pixels = Number(rep.pixelsWide), photo = pixels > 0, w = photo ? pixels : Number(rep.size.width), h = photo ? Number(rep.pixelsHigh) : Number(rep.size.height)
    if (!(w > 0 && h > 0)) return
    var k = Math.min(photo ? 1 : 2, max / w, max / h), pw = Math.max(1, Math.ceil(w * k)), ph = Math.max(1, Math.ceil(h * k))
    var map = $.NSBitmapImageRep.alloc.initWithBitmapDataPlanesPixelsWidePixelsHighBitsPerSampleSamplesPerPixelHasAlphaIsPlanarColorSpaceNameBytesPerRowBitsPerPixel(null, pw, ph, 8, 4, true, false, $.NSDeviceRGBColorSpace, 0, 0)
    $.NSGraphicsContext.saveGraphicsState
    $.NSGraphicsContext.setCurrentContext($.NSGraphicsContext.graphicsContextWithBitmapImageRep(map))
    rep.drawInRect($.NSMakeRect(0, 0, pw, ph))
    $.NSGraphicsContext.restoreGraphicsState
    var solid = photo && !rep.hasAlpha
    map.representationUsingTypeProperties(solid ? 3 : 4, $(solid ? { NSImageCompressionFactor: 0.85 } : {})).writeToFileAtomically(path + '.shown', true)
  })
}`

const LENGTHS = /((?:^|[;{\s"])(?:font-size|(?:min-|max-)?(?:width|height)|top|left|right|bottom|(?:margin|padding)(?:-(?:top|left|right|bottom))?|text-indent|letter-spacing|border(?:-(?:top|left|right|bottom))?-width|border-radius)\s*:\s*)(-?\d+(?:\.\d+)?)(?=\s*(?:[;}"]|$))/gi
/** Quick Look writes bare numbers, which only an old-style page reads as pixels. */
const withUnits = (css: string): string => css.replace(LENGTHS, '$1$2px')

/** Quick Look moves a bullet left by its paragraph's margin on top of the hanging indent, which puts it outside its box. */
const withBullets = (css: string): string => css.replace(/margin-left:\s*-(\d+(?:\.\d+)?)px;\s*padding-right:\s*(\d+(?:\.\d+)?)px/gi, (_, back: string, gap: string) => `margin-left:0px; padding-right:${Math.max(4, Number(gap) - Number(back))}px`)

/** Only what lays a slide out: no scripts, handlers, frames, links or anything that could load. */
export function plainMarkup(html: string): string {
  return html
    .replace(/<(script|iframe|object|embed|form|noscript|template)\b[\s\S]*?<\/\1\s*>/gi, '')
    .replace(/<\/?(?:script|iframe|object|embed|form|noscript|template|link|meta|base|input|button|html|head|body|title)\b[^>]*>/gi, '')
    .replace(/\son[a-z]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '')
    .replace(/\s(?:href|srcset|action|formaction|xlink:href)\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)/gi, '')
}
const plainCss = (css: string): string => css.replace(/@import[^;]*;?/gi, '').replace(/url\s*\([^)]*\)/gi, 'none').replace(/<\/?style/gi, '')

export function slidesOf(html: string): Omit<SlideDeck, 'images'> | undefined {
  const starts = [...html.matchAll(/<div\b[^>]*\bclass="slide"[^>]*>/gi)].map(m => m.index)
  if (!starts.length) return undefined
  const css = plainCss(styleText(html))
  const size = /div\.slide\s*,\s*div\.loading-slide\s*\{\s*width\s*:\s*(\d+(?:\.\d+)?)(?:px)?\s*;\s*height\s*:\s*(\d+(?:\.\d+)?)/i.exec(css)
  const width = Number(size?.[1]), height = Number(size?.[2])
  if (!(width > 0 && height > 0 && width < 20_000 && height < 20_000)) return undefined
  const slides: string[] = []
  let room = MAX_MARKUP_CHARS - css.length
  for (const [i, start] of starts.slice(0, MAX_SLIDES).entries()) {
    const slide = withUnits(plainMarkup(html.slice(start, starts[i + 1] ?? html.length).replace(/<style\b[^>]*>[\s\S]*?<\/style\s*>/gi, '')))
    if ((room -= slide.length) < 0) break
    slides.push(slide)
  }
  if (!slides.length) return undefined
  return { width, height, css: withBullets(withUnits(css)), slides, totalSlides: starts.length }
}

const styleText = (html: string): string => [...html.matchAll(/<style\b[^>]*>([\s\S]*?)<\/style\s*>/gi)].map(m => m[1] ?? '').join('\n')

/** Quick Look leaves out the space a document puts after every paragraph by default, so the caller passes it in points. */
export function paperOf(html: string, spaceAfter = 0): Omit<PaperPage, 'images'> | undefined {
  const start = html.search(/<body\b/i), css = plainCss(styleText(html))
  const width = Number(/<meta\b[^>]*content="width=(\d+)/i.exec(html)?.[1] ?? 612)
  if (start < 0 || !(width >= 200 && width < 5_000)) return undefined
  // Quick Look caps a cell at its column's width; Word gives it that width.
  const body = withUnits(plainMarkup(html.slice(start).replace(/<style\b[^>]*>[\s\S]*?<\/style\s*>/gi, ''))).replace(/(<td\b[^>]*><div style=")max-width:/gi, '$1width:')
  if (body.length + css.length > MAX_MARKUP_CHARS) return undefined
  const spaced = spaceAfter <= 0 ? '' : [...css.matchAll(/\.(s\d+)\.\1\.\1\s*\{([^}]*)\}/g)]
    .filter(([, , rule]) => /margin-bottom:\s*0;/.test(rule!) && /margin-top:\s*0;/.test(rule!) && !/text-indent:\s*-/.test(rule!))
    .map(([, name]) => `p.${name}.${name}.${name}.${name}{margin-bottom:${spaceAfter}px}td p.${name}.${name}.${name}.${name}{margin-bottom:0}`).join('\n')
  return { width, css: withUnits(css) + spaced, html: body }
}

async function inScratch<T>(options: QuickLookOptions, work: (dir: string) => Promise<T>): Promise<T> {
  const dir = await mkdtemp(join(options.tempRoot ?? tmpdir(), 'xerxes-look-'))
  try { return await work(dir) } finally { await rm(dir, { recursive: true, force: true }) }
}
const available = (options: QuickLookOptions): boolean => (options.platform ?? process.platform) === 'darwin'

/** Quick Look's page for a file, its markup read by `layOut` and its pictures made ready to travel inside it. */
async function readLaidOut<T extends object>(file: string, options: QuickLookOptions, layOut: (html: string) => T | undefined, markupOf: (laid: T) => readonly string[]): Promise<(T & { images: Record<string, string> }) | undefined> {
  if (!available(options)) return undefined
  const run = options.runner ?? runPdfCommand, timeoutMs = options.timeoutMs ?? TIMEOUT_MS
  return inScratch(options, async dir => {
    const made = await run([options.qlmanagePath ?? QLMANAGE, '-p', '-o', dir, file], { timeoutMs })
    if (made.timedOut || made.code !== 0) return undefined
    const folder = join(dir, `${basename(file)}.qlpreview`), page = join(folder, 'Preview.html')
    if (!((await stat(page).catch(() => undefined))?.size ?? 0) || (await stat(page)).size > MAX_HTML_BYTES) return undefined
    const laid = layOut(await readFile(page, 'utf8'))
    if (!laid) return undefined
    const used = new Set(markupOf(laid).flatMap(s => [...s.matchAll(/\ssrc="([^"]+)"/gi)].map(m => m[1]!)))
    const files = (await readdir(folder)).filter(name => used.has(name) && /^Attachment\d+\.[a-z0-9]+$/i.test(name))
    const sizes = await Promise.all(files.map(async name => (await stat(join(folder, name))).size))
    const redraw = files.filter((name, i) => !/^\.(?:png|jpe?g|gif|webp)$/i.test(extname(name)) || sizes[i]! > HEAVY_IMAGE_BYTES)
    for (let i = 0; i < redraw.length; i += 200) {
      await run([options.osascriptPath ?? DEFAULT_OSASCRIPT_PATH, '-l', 'JavaScript', '-e', REDRAW_JXA, ...redraw.slice(i, i + 200).map(name => join(folder, name))], { timeoutMs })
    }
    const images: Record<string, string> = {}
    let total = 0
    for (const name of files) {
      const bytes = await readFile(join(folder, `${name}.shown`)).catch(() => readFile(join(folder, name))).catch(() => undefined), type = bytes && sniffImageMediaType(bytes)
      if (!bytes || !type || (total += bytes.length) > MAX_IMAGE_BYTES) continue
      images[name] = `data:${type};base64,${bytes.toString('base64')}`
    }
    return { ...laid, images }
  })
}

/** A deck's slides, or undefined where Quick Look is missing or cannot read the file. */
export async function readSlides(file: string, options: QuickLookOptions = {}): Promise<SlideDeck | undefined> {
  const deck = await readLaidOut(file, options, slidesOf, d => d.slides)
  if (!deck || extname(file).toLowerCase() !== '.pptx' || !Object.keys(deck.images).length) return deck
  // A deck whose charts cannot be read still has its slides.
  try { return withPieCharts(deck, new Uint8Array(await readFile(file))) } catch { return deck }
}

export const readPaper = (file: string, spaceAfter: number, options: QuickLookOptions = {}): Promise<PaperPage | undefined> =>
  readLaidOut(file, options, html => paperOf(html, spaceAfter), page => [page.html])

/** A picture of a file's first page, slide or sheet, as Finder shows it. */
export async function readThumbnail(file: string, size: number, options: QuickLookOptions = {}): Promise<Uint8Array | undefined> {
  if (!available(options)) return undefined
  return inScratch(options, async dir => {
    const made = await (options.runner ?? runPdfCommand)([options.qlmanagePath ?? QLMANAGE, '-t', '-s', String(size), '-o', dir, file], { timeoutMs: options.timeoutMs ?? 15_000 })
    if (made.timedOut || made.code !== 0) return undefined
    return readFile(join(dir, `${basename(file)}.png`)).catch(() => undefined)
  })
}

const openers = new Map<string, string>()
/** The app this Mac opens such a file with, such as "PowerPoint". */
export async function opensWith(file: string, options: QuickLookOptions = {}): Promise<string> {
  if (!available(options)) return ''
  const type = extname(file).toLowerCase(), known = openers.get(type)
  if (known !== undefined) return known
  const found = await (options.runner ?? runPdfCommand)([options.osascriptPath ?? DEFAULT_OSASCRIPT_PATH, '-l', 'JavaScript', '-e', OPENS_WITH_JXA, file], { timeoutMs: 5_000 })
  const name = found.code === 0 ? readerOf(file, appName(found.stdout)) : ''
  if (name) openers.set(type, name)
  return name
}
