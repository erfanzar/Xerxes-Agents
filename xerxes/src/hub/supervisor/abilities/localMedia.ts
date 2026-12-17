// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { accessSync, constants, lstatSync } from 'node:fs'
import { lstat, mkdtemp, rm } from 'node:fs/promises'
import { homedir, tmpdir } from 'node:os'
import { delimiter, extname, isAbsolute, join } from 'node:path'

import type { ProviderProfile } from '../../../bridge/profiles.js'
import { imageSize } from '../../../core/imageFit.js'
import { sniffImageMediaType } from '../../../core/multimodal.js'
import type { UserMessage } from '../../../types/messages.js'
import { isRecord } from '../../protocol.js'
import { AnchoredWorkspaceFiles, OversizedObservationFile } from './anchoredFiles.js'
import { MEDIA_EDGE, MEDIA_FRAMES, MEDIA_IMAGE_BYTES, MEDIA_TURN_BYTES, mediaImage, type MediaImage } from './mediaImage.js'
import { CONTROL_CHAR_RE, PROTECTED_PATH_SEGMENT_RE, boundedAbort } from './storeUtils.js'

const MAX_PIXELS = 25_000_000, MAX_SECONDS = 6 * 3600, MAX_DIMENSION = 16384
const IMAGE_FORMATS = new Map([['.png', 'png'], ['.jpg', 'jpeg'], ['.jpeg', 'jpeg'], ['.webp', 'webp'], ['.gif', 'gif']])
const UNREADABLE = 'Unreadable or unsupported media file. Check its contents, permissions and path (symlinks and hard links are refused).'

export interface MediaInput {
  readonly kind: 'image' | 'video'; readonly path: string; readonly workspace: string
  readonly start?: number; readonly end?: number; readonly frames?: number
}
export interface MediaFrame { readonly image: MediaImage; readonly seconds?: number }

/** In-process only. Never accept these capabilities or media envelopes over JSON-RPC. */
export interface MediaTurn {
  view(input: MediaInput, signal?: AbortSignal): Promise<unknown>
  drain(): UserMessage[]
  authorizeImages(model: string, profile: ProviderProfile, urls: readonly string[]): boolean
  close(): void
}

/** The macOS app ships LGPL ffmpeg and ffprobe in `ffmpeg/` beside its packaged CLI (`Contents/Resources/runtime`). */
export const BUNDLED_MEDIA_DIR = join(import.meta.dir, 'ffmpeg')

/** The app's own copy first, then PATH and the Homebrew prefixes. */
export function mediaExecutable(name: 'ffmpeg' | 'ffprobe', which = Bun.which, bundledDir = BUNDLED_MEDIA_DIR): string {
  const bundled = join(bundledDir, name)
  if (executableFile(bundled)) return bundled
  const path = [...(process.env.PATH ?? '').split(delimiter).filter(isAbsolute), '/opt/homebrew/bin', '/usr/local/bin'].join(delimiter)
  const exe = which(name, { PATH: path })
  if (!exe) throw new Error(`${name} missing. Install FFmpeg with ffprobe to view local media.`)
  return exe
}

/** A regular executable file; links and folders are not followed. */
function executableFile(path: string): boolean {
  try {
    if (!lstatSync(path).isFile()) return false
    accessSync(path, constants.X_OK)
    return true
  } catch { return false }
}

export async function mediaPath(root: string, raw: string, ownerText?: string): Promise<string> {
  const external = raw.startsWith('~/') || isAbsolute(raw)
  const expanded = raw.startsWith('~/') ? homedir() + raw.slice(1) : raw
  if (external) {
    if (!ownerText) throw new Error('Absolute and ~/ paths require a private live-owner turn')
    const normal = (s: string) => s.replaceAll('\u202f', ' ').replaceAll('~/', homedir() + '/')
    const text = normal(ownerText)
    const matches = (file: string) => {
      for (let i = text.indexOf(file); i >= 0; i = text.indexOf(file, i + 1)) {
        if ((i === 0 || /[\s"'(`\[]/.test(text[i - 1]!)) && (i + file.length === text.length || /[\s"')`\],.!?]/.test(text[i + file.length]!))) return true
      }
      return false
    }
    if (!matches(normal(expanded)) && !matches(normal(JSON.stringify(expanded)))) throw new Error('Include the full media path in your current private message')
  }
  const path = external ? expanded : root.replace(/\/$/, '') + '/' + raw.replace(/^\.\//, '')
  if (!isAbsolute(root) || raw.startsWith('~') && !external) throw new Error('Refused private or unsafe media path')
  checkMediaPath(path)
  const alternate = path.replace(/ (?=(?:am|pm)\.[^.\/]+$)/i, '\u202f')
  if (alternate !== path) {
    try { await lstat(path) } catch (e) {
      if (isRecord(e) && e.code === 'ENOENT') return alternate
      throw new Error(UNREADABLE)
    }
  }
  return path
}

/** Native selections have explicit owner authority for exactly this path, without spelling corrections. */
export function checkMediaPath(path: string): void {
  if (!isAbsolute(path) || path.length > 4096 || CONTROL_CHAR_RE.test(path) || path.includes('\\')
    || path.slice(1).split('/').some(s => !s || s === '.' || s === '..' || PROTECTED_PATH_SEGMENT_RE.test(s)
      || /^(?:\.aws|\.gnupg|\.kube|\.netrc|\.credentials|credentials?|secrets?)(?:[._-]|$)/i.test(s))) throw new Error('Refused private or unsafe media path')
}

async function run(exe: string, args: string[], maxBytes: number, signal: AbortSignal): Promise<Buffer> {
  signal.throwIfAborted()
  const child = Bun.spawn([exe, '-v', 'error', '-max_alloc', '134217728', ...args], {
    stdin: 'ignore', stdout: 'pipe', stderr: 'ignore', env: { LC_ALL: 'C' },
  })
  const kill = () => { if (child.exitCode === null) child.kill('SIGKILL') }
  signal.addEventListener('abort', kill, { once: true })
  const chunks: Uint8Array[] = []
  const reader = child.stdout.getReader()
  let length = 0
  try {
    for (;;) {
      const { value: chunk, done } = await reader.read()
      if (done) break
      length += chunk.byteLength
      if (length > maxBytes) throw new Error('Decoded media output too large')
      chunks.push(chunk)
    }
    const code = await child.exited
    signal.throwIfAborted()
    if (code !== 0 || !length) throw new Error(UNREADABLE)
    return Buffer.concat(chunks, length)
  } finally {
    reader.releaseLock()
    signal.removeEventListener('abort', kill)
    kill()
    await child.exited
  }
}

function checkSize(width: number, height: number) {
  if (![width, height].every(n => Number.isSafeInteger(n) && n > 0)) throw new Error(UNREADABLE)
  if (width > MAX_DIMENSION || height > MAX_DIMENSION || width * height > MAX_PIXELS) throw new Error('Media too large (25 MP or 16384 pixels per edge maximum)')
}

function probeInfo(bytes: Buffer, video: boolean) {
  const parsed: unknown = JSON.parse(bytes.toString())
  const stream = isRecord(parsed) && Array.isArray(parsed.streams) ? parsed.streams[0] : undefined
  if (!isRecord(stream) || !isRecord(parsed) || !isRecord(parsed.format) || (isRecord(stream.disposition) && stream.disposition.attached_pic === 1)) throw new Error(UNREADABLE)
  const width = Number(stream.width), height = Number(stream.height)
  checkSize(width, height)
  const duration = Number(stream.duration ?? parsed.format.duration)
  const [num, den] = String(stream.avg_frame_rate === '0/0' ? stream.r_frame_rate : stream.avg_frame_rate).split('/').map(Number)
  const fps = Number(num) / Number(den)
  if (video && (!Number.isFinite(duration) || duration <= 0 || !Number.isFinite(fps) || fps <= 0)) throw new Error(UNREADABLE)
  if (video && duration > MAX_SECONDS) throw new Error('Video too large (6 hours maximum)')
  return { width, height, duration, fps }
}

export function sampleTimes(input: MediaInput, duration: number, fps: number, available: number): number[] {
  const start = input.start ?? 0, end = input.end ?? duration, requested = input.frames ?? Math.min(available, MEDIA_FRAMES)
  if (![start, end].every(Number.isFinite) || start < 0 || start >= end || end > duration) throw new Error(`Choose start and end seconds within 0..${duration}, with start before end`)
  if (!Number.isSafeInteger(requested) || requested < 1 || requested > MEDIA_FRAMES || requested > available) throw new Error('Video frame budget exceeded (4 images per turn)')
  const count = Math.min(requested, Math.max(1, Math.floor((end - start) * fps)))
  return Array.from({ length: count }, (_, i) => start + (end - start) * i / count)
}

/** Fixed demuxer on a private snapshot. No user paths, protocol autodetection, external tracks or metadata in output. */
export async function readLocalMedia(input: MediaInput, path: string, available = MEDIA_FRAMES, remaining = MEDIA_TURN_BYTES, signal?: AbortSignal, frameLimit = MEDIA_IMAGE_BYTES) {
  const video = input.kind === 'video', ext = extname(path).toLowerCase()
  const format = video ? (ext === '.mov' || ext === '.mp4' ? 'mov' : undefined) : IMAGE_FORMATS.get(ext)
  if (!format) throw new Error(video ? 'Expected a local .mov or .mp4 video' : 'Expected a local PNG, JPEG, WebP or GIF image')
  if (available < 1 || remaining < 1) throw new Error('Media turn budget reached (4 images or 512 KiB)')
  const ffmpeg = mediaExecutable('ffmpeg'), ffprobe = mediaExecutable('ffprobe'), bounded = boundedAbort(signal, 20_000)
  const dir = await mkdtemp(join(tmpdir(), 'xerxes-media-')), file = join(dir, 'input')
  try {
    const maxMiB = video ? 128 : 24
    const { header, size } = await new AnchoredWorkspaceFiles('/').snapshot(path.slice(1), file, maxMiB * 1024 * 1024, bounded).catch(error => {
      if (error instanceof OversizedObservationFile) throw new Error(`Media file too large (${maxMiB} MiB maximum)`)
      throw new Error(UNREADABLE)
    })
    if (video) {
      const atom = header.toString('latin1', 4, 8), brand = header.toString('latin1', 8, 12)
      if (atom !== 'ftyp' && !(ext === '.mov' && ['wide', 'moov', 'mdat', 'free'].includes(atom))) throw new Error(UNREADABLE)
      if (atom === 'ftyp' && /^(?:avif|avis|heic|heix|mif1|msf1)$/.test(brand)) throw new Error(UNREADABLE)
    } else if (sniffImageMediaType(header) !== 'image/' + format) throw new Error(UNREADABLE)
    const dimensions = imageSize(header)
    if (dimensions) checkSize(dimensions.width, dimensions.height)
    const demuxer = video ? 'mov' : format === 'gif' ? 'gif' : format + '_pipe'
    const source = ['-protocol_whitelist', 'file', '-threads', '1', '-max_pixels', String(MAX_PIXELS), '-f', demuxer,
      ...(video ? ['-enable_drefs', '0', '-use_absolute_path', '0'] : [])]
    const { width, height, duration, fps } = probeInfo(await run(ffprobe, [...source, '-select_streams', 'v:0',
      '-show_entries', 'stream=width,height,duration,avg_frame_rate,r_frame_rate:stream_disposition=attached_pic:format=duration', '-of', 'json', '-i', file], 8192, bounded), video)
    const times = video ? sampleTimes(input, duration, fps, available) : [undefined]
    const frames: MediaFrame[] = [], budget = Math.min(MEDIA_IMAGE_BYTES, frameLimit, Math.floor(remaining / times.length))
    for (const seconds of times) {
      let image: MediaImage | undefined
      // Spend JPEG quality before pixels, so small text in a screenshot stays readable.
      const full = video ? 1024 : MEDIA_EDGE
      for (const [edge, q] of [[full, 3], [full, 5], [full, 8], [960, 6], [640, 9], [384, 12]] as const) {
        const scale = `scale=w='min(iw,${edge})':h='min(ih,${edge})':force_original_aspect_ratio=decrease,setsar=1`
        // Composite stills on white. Dropping alpha would expose hidden RGB and lose dark-on-transparent artwork.
        // Drop frame side data last. The encoder would copy a color profile into an APP2 block, which the bounded JPEG check refuses.
        const filter = (video ? scale : scale + ',format=rgba,split=2[base][fg];[base]drawbox=color=white:t=fill:replace=1[bg];[bg][fg]overlay=format=rgb') + ',sidedata=mode=delete'
        const bytes = await run(ffmpeg, ['-nostdin', '-xerror', ...source, ...(seconds === undefined ? [] : ['-ss', String(seconds)]),
          '-i', file, '-map', '0:v:0', '-frames:v', '1', '-an', '-sn', '-dn', '-map_metadata', '-1',
          '-vf', filter,
          '-c:v', 'mjpeg', '-threads', '1', '-flags:v', '+bitexact', '-q:v', String(q), '-f', 'image2pipe', 'pipe:1'], 8 * 1024 * 1024, bounded)
        if (bytes.length <= budget) { image = mediaImage(bytes); break }
      }
      if (!image) throw new Error('Media too large for the remaining image byte budget (512 KiB per turn)')
      frames.push({ image, ...(seconds === undefined ? {} : { seconds }) })
    }
    return { frames, metadata: { width, height, size_bytes: size, ...(video ? { duration_seconds: duration, fps } : {}), untrusted: true } }
  } catch (error) {
    signal?.throwIfAborted()
    if (bounded.aborted) throw new Error('Media decoding timed out after 20 seconds')
    throw error
  } finally { await rm(dir, { recursive: true, force: true }) }
}
