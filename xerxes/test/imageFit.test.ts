// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { encode as encodePng } from 'fast-png'

import { fitImage, fittedImageSize, imageSize, imageTokens, MAX_IMAGE_EDGE, MAX_IMAGE_TOKENS } from '../src/core/imageFit.js'

const png = (width: number, height: number, channels: 3 | 4 = 4, alpha = 255): string => {
  const data = new Uint8Array(width * height * channels)
  for (let i = 0; i < width * height; i += 1) {
    data[i * channels] = (i * 7) % 256; data[i * channels + 1] = (i * 13) % 256; data[i * channels + 2] = 200
    if (channels === 4) data[i * channels + 3] = alpha
  }
  return Buffer.from(encodePng({ width, height, data, channels, depth: 8 })).toString('base64')
}

test('an oversized screenshot is scaled to the edge Claude Code passes through, the same bytes every time', () => {
  const input = { mediaType: 'image/png', data: png(3600, 2338) }, first = fitImage(input)
  expect(first.mediaType).toBe('image/jpeg')
  expect(imageSize(Buffer.from(first.data, 'base64'))).toEqual({ width: MAX_IMAGE_EDGE, height: 1299, format: 'jpeg' })
  expect(fitImage({ mediaType: 'image/png', data: input.data.slice() }).data).toBe(first.data)
})

test("an image under the edge but over Claude Code's token budget is scaled to the size Claude Code would display", () => {
  expect(imageTokens(1940, 2000)).toBe(5040); expect(fittedImageSize(1940, 2000)).toEqual([1901, 1960])
  expect(imageTokens(1901, 1960)).toBeLessThanOrEqual(MAX_IMAGE_TOKENS)
  expect(fittedImageSize(1901, 1960)).toEqual([1901, 1960]); expect(fittedImageSize(1200, 800)).toEqual([1200, 800])
  const out = fitImage({ mediaType: 'image/png', data: png(1940, 2000, 3) })
  expect(imageSize(Buffer.from(out.data, 'base64'))).toEqual({ width: 1901, height: 1960, format: 'jpeg' })
})

test('an image that already fits is passed through untouched', () => {
  const input = { mediaType: 'image/png', data: png(800, 600) }
  expect(fitImage(input)).toBe(input)
})

test('transparency is flattened onto white, and an image this cannot read is left alone', () => {
  expect(fitImage({ mediaType: 'image/png', data: png(2400, 100, 4, 0) }).mediaType).toBe('image/jpeg')
  const garbage = { mediaType: 'image/png', data: Buffer.from('not an image at all').toString('base64') }
  expect(fitImage(garbage)).toBe(garbage)
})
