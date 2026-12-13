// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ValidationError } from '../src/core/errors.js'
import { coerceImage, serializeImage } from '../src/core/multimodal.js'

const PNG = new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])

test('multimodal helpers preserve bytes and decode raw or data-url base64 image payloads', () => {
  const raw = Buffer.from(PNG).toString('base64'), fromBytes = coerceImage(PNG)
  expect(fromBytes).toEqual({ bytes: PNG, mediaType: 'image/png' }); expect(fromBytes.bytes).not.toBe(PNG)
  expect(coerceImage(raw)).toEqual({ bytes: PNG, mediaType: 'image/png' })
  expect(coerceImage('data:image/png;base64,' + raw)).toEqual({ bytes: PNG, mediaType: 'image/png' })
})

test('multimodal serialization honors bounded payloads and rejects invalid native image inputs', () => {
  const encoded = Buffer.from(PNG).toString('base64')
  expect(serializeImage(PNG, { maxImageB64Length: 4 })).toBe(encoded.slice(0, 4) + '...')
  expect(serializeImage(PNG, { addFormatPrefix: true })).toBe('data:image/png;base64,' + encoded)
  expect(() => coerceImage('not-valid-base64!!!')).toThrow(ValidationError)
  expect(() => coerceImage(PNG, 'image/tiff')).toThrow(ValidationError)
  expect(() => serializeImage(PNG, { maxImageB64Length: 0 })).toThrow(ValidationError)
})
