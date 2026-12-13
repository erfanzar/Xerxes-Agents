// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { websocketRequestAuthorized } from '../src/daemon/websocketGateway.js'

test('gateway-auth parity disables blank tokens and rejects non-bearer credentials', () => {
  const req = new Request('http://localhost/rpc')
  for (const tok of [undefined, '', '   ']) expect(websocketRequestAuthorized(req, tok)).toBeTrue()
  expect(websocketRequestAuthorized(new Request('http://localhost/rpc', { headers: { Authorization: 'Basic c2VjcmV0' } }), 'secret')).toBeFalse()
  expect(websocketRequestAuthorized(new Request('http://localhost/rpc', { headers: { Authorization: 'Bearer wrong' } }), 'secret')).toBeFalse()
})

test('gateway-auth parity finds an exact token among unrelated query parameters', () => {
  const expected = 'correct-token'
  expect(websocketRequestAuthorized(new Request(`http://localhost/rpc?foo=bar&token=${expected}&baz=qux`), expected)).toBeTrue()
  expect(websocketRequestAuthorized(new Request('http://localhost/rpc?foo=bar&token=wrong&baz=qux'), expected)).toBeFalse()
})
