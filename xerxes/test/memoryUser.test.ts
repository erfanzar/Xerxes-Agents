// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { SimpleStorage } from '../src/memory/storage.js'
import { UserMemory } from '../src/memory/userMemory.js'

test('user memory keeps contextual and entity memory isolated by user', () => {
  const m = new UserMemory(), alice = m.saveMemory('alice', 'Alice knows Bob')
  m.saveMemory('bob', 'Carol knows Dave')
  expect(alice.userId).toBe('alice')
  expect(m.searchUserMemory('alice', 'Alice')).toHaveLength(1)
  expect(m.searchUserMemory('bob', 'Alice', 10, { minRelevance: 0.1 })).toHaveLength(0)
  expect(m.userEntities.get('alice')?.entities.Alice).toBeDefined()
  expect(m.userEntities.get('bob')?.entities.Alice).toBeUndefined()
  const stats = m.getUserStatistics('alice')
  expect(stats.totalMemories).toBe(1)
  expect(stats.entitiesKnown).toBeGreaterThan(0)
  expect(m.getUserContext('alice')).toContain('Known entities: Alice, Bob')
})

test('user preferences have defaults, merge updates, and survive rehydration', () => {
  const storage = new SimpleStorage(), first = new UserMemory(storage)
  expect(first.getUserPreferences('unknown')).toMatchObject({ language: 'en', response_style: 'balanced' })
  first.updateUserPreferences('alice', { language: 'fr', verbosity: 'terse' })
  const restored = new UserMemory(storage)
  expect(restored.getUserPreferences('alice')).toMatchObject({ language: 'fr', verbosity: 'terse' })
  restored.saveMemory('alice', 'Alice knows Bob')
  restored.clearUserMemory('alice')
  expect(restored.userMemories.has('alice')).toBeFalse()
  expect(restored.userEntities.has('alice')).toBeFalse()
  expect(restored.getUserPreferences('alice')).toMatchObject({ language: 'en' })
})

test('per-user tiers over one shared backend stay isolated across instances', () => {
  const storage = new SimpleStorage(), first = new UserMemory(storage)
  first.saveMemory('alice', 'Alice prefers Bun', {}, { toLongTerm: true })
  first.saveMemory('bob', 'Bob prefers Node', {}, { toLongTerm: true })

  const restored = new UserMemory(storage)
  expect(restored.searchUserMemory('alice', 'prefers').map(i => i.content)).toEqual(['Alice prefers Bun'])
  expect(restored.searchUserMemory('bob', 'prefers').map(i => i.content)).toEqual(['Bob prefers Node'])
  expect(restored.userEntities.get('alice')?.entities.Alice).toBeDefined()
  expect(restored.userEntities.get('alice')?.entities.Bob).toBeUndefined()
  expect(restored.userEntities.get('bob')?.entities.Alice).toBeUndefined()

  restored.clearUserMemory('alice')
  const third = new UserMemory(storage)
  expect(third.searchUserMemory('alice', 'prefers')).toEqual([])
  expect(third.searchUserMemory('bob', 'prefers').map(i => i.content)).toEqual(['Bob prefers Node'])
})

test('per-user preference records survive concurrent writers across instances', () => {
  const storage = new SimpleStorage(), first = new UserMemory(storage), second = new UserMemory(storage)
  first.updateUserPreferences('alice', { language: 'fr' })
  second.updateUserPreferences('bob', { language: 'de' })
  const verifier = new UserMemory(storage)
  expect(verifier.getUserPreferences('alice').language).toBe('fr')
  expect(verifier.getUserPreferences('bob').language).toBe('de')
})

test('legacy preference blobs migrate to per-user keys and stop being authoritative', () => {
  const storage = new SimpleStorage()
  storage.save('_user_preferences', { carol: { language: 'es', verbosity: 'terse' } })
  expect(new UserMemory(storage).getUserPreferences('carol')).toMatchObject({ language: 'es', verbosity: 'terse' })
  expect(storage.listKeys('user_preferences').filter(k => /^user_[0-9a-f]{16}_user_preferences$/.test(k))).toHaveLength(1)
  storage.save('_user_preferences', { carol: { language: 'ru' } })
  expect(new UserMemory(storage).getUserPreferences('carol').language).toBe('es')
  storage.save('_user_preferences', { carol: { language: 'ru' }, dave: { language: 'it' } })
  expect(new UserMemory(storage).getUserPreferences('dave').language).toBe('it')
})

test('cleared users stay cleared across restart even with a retained legacy blob', () => {
  const storage = new SimpleStorage()
  storage.save('_user_preferences', { carol: { language: 'es', verbosity: 'terse' } })
  const first = new UserMemory(storage)
  expect(first.getUserPreferences('carol').language).toBe('es')
  first.clearUserMemory('carol')
  const second = new UserMemory(storage)
  expect(second.getUserPreferences('carol')).toMatchObject({ language: 'en', response_style: 'balanced' })
  expect(Object.keys(storage.load('_user_preferences') as Record<string, unknown>)).toEqual([])
})

test('clearing a user scrubs their not-yet-migrated legacy entry too', () => {
  const storage = new SimpleStorage(), m = new UserMemory(storage)
  m.updateUserPreferences('erin', { language: 'ja' })
  storage.save('_user_preferences', { erin: { language: 'de' }, frank: { language: 'pt' } })
  m.clearUserMemory('erin')
  const restored = new UserMemory(storage)
  expect(restored.getUserPreferences('erin').language).toBe('en')
  expect(restored.getUserPreferences('frank').language).toBe('pt')
})
