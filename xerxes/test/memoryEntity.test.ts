// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { MemoryItem } from '../src/memory/base.js'
import { EntityMemory } from '../src/memory/entityMemory.js'
import { ShortTermMemory } from '../src/memory/shortTermMemory.js'
import { SimpleStorage } from '../src/memory/storage.js'

class RejectingStorage extends SimpleStorage {
  rejectDeletes = false
  rejectSaves = false
  override delete(key: string) { return this.rejectDeletes ? false : super.delete(key) }
  override save(key: string, data: unknown) { return this.rejectSaves ? false : super.save(key, data) }
}

test('entity memory extracts, tracks, and relates named entities', () => {
  const m = new EntityMemory()
  expect(m.extractEntities('John Smith visited New York with "SearchEngine".')).toEqual(expect.arrayContaining(['John Smith', 'New York', 'SearchEngine']))
  expect(m.extractEntities('The system remembers This only')).not.toContain('The')
  const item = m.save('Alice knows Bob')
  expect(item.memoryType).toBe('entity')
  expect(m.size).toBe(1)
  expect(m.entities.Alice?.frequency).toBe(1)
  expect(m.getEntityInfo('Alice').relationships).toEqual([{ relation: 'knows', target: 'Bob' }])
  expect(m.getEntityInfo('Bob').relationships).toEqual([{ relation: 'inverse_knows', target: 'Alice' }])
})

test('entity memory searches by entity overlap and traverses the relation graph', () => {
  const m = new EntityMemory()
  m.save('Alice knows Bob'); m.save('Bob knows Charlie'); m.save('Dana knows Erin')
  const res = m.search('Alice', 10, undefined, { entityFilter: ['Alice'] })
  expect(res).toHaveLength(1)
  expect(res[0]?.metadata.entities).toContain('Alice')
  expect(m.getRelatedEntities('Alice', 2)).toEqual(new Set(['Bob', 'Charlie']))
})

test('entity memory rebuilds records and relationships after update and deletion', () => {
  const storage = new SimpleStorage(), m = new EntityMemory({ storage }), item = m.save('Alice knows Bob')
  expect(m.update(item.memoryId, { content: 'Carol knows Dave' })).toBeTrue()
  expect(m.getRelatedEntities('Alice', 1)).toEqual(new Set())
  expect(m.entities.Alice).toBeUndefined()
  expect(m.entityMentions.Alice).toBeUndefined()
  expect(m.getRelatedEntities('Carol', 1)).toEqual(new Set(['Dave']))
  expect(m.entities.Carol?.frequency).toBe(1)

  expect(m.delete(item.memoryId)).toBe(1)
  expect(m.getRelatedEntities('Carol', 1)).toEqual(new Set())
  expect(m.entities.Carol).toBeUndefined()
  expect(m.entityMentions.Carol).toBeUndefined()
  expect(storage.exists(`entity_${item.memoryId}`)).toBeFalse()

  const restored = new EntityMemory({ storage })
  expect(restored.size).toBe(0)
  expect(Object.keys(restored.entities)).toEqual([])
  expect(restored.getRelatedEntities('Alice', 1)).toEqual(new Set())
})

test('entity memory capacity eviction rebuilds graph from retained items', () => {
  const m = new EntityMemory({ maxItems: 1 })
  m.save('Alice knows Bob'); m.save('Carol knows Dave')
  expect(m.entities.Alice).toBeUndefined()
  expect(m.entityMentions.Alice).toBeUndefined()
  expect(m.getRelatedEntities('Alice', 1)).toEqual(new Set())
  expect(m.getRelatedEntities('Carol', 1)).toEqual(new Set(['Dave']))
})

test('short-term and entity writes reject false persistence and roll back updates', () => {
  const shortStorage = new RejectingStorage(), short = new ShortTermMemory({ storage: shortStorage })
  shortStorage.rejectSaves = true
  expect(() => short.save('not durable')).toThrow('Failed to persist short-term memory')
  expect(short.size).toBe(0)
  shortStorage.rejectSaves = false
  const shortItem = short.save('durable')
  shortStorage.rejectSaves = true
  expect(() => short.update(shortItem.memoryId, { content: 'rejected' })).toThrow('Failed to persist short-term memory')
  expect(shortItem.content).toBe('durable')

  const entityStorage = new RejectingStorage(), entity = new EntityMemory({ storage: entityStorage })
  entityStorage.rejectSaves = true
  expect(() => entity.save('Alice knows Bob')).toThrow('Failed to persist entity memory')
  expect(entity.size).toBe(0)
  expect(Object.keys(entity.entities)).toEqual([])
  entityStorage.rejectSaves = false
  const entityItem = entity.save('Alice knows Bob')
  entityStorage.rejectSaves = true
  expect(() => entity.update(entityItem.memoryId, { content: 'Carol knows Dave' })).toThrow('Failed to persist entity memory')
  expect(entityItem.content).toBe('Alice knows Bob')
  expect(entity.getRelatedEntities('Alice', 1)).toEqual(new Set(['Bob']))
  expect(entity.entities.Carol).toBeUndefined()
  expect(() => entity.delete(entityItem.memoryId)).toThrow('Failed to persist entity memory snapshots')
  expect(entity.size).toBe(1)
  expect(entity.getRelatedEntities('Alice', 1)).toEqual(new Set(['Bob']))

  const boundedStorage = new RejectingStorage(), bounded = new EntityMemory({ storage: boundedStorage, maxItems: 1 })
  const retained = bounded.save('Alice knows Bob')
  boundedStorage.rejectSaves = true
  expect(() => bounded.save('Carol knows Dave')).toThrow('Failed to persist entity memory')
  expect(bounded.retrieve(retained.memoryId)).toBe(retained)
  expect(bounded.getRelatedEntities('Alice', 1)).toEqual(new Set(['Bob']))
  expect(bounded.entities.Carol).toBeUndefined()
})

test('entity delete and clear false returns leave live and durable records intact', () => {
  const ds = new RejectingStorage(), deleting = new EntityMemory({ storage: ds }), deleted = deleting.save('Alice knows Bob')
  ds.rejectDeletes = true
  expect(() => deleting.delete(deleted.memoryId)).toThrow('Failed to delete entity memory')
  expect(deleting.retrieve(deleted.memoryId)).toBe(deleted)
  expect(deleting.getRelatedEntities('Alice', 1)).toEqual(new Set(['Bob']))

  const cs = new RejectingStorage(), clearing = new EntityMemory({ storage: cs })
  const first = clearing.save('Alice knows Bob'), second = clearing.save('Carol knows Dave')
  cs.rejectDeletes = true
  expect(() => clearing.clear()).toThrow('Failed to clear entity memory')
  expect(clearing.retrieve(first.memoryId)).toBe(first)
  expect(clearing.retrieve(second.memoryId)).toBe(second)
  expect(clearing.getRelatedEntities('Alice', 1)).toEqual(new Set(['Bob']))
})

test('entity memory enforces maxItems and caps per-entity contexts', () => {
  const m = new EntityMemory({ maxItems: 3 })
  for (let i = 0; i < 5; i++) m.save(`Alice mention ${i}`, {}, { entities: ['Alice'] })
  expect(m.size).toBe(3)
  const retained = m.retrieve(undefined, undefined, 10)
  expect(Array.isArray(retained) ? retained.map(i => i.content) : []).toEqual(['Alice mention 2', 'Alice mention 3', 'Alice mention 4'])
  expect(m.entities.Alice?.frequency).toBe(3)
  for (let i = 0; i < 30; i++) m.save(`Alice context ${i}`, {}, { entities: ['Alice'] })
  expect(m.entities.Alice?.frequency).toBe(3)
  expect(m.entities.Alice?.contexts.length).toBeLessThanOrEqual(20)
})

test('entity memory hydrates records and graph snapshots back from storage', () => {
  const storage = new SimpleStorage(), first = new EntityMemory({ storage })
  first.save('Alice knows Bob')
  const item = first.save('Bob created Widget', {}, { entities: ['Bob', 'Widget'] })
  const restored = new EntityMemory({ storage })
  expect(restored.size).toBe(2)
  expect(restored.retrieve(item.memoryId)).toBeDefined()
  expect(restored.entities.Alice?.frequency).toBe(1)
  expect(restored.entities.Alice?.firstSeen).toBeInstanceOf(Date)
  expect(restored.getRelatedEntities('Alice', 1)).toEqual(new Set(['Bob', 'Widget']))
  expect(restored.entityMentions.Bob).toHaveLength(2)
})

test('entity memory prunes evicted overflow rows from storage on save and hydration', () => {
  const storage = new SimpleStorage(), bounded = new EntityMemory({ maxItems: 3, storage }), saved: Array<{ memoryId: string }> = []
  for (let i = 0; i < 5; i++) saved.push(bounded.save(`Alice mention ${i}`, {}, { entities: ['Alice'] }))
  expect(storage.listKeys().filter(k => k.startsWith('entity_')).sort()).toEqual(saved.slice(2).map(i => `entity_${i.memoryId}`).sort())

  const stuffed = new SimpleStorage()
  for (let i = 0; i < 6; i++) {
    const item = new MemoryItem({ content: `Row ${i}`, memoryType: 'entity', metadata: { entities: ['Alice'] }, timestamp: new Date(Date.UTC(2026, 0, 1, 0, i)) })
    stuffed.save(`entity_${item.memoryId}`, item.toRecord())
  }
  const reopened = new EntityMemory({ maxItems: 4, storage: stuffed })
  expect(reopened.size).toBe(4)
  expect(stuffed.listKeys().filter(k => k.startsWith('entity_'))).toHaveLength(4)
  const rows = reopened.retrieve(undefined, undefined, 10)
  expect(Array.isArray(rows) ? rows.map(i => i.content) : []).toEqual(['Row 2', 'Row 3', 'Row 4', 'Row 5'])
})
