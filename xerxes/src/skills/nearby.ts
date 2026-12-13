// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { asRecord, stringValue } from '../core/parse.js'
import { requireSkillText, skillFetchJson, skillJsonArray, skillJsonObject, type SkillFetch, type SkillJsonObject } from './http.js'

export const OVERPASS_URLS = ['https://overpass-api.de/api/interpreter', 'https://overpass.kumi.systems/api/interpreter'] as const
export const NOMINATIM_URL = 'https://nominatim.openstreetmap.org/search'
export const NEARBY_USER_AGENT = 'Xerxes/1.0 (find-nearby skill)'

const DEG_TO_RAD = Math.PI / 180

export interface GeographicPoint { readonly lat: number; readonly lon: number }
export interface FindNearbyOptions { readonly limit?: number; readonly radius?: number; readonly signal?: AbortSignal; readonly types: readonly string[] }
export interface FindNearbyClientOptions { readonly fetchImplementation?: SkillFetch; readonly geocodeUrl?: string; readonly overpassUrls?: readonly string[] }
export interface NearbyPlace extends GeographicPoint {
  readonly address?: string; readonly cuisine?: string; readonly directionsUrl: string
  readonly distanceMeters: number; readonly hours?: string; readonly mapsUrl: string
  readonly name: string; readonly phone?: string; readonly type: string; readonly website?: string
}

export function haversineMeters(from: GeographicPoint, to: GeographicPoint): number {
  assertCoordinates(from, 'from'); assertCoordinates(to, 'to')
  const dLat = (to.lat - from.lat) * DEG_TO_RAD, dLon = (to.lon - from.lon) * DEG_TO_RAD
  const factor = Math.sin(dLat / 2) ** 2 + Math.cos(from.lat * DEG_TO_RAD) * Math.cos(to.lat * DEG_TO_RAD) * Math.sin(dLon / 2) ** 2
  return 6_371_000 * 2 * Math.atan2(Math.sqrt(factor), Math.sqrt(1 - factor))
}

export function overpassNearbyQuery(origin: GeographicPoint, types: readonly string[], radius = 1_500): string {
  assertCoordinates(origin, 'origin'); assertRadius(radius)
  const filters = normalizeTypes(types)
    .map(t => `nwr["amenity"="${t.replaceAll('\\', '\\\\').replaceAll('"', '\\"')}"](around:${radius},${origin.lat},${origin.lon});`)
    .join('')
  return `[out:json][timeout:15];(${filters});out center tags;`
}

export function formatNearbyPlaces(places: readonly NearbyPlace[], types: readonly string[], radius: number): string {
  if (!places.length) return `No ${normalizeTypes(types).join('/')} found within ${radius}m`
  const lines = [`Found ${places.length} places within ${radius}m:`, '']
  for (const [i, p] of places.entries()) {
    const dist = p.distanceMeters < 1_000 ? `${p.distanceMeters}m` : `${(p.distanceMeters / 1_000).toFixed(1)}km`
    lines.push(`  ${i + 1}. ${p.name} (${p.type}) — ${dist}`)
    if (p.cuisine) lines.push(`     Cuisine: ${p.cuisine}`)
    if (p.hours) lines.push(`     Hours: ${p.hours}`)
    if (p.address) lines.push(`     Address: ${p.address}`)
    lines.push(`     Map: ${p.mapsUrl}`, '')
  }
  return lines.join('\n').trimEnd()
}

export class FindNearbyClient {
  private readonly fetchImplementation: SkillFetch
  private readonly geocodeUrl: string
  private readonly overpassUrls: readonly string[]

  constructor(options: FindNearbyClientOptions = {}) {
    this.fetchImplementation = options.fetchImplementation ?? fetch
    this.geocodeUrl = requireSkillText(options.geocodeUrl ?? NOMINATIM_URL, 'geocodeUrl')
    this.overpassUrls = options.overpassUrls ?? OVERPASS_URLS
    if (!this.overpassUrls.length) throw new TypeError('overpassUrls must contain at least one endpoint')
  }

  async geocode(query: string, signal?: AbortSignal): Promise<GeographicPoint> {
    const url = new URL(this.geocodeUrl)
    url.searchParams.set('q', requireSkillText(query, 'query'))
    url.searchParams.set('format', 'json'); url.searchParams.set('limit', '1')
    const entries = skillJsonArray(
      await skillFetchJson(this.fetchImplementation, url, {
        headers: { Accept: 'application/json', 'User-Agent': NEARBY_USER_AGENT }, ...(signal === undefined ? {} : { signal }),
      }),
      'Nominatim geocode response',
    )
    if (entries[0] === undefined) throw new Error(`Could not geocode '${query}'. Try a more specific address.`)
    const result = skillJsonObject(entries[0], 'Nominatim geocode result')
    const point = { lat: coordinate(result.lat, 'Nominatim latitude'), lon: coordinate(result.lon, 'Nominatim longitude') }
    assertCoordinates(point, 'Nominatim result')
    return point
  }

  async findNearby(origin: GeographicPoint, options: FindNearbyOptions): Promise<readonly NearbyPlace[]> {
    assertCoordinates(origin, 'origin')
    const radius = options.radius ?? 1_500, limit = options.limit ?? 15
    assertRadius(radius)
    if (!Number.isSafeInteger(limit) || limit < 0) throw new RangeError('limit must be a non-negative safe integer')
    const init: RequestInit = {
      method: 'POST', body: `data=${encodeURIComponent(overpassNearbyQuery(origin, options.types, radius))}`,
      headers: { Accept: 'application/json', 'Content-Type': 'application/x-www-form-urlencoded', 'User-Agent': NEARBY_USER_AGENT },
      ...(options.signal === undefined ? {} : { signal: options.signal }),
    }
    for (const endpoint of this.overpassUrls) {
      try {
        const data = await skillFetchJson(this.fetchImplementation, endpoint, init)
        return extractNearbyPlaces(origin, skillJsonObject(data, 'Overpass response')).sort((a, b) => a.distanceMeters - b.distanceMeters).slice(0, limit)
      } catch (error) { if (options.signal?.aborted) throw error }
    }
    return []
  }
}

function extractNearbyPlaces(origin: GeographicPoint, response: SkillJsonObject): NearbyPlace[] {
  const places: NearbyPlace[] = []
  for (const [i, element] of skillJsonArray(response.elements ?? [], 'Overpass elements').entries()) {
    const item = skillJsonObject(element, `Overpass element ${i}`), tags = asRecord(item.tags), name = stringValue(tags?.name)
    if (!name) continue
    const center = asRecord(item.center)
    const lat = optionalCoordinate(item.lat) ?? optionalCoordinate(center?.lat)
    const lon = optionalCoordinate(item.lon) ?? optionalCoordinate(center?.lon)
    if (lat === undefined || lon === undefined) continue
    const cuisine = stringValue(tags?.cuisine), hours = stringValue(tags?.opening_hours), phone = stringValue(tags?.phone), website = stringValue(tags?.website)
    const address = tags && stringValue(tags['addr:street'])
      ? [stringValue(tags['addr:housenumber']), stringValue(tags['addr:street']), stringValue(tags['addr:city'])].filter(Boolean).join(' ') : undefined
    places.push({
      ...(address ? { address } : {}), ...(cuisine ? { cuisine } : {}), ...(hours ? { hours } : {}), ...(phone ? { phone } : {}), ...(website ? { website } : {}),
      directionsUrl: `https://www.google.com/maps/dir/?api=1&origin=${origin.lat},${origin.lon}&destination=${lat},${lon}`,
      distanceMeters: Math.round(haversineMeters(origin, { lat, lon })), lat, lon,
      mapsUrl: `https://www.google.com/maps/search/?api=1&query=${lat},${lon}`, name, type: stringValue(tags?.amenity),
    })
  }
  return places
}

function normalizeTypes(types: readonly string[]): readonly string[] {
  const normalized = types.map(type => requireSkillText(type, 'amenity type'))
  if (!normalized.length) throw new TypeError('types must contain at least one amenity type')
  return normalized
}

function assertCoordinates(point: GeographicPoint, name: string): void {
  if (!Number.isFinite(point.lat) || point.lat < -90 || point.lat > 90) throw new RangeError(`${name}.lat must be between -90 and 90`)
  if (!Number.isFinite(point.lon) || point.lon < -180 || point.lon > 180) throw new RangeError(`${name}.lon must be between -180 and 180`)
}

const assertRadius = (r: number): void => { if (!Number.isSafeInteger(r) || r <= 0) throw new RangeError('radius must be a positive safe integer') }
const optionalCoordinate = (v: unknown): number | undefined =>
  typeof v !== 'number' && (typeof v !== 'string' || !v.trim()) ? undefined : Number.isFinite(Number(v)) ? Number(v) : undefined
const coordinate = (value: unknown, name: string): number => {
  const parsed = optionalCoordinate(value); if (parsed === undefined) throw new TypeError(`${name} must be numeric`); return parsed
}
