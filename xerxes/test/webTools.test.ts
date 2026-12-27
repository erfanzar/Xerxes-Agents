// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import { ConfigurationError, ValidationError, XerxesTimeoutError } from '../src/core/errors.js'
import { DuckDuckGoInstantAnswerProvider, DuckDuckGoSearch, type DuckDuckGoSearchProvider } from '../src/tools/duckduckgoEngine.js'
import { GoogleCustomSearchClient, googleSearchFromEnv, googleSearchLimitations } from '../src/tools/googleSearch.js'
import { PublicWebClient, analyzeUrl, apiRequest, readRssFeed, scrapeWebPage, type WebFetch } from '../src/tools/webTools.js'
import { smallPdf } from './support/smallPdf.js'
import { waitUntil } from './support/tempWorkspace.js'

const PUBLIC_DNS = { dnsLookup: async () => ['93.184.216.34'] }
const client = (fetcher: WebFetch, opts: Partial<ConstructorParameters<typeof PublicWebClient>[0]> = {}) =>
  new PublicWebClient({ fetcher, urlSafety: PUBLIC_DNS, ...opts })

function slowTrickle(byteDelayMs = 15): { readonly stream: ReadableStream<Uint8Array>; readonly pullCount: () => number } {
  const encoder = new TextEncoder(); let pulls = 0
  const stream = new ReadableStream<Uint8Array>({
    async pull(controller) {
      pulls += 1; await Bun.sleep(byteDelayMs)
      try { controller.enqueue(encoder.encode('x')) } catch { /* cancelled */ }
    },
  })
  return { stream, pullCount: () => pulls }
}

test('PublicWebClient blocks literal private targets and rechecks public redirects', async () => {
  const calls: string[] = []
  const redirecting = client(async url => {
    calls.push(url)
    return url.endsWith('/start') ? new Response(null, { headers: { location: '/end' }, status: 302 }) : new Response('ok', { status: 200 })
  })
  expect((await redirecting.fetch('https://example.com/start')).url).toBe('https://example.com/end')
  expect(calls).toEqual(['https://example.com/start', 'https://example.com/end'])

  let privateFetches = 0
  await expect(client(async () => { privateFetches += 1; return new Response('unexpected') }).fetch('http://127.0.0.1:8080/private')).rejects.toBeInstanceOf(ValidationError)
  expect(privateFetches).toBe(0)
  await expect(client(async () => new Response(null, { headers: { location: 'http://127.0.0.1/admin' }, status: 302 })).fetch('https://example.com/start')).rejects.toBeInstanceOf(ValidationError)
})

test('PublicWebClient blocks hosts resolving to private addresses, including on redirect hops', async () => {
  let fetches = 0
  const blocked = client(async () => { fetches += 1; return new Response('unexpected') }, {
    urlSafety: { dnsLookup: async h => h === 'internal.example' ? ['192.168.1.10'] : ['93.184.216.34'] },
  })
  await expect(blocked.fetch('https://internal.example/data')).rejects.toBeInstanceOf(ValidationError)
  expect(fetches).toBe(0)

  const requested: string[] = []
  const redirecting = client(async url => { requested.push(url); return new Response(null, { headers: { location: 'https://internal.example/data' }, status: 302 }) }, {
    urlSafety: { dnsLookup: async h => h === 'internal.example' ? ['10.1.2.3'] : ['93.184.216.34'] },
  })
  await expect(redirecting.fetch('https://example.com/start')).rejects.toBeInstanceOf(ValidationError)
  expect(requested).toEqual(['https://example.com/start'])
  await expect(client(async () => new Response('ok', { status: 200 })).fetch('https://example.com/start')).resolves.toMatchObject({ url: 'https://example.com/start' })
})

test('web scraper extracts static HTML without browser automation', async () => {
  const html = '<html><head><title>Xerxes &amp; Bun</title><meta name="description" content="Runtime"></head><body><article class="lead">Hello <strong>world</strong><a href="/guide">Guide</a></article><img src="/logo.png" alt="Xerxes"></body></html>'
  const page = await scrapeWebPage({ extractImages: true, extractLinks: true, selector: 'article.lead', url: 'https://docs.example.com/page' }, client(async () => new Response(html, { status: 200 })))
  expect(page.title).toBe('Xerxes & Bun'); expect(page.meta.description).toBe('Runtime')
  expect(page.selectedContent).toEqual(['Hello worldGuide'])
  expect(page.links).toEqual([{ text: 'Guide', url: 'https://docs.example.com/guide' }])
  expect(page.images).toEqual([{ alt: 'Xerxes', src: 'https://docs.example.com/logo.png' }])
})

test.skipIf(process.platform !== 'darwin')('a PDF on the web is read as its words, not its bytes', async () => {
  const pdf = smallPdf('Rent notice: 45 days')
  const page = await scrapeWebPage({ url: 'https://example.com/docs/Rent%20law.pdf' }, client(async () => new Response(pdf, { headers: { 'content-type': 'application/pdf' } })))
  expect(page).toMatchObject({ title: 'Rent law.pdf', statusCode: 200 })
  expect(page.content).toContain('Rent notice: 45 days')
  expect(page.content).not.toContain('endobj')
  // An address that ends in .pdf can still be a web page.
  expect((await scrapeWebPage({ url: 'https://example.com/a.pdf' }, client(async () => new Response('<p>Sign in</p>', { headers: { 'content-type': 'text/html' } })))).content).toBe('Sign in')
}, 20_000)

test('API client serializes JSON, preserves safe query parameters, and redacts cookie headers', async () => {
  let reqUrl = ''; let reqInit: RequestInit | undefined
  const api = await apiRequest({
    headers: { authorization: 'Bearer configured-token' }, jsonData: { enabled: true }, method: 'POST',
    params: { active: true, page: 2, remove_me: null }, url: 'https://api.example.com/v1/items?existing=yes&remove_me=present',
  }, client(async (url, init) => {
    reqUrl = url; reqInit = init
    return new Response(JSON.stringify({ data: [{ id: 'one' }] }), { headers: { 'content-type': 'application/json', 'set-cookie': 'secret=session' }, status: 201 })
  }))
  const parsed = new URL(reqUrl)
  expect(parsed.searchParams.get('active')).toBe('true'); expect(parsed.searchParams.get('page')).toBe('2'); expect(parsed.searchParams.has('remove_me')).toBeFalse()
  expect(reqInit?.body).toBe('{"enabled":true}'); expect(api.statusCode).toBe(201); expect(api.json).toEqual({ data: [{ id: 'one' }] }); expect(api.headers['set-cookie']).toBe('[REDACTED]')
  await expect(apiRequest({ headers: { Host: 'internal.example' }, url: 'https://api.example.com/v1/items' }, client(async () => new Response('unused')))).rejects.toBeInstanceOf(ValidationError)
})

test('RSS and Atom feeds are parsed without external XML entities or feed parser dependencies', async () => {
  const rss = '<?xml version="1.0"?><rss><channel><title>Runtime feed</title><description>Updates</description><link>https://example.com/feed</link><item><title>First</title><link>https://example.com/one</link><description><![CDATA[<p>First update</p>]]></description><category>release</category></item></channel></rss>'
  const feed = await readRssFeed({ feedUrl: 'https://example.com/rss' }, client(async () => new Response(rss, { status: 200 })))
  expect(feed).toMatchObject({ description: 'Updates', link: 'https://example.com/feed', title: 'Runtime feed' })
  expect(feed.items).toEqual([{ author: '', content: 'First update', link: 'https://example.com/one', published: '', tags: ['release'], title: 'First' }])

  const atom = '<feed xmlns="http://www.w3.org/2005/Atom"><title>Atom feed</title><link href="https://example.com/atom"/><entry><title>Atom entry</title><link href="https://example.com/atom/one"/><updated>2026-07-13T00:00:00Z</updated><summary>Atom summary</summary></entry></feed>'
  const atomFeed = await readRssFeed({ feedUrl: 'https://example.com/atom' }, client(async () => new Response(atom, { status: 200 })))
  expect(atomFeed.title).toBe('Atom feed')
  expect(atomFeed.items[0]).toMatchObject({ content: 'Atom summary', link: 'https://example.com/atom/one', title: 'Atom entry' })
})

test('URL analysis performs optional public availability and metadata checks only', async () => {
  const methods: string[] = []
  const analysis = await analyzeUrl({ checkAvailability: true, extractMetadata: true, url: 'https://example.com/docs;version?tab=api#top' }, client(async (_u, init) => {
    methods.push(init.method ?? 'GET')
    return init.method === 'HEAD' ? new Response(null, { status: 200 }) : new Response('<title>Docs</title><meta property="og:type" content="article">', { status: 200 })
  }))
  expect(analysis).toMatchObject({ domain: 'example.com', domainName: 'example.com', isAvailable: true, isFetchable: true, params: 'version', path: '/docs', query: 'tab=api', title: 'Docs', tld: 'com' })
  expect(analysis.openGraph).toEqual({ 'og:type': 'article' }); expect(methods).toEqual(['HEAD', 'GET'])

  let privateCalls = 0
  const priv = await analyzeUrl({ checkAvailability: true, url: 'http://192.168.1.5/admin' }, client(async () => { privateCalls += 1; return new Response('unexpected') }))
  expect(priv.isValid).toBeTrue(); expect(priv.isFetchable).toBeFalse(); expect(privateCalls).toBe(0)
})

test('GoogleSearch is configured from host env only when both variables are set', () => {
  expect(googleSearchFromEnv({})).toBeUndefined()
  expect(googleSearchFromEnv({ GOOGLE_CSE_API_KEY: 'key' })).toBeUndefined()
  expect(googleSearchFromEnv({ GOOGLE_CSE_ID: 'engine' })).toBeUndefined()
  expect(googleSearchFromEnv({ GOOGLE_CSE_API_KEY: '  ', GOOGLE_CSE_ID: 'engine' })).toBeUndefined()
  expect(googleSearchFromEnv({ GOOGLE_CSE_API_KEY: 'key', GOOGLE_CSE_ID: 'engine' })).toBeInstanceOf(GoogleCustomSearchClient)
})

test('Google Custom Search uses explicit credentials and has no scraping fallback', async () => {
  expect(() => new GoogleCustomSearchClient({ apiKey: '', searchEngineId: 'engine' })).toThrow(ConfigurationError)
  let reqUrl = ''
  const search = new GoogleCustomSearchClient({
    apiKey: 'google-api-key', searchEngineId: 'search-engine-id',
    webClient: client(async url => { reqUrl = url; return Response.json({ items: [{ displayLink: 'github.com', link: 'https://github.com/erfanzar/Xerxes', snippet: 'Agent runtime', title: 'Xerxes' }], searchInformation: { totalResults: '1' } }) }),
  })
  const result = await search.search({ nResults: 99, query: 'xerxes', site: 'github.com', timeRange: 'm6' })
  const ep = new URL(reqUrl)
  expect(ep.searchParams.get('key')).toBe('google-api-key'); expect(ep.searchParams.get('cx')).toBe('search-engine-id')
  expect(ep.searchParams.get('num')).toBe('10'); expect(ep.searchParams.get('q')).toBe('site:github.com xerxes')
  expect(result).toMatchObject({ count: 1, engine: 'google_api', results: [{ title: 'Xerxes', url: 'https://github.com/erfanzar/Xerxes' }] })
  expect(JSON.stringify(result)).not.toContain('google-api-key')
  expect(googleSearchLimitations()).toContain('Anonymous Google HTML scraping is deliberately not implemented.')
})

test('DuckDuckGo facade filters a host-provided provider and keeps Instant Answer limitations explicit', async () => {
  let providerReq = ''
  const provider: DuckDuckGoSearchProvider = {
    search: async req => { providerReq = req.query; return [{ snippet: 'runtime guide', title: 'Xerxes guide', url: 'https://docs.example.com/guide' }, { snippet: 'runtime guide', title: 'Other', url: 'https://outside.example.net/guide' }] },
  }
  const filtered = await new DuckDuckGoSearch(provider).search({ allowedDomains: ['example.com'], fileType: 'pdf', nResults: 5, query: 'xerxes', titleLengthLimit: 8 })
  expect(providerReq).toContain('filetype:pdf'); expect(providerReq).toContain('site:example.com')
  expect(filtered.results).toEqual([{ snippet: 'runtime guide', title: 'Xerxes g', url: 'https://docs.example.com/guide' }])
  expect(filtered.metadata.totalResults).toBe(1)

  const instant = new DuckDuckGoSearch(new DuckDuckGoInstantAnswerProvider({
    webClient: client(async () => Response.json({ AbstractSource: 'Wikipedia', AbstractText: 'A framework', AbstractURL: 'https://example.com/xerxes', Heading: 'Xerxes', RelatedTopics: [{ FirstURL: 'https://example.com/topic', Text: 'Related topic' }] })),
  }))
  expect((await instant.search({ query: 'xerxes' })).results.map(r => r.url)).toEqual(['https://example.com/xerxes', 'https://example.com/topic'])
  await expect(instant.search({ query: 'xerxes', searchType: 'news' })).rejects.toBeInstanceOf(ConfigurationError)
})

test('a response body that trickles forever is cut off by the deadline instead of stalling the call', async () => {
  const trickle = slowTrickle(15)
  const slow = client(async () => new Response(trickle.stream, { status: 200 }), { timeoutMs: 120 })
  const fetched = await slow.fetch('https://example.com/trickle')
  const t0 = Date.now()
  await expect(slow.text(fetched.response)).rejects.toBeInstanceOf(XerxesTimeoutError)
  expect(Date.now() - t0).toBeLessThan(10_000)
  expect(trickle.pullCount()).toBeLessThan(1_000)
})

test('an aborted caller signal cancels an in-flight response body promptly', async () => {
  const aborts = new AbortController()
  const fetched = await client(async () => new Response(slowTrickle(15).stream, { status: 200 })).fetch('https://example.com/trickle', {}, { signal: aborts.signal })
  const pending = client(async () => new Response(slowTrickle(15).stream, { status: 200 })).text(fetched.response, { signal: aborts.signal })
  setTimeout(() => aborts.abort(new Error('caller gave up')), 30)
  const t0 = Date.now()
  await expect(pending).rejects.toThrow('caller gave up')
  expect(Date.now() - t0).toBeLessThan(5_000)
})

test('a redirect hop body is cancelled instead of left pinned unread', async () => {
  let hopCancelled = false
  const hopStream = new ReadableStream<Uint8Array>({ cancel() { hopCancelled = true } })
  const redirecting = client(async url => url.endsWith('/hop') ? new Response(hopStream, { headers: { location: '/end' }, status: 302 }) : new Response('done', { status: 200 }))
  const fetched = await redirecting.fetch('https://example.com/hop')
  expect(fetched.url).toBe('https://example.com/end')
  expect(await redirecting.text(fetched.response)).toBe('done')
  await waitUntil(() => hopCancelled, 500, 2)
  expect(hopCancelled).toBe(true)
})

test('the byte cap still rejects oversized bodies rather than truncating them', async () => {
  const capped = client(async () => new Response('y'.repeat(2_000), { status: 200 }), { maxResponseBytes: 1_000 })
  await expect(capped.text((await capped.fetch('https://example.com/big')).response)).rejects.toThrow('response exceeds 1000 byte limit')
  const undeclared = client(async () => new Response(slowTrickle(1).stream, { headers: { 'content-type': 'text/plain' }, status: 200 }), { maxResponseBytes: 50 })
  await expect(undeclared.text((await undeclared.fetch('https://example.com/big-stream')).response)).rejects.toThrow('response exceeds 50 byte limit')
})

test('a body read under an explicit fresh budget times out on its own', async () => {
  const fresh = client(async () => new Response(slowTrickle(15).stream, { status: 200 }))
  const trickle = slowTrickle(15); const t0 = Date.now()
  await expect(fresh.text(new Response(trickle.stream, { status: 200 }), { timeoutMs: 100 })).rejects.toBeInstanceOf(XerxesTimeoutError)
  expect(Date.now() - t0).toBeLessThan(10_000)
  expect(trickle.pullCount()).toBeLessThan(1_000)
})
