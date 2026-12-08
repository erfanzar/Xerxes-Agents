// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, test } from 'bun:test'
import { readPublicGitHubRepository } from '../src/daemon/superagentGitHub.js'
import {
  NO_CDP_BROWSER_ERROR,
  superagentBrowserAction,
  type BrowserManagerLike,
  type BrowserPageResult,
} from '../src/hub/supervisor/abilities/browserAbility.js'
import {
  decodeHtmlEntities,
  parseDuckDuckGoLiteHtml,
  stripHtmlToText,
  superagentWebFetch,
  superagentWebSearch,
} from '../src/hub/supervisor/abilities/webResearch.js'
import { REDACTED } from '../src/security/redact.js'
import type { WebFetch } from '../src/tools/webTools.js'

const publicDns = async () => ['93.184.216.34']

describe('superagentWebSearch', () => {
  test('uses Brave, Tavily, Serper, and Google CSE in priority order and redacts echoed keys', async () => {
    const seen: { url: string; method?: string; headers: Headers; body?: string }[] = []
    const fetcher: WebFetch = async (url, init) => {
      seen.push({
        url,
        ...(init.method === undefined ? {} : { method: init.method }),
        headers: new Headers(init.headers),
        ...(typeof init.body === 'string' ? { body: init.body } : {}),
      })
      if (url.startsWith('https://api.search.brave.com/')) {
        return Response.json({
          web: {
            results: [
              { title: 'Brave Result', url: 'https://example.com/brave', description: 'Echo brave-secret-key here' },
            ],
          },
        })
      }
      if (url === 'https://api.tavily.com/search') {
        return Response.json({
          results: [{ title: 'Tavily News', url: 'https://example.com/tavily', content: 'Breaking update' }],
        })
      }
      if (url.startsWith('https://google.serper.dev/')) {
        return Response.json({
          organic: [{ title: 'Serper Hit', link: 'https://example.com/serper', snippet: 'Organic snippet' }],
        })
      }
      if (url.startsWith('https://www.googleapis.com/customsearch/v1')) {
        return Response.json({
          items: [{ title: 'Google CSE Hit', link: 'https://example.com/cse', snippet: 'CSE snippet' }],
        })
      }
      return new Response('not found', { status: 404 })
    }

    const brave = await superagentWebSearch(
      { query: 'bun runtime', limit: 5 },
      { env: { BRAVE_API_KEY: 'brave-secret-key', TAVILY_API_KEY: 'ignored' }, fetcher, dnsLookup: publicDns },
    )
    expect(brave.engine).toBe('brave')
    expect(brave.untrusted).toBe(true)
    expect(brave.results).toEqual([
      { title: 'Brave Result', url: 'https://example.com/brave', snippet: `Echo ${REDACTED} here`, source: 'brave' },
    ])
    expect(JSON.stringify(brave)).not.toContain('brave-secret-key')
    expect(seen[0]?.headers.get('x-subscription-token')).toBe('brave-secret-key')

    const tavily = await superagentWebSearch(
      { query: 'ai news', topic: 'news', limit: 3 },
      { env: { TAVILY_API_KEY: 'tavily-key' }, fetcher, dnsLookup: publicDns },
    )
    expect(tavily.engine).toBe('tavily')
    expect(tavily.results[0]?.title).toBe('Tavily News')
    expect(seen[1]?.method).toBe('POST')
    expect(seen[1]?.body).toContain('"topic":"news"')

    const serper = await superagentWebSearch(
      { query: 'typescript 5', limit: 4 },
      { env: { SERPER_API_KEY: 'serper-key' }, fetcher, dnsLookup: publicDns },
    )
    expect(serper.engine).toBe('serper')
    expect(serper.results[0]?.url).toBe('https://example.com/serper')
    expect(seen[2]?.headers.get('x-api-key')).toBe('serper-key')

    const google = await superagentWebSearch(
      { query: 'xerxes docs', limit: 4 },
      { env: { GOOGLE_API_KEY: 'g-key', GOOGLE_CSE_ID: 'cx-123' }, fetcher, dnsLookup: publicDns },
    )
    expect(google.engine).toBe('google-cse')
    expect(google.results[0]?.url).toBe('https://example.com/cse')
  })

  test('parses DuckDuckGo Lite HTML and decodes uddg redirect URLs without API keys', async () => {
    const ddgHtml = `
      <table>
        <tr><td><a class="result-link" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fbun.sh%2Fdocs&amp;rut=abc">Bun &amp; Docs</a></td></tr>
        <tr><td class="result-snippet">Fast all-in-one JavaScript runtime &mdash; built in Zig.</td></tr>
        <tr><td><a href="https://example.org/guide" class="result-link">Guide</a></td></tr>
        <tr><td class="result-snippet">Clean guide &quot;alpha&quot;.</td></tr>
      </table>
    `
    expect(parseDuckDuckGoLiteHtml(ddgHtml, 5)).toEqual([
      {
        title: 'Bun & Docs',
        url: 'https://bun.sh/docs',
        snippet: 'Fast all-in-one JavaScript runtime — built in Zig.',
        source: 'duckduckgo',
      },
      {
        title: 'Guide',
        url: 'https://example.org/guide',
        snippet: 'Clean guide "alpha".',
        source: 'duckduckgo',
      },
    ])

    const result = await superagentWebSearch(
      { query: 'bun docs', topic: 'docs', limit: 5 },
      {
        env: {},
        dnsLookup: publicDns,
        fetcher: async url => {
          expect(url).toContain('https://lite.duckduckgo.com/lite/?q=bun%20docs')
          return new Response(ddgHtml, { status: 200, headers: { 'content-type': 'text/html' } })
        },
      },
    )
    expect(result.engine).toBe('duckduckgo-lite')
    expect(result.results).toHaveLength(2)
    expect(result.results[0]?.url).toBe('https://bun.sh/docs')
  })

  test('falls back automatically to Wikipedia + HN Algolia when DuckDuckGo Lite rate-limits', async () => {
    const result = await superagentWebSearch(
      { query: 'WebAssembly', topic: 'general', limit: 4 },
      {
        env: {},
        dnsLookup: publicDns,
        fetcher: async url => {
          if (url.startsWith('https://lite.duckduckgo.com/')) {
            return new Response('bot check', { status: 202 })
          }
          if (url.startsWith('https://en.wikipedia.org/w/api.php')) {
            return Response.json({
              query: {
                search: [{ title: 'WebAssembly', snippet: '<span class="searchmatch">WebAssembly</span> portable binary format' }],
              },
            })
          }
          if (url.startsWith('https://hn.algolia.com/api/v1/search')) {
            return Response.json({
              hits: [
                {
                  objectID: '12345',
                  title: 'Show HN: Wasm Engine',
                  url: 'https://wasm.example.dev',
                  points: 250,
                  num_comments: 42,
                  author: 'dev',
                },
              ],
            })
          }
          return new Response('', { status: 404 })
        },
      },
    )
    expect(result.engine).toBe('wikipedia+hackernews')
    expect(result.untrusted).toBe(true)
    expect(result.results).toEqual([
      {
        title: 'WebAssembly',
        url: 'https://en.wikipedia.org/wiki/WebAssembly',
        snippet: 'WebAssembly portable binary format',
        source: 'wikipedia',
      },
      {
        title: 'Show HN: Wasm Engine',
        url: 'https://wasm.example.dev/',
        snippet: '250 pts · 42 comments · by dev',
        source: 'hackernews',
      },
    ])
  })

  test('supports zero-config github and news topics and rejects invalid inputs', async () => {
    const gh = await superagentWebSearch(
      { query: 'EasyDeL', topic: 'github', limit: 3 },
      {
        env: {},
        dnsLookup: publicDns,
        fetcher: async url => {
          if (url.includes('/search/repositories')) {
            return Response.json({
              items: [
                {
                  full_name: 'erfanzar/EasyDeL',
                  html_url: 'https://github.com/erfanzar/EasyDeL',
                  description: 'JAX/Flax LLM framework',
                  stargazers_count: 1500,
                  language: 'Python',
                },
              ],
            })
          }
          return Response.json({ items: [] })
        },
      },
    )
    expect(gh.engine).toBe('github')
    expect(gh.results[0]).toMatchObject({
      title: 'erfanzar/EasyDeL',
      url: 'https://github.com/erfanzar/EasyDeL',
      source: 'github',
    })

    const news = await superagentWebSearch(
      { query: 'bun release', topic: 'news', limit: 2 },
      {
        env: {},
        dnsLookup: publicDns,
        fetcher: async () => Response.json({
          hits: [{ objectID: '999', title: 'Bun 1.3 released', points: 400, num_comments: 120, author: 'jarred' }],
        }),
      },
    )
    expect(news.engine).toBe('hackernews')
    expect(news.results[0]?.url).toBe('https://news.ycombinator.com/item?id=999')

    await expect(superagentWebSearch({ query: '   ' }, { env: {} })).rejects.toThrow()
    await expect(superagentWebSearch({ query: 'ok', limit: 0 }, { env: {} })).rejects.toThrow()
    await expect(superagentWebSearch({ query: 'ok', limit: 20 }, { env: {} })).rejects.toThrow()
  })
})

describe('superagentWebFetch', () => {
  test('strips HTML scripts/styles, decodes entities, extracts title, redacts secrets, and bounds output', async () => {
    expect(decodeHtmlEntities('A &amp; B &lt;C&gt; &#39;ok&#x21;')).toBe("A & B <C> 'ok!")
    const html = `<!doctype html>
      <html>
        <head>
          <title>Xerxes &amp; Docs</title>
          <style>body { color: red; }</style>
          <script>const stolen = "hidden";</script>
        </head>
        <body>
          <!-- comment -->
          <h1>Welcome</h1>
          <p>Read the &quot;guide&quot; safely. Token sk-proj1234567890abcdefghij should redact.</p>
          <noscript>Enable JS</noscript>
        </body>
      </html>`
    expect(stripHtmlToText(html).title).toBe('Xerxes & Docs')

    const fetched = await superagentWebFetch(
      { url: 'https://docs.example.com/intro', max_bytes: 2048 },
      {
        dnsLookup: publicDns,
        fetcher: async () => new Response(html, { status: 200, headers: { 'content-type': 'text/html; charset=utf-8' } }),
      },
    )
    expect(fetched).toMatchObject({
      url: 'https://docs.example.com/intro',
      final_url: 'https://docs.example.com/intro',
      status: 200,
      title: 'Xerxes & Docs',
      truncated: false,
      untrusted: true,
    })
    expect(fetched.text).toContain('Welcome')
    expect(fetched.text).toContain('Read the "guide" safely.')
    expect(fetched.text).not.toContain('const stolen')
    expect(fetched.text).not.toContain('color: red')
    expect(fetched.text).not.toContain('Enable JS')
    expect(fetched.text).not.toContain('sk-proj1234567890abcdefghij')

    // Pretty JSON formatting and byte capping
    const bigJson = JSON.stringify({ items: Array.from({ length: 200 }, (_, i) => `item-${i}-${'x'.repeat(30)}`) })
    const jsonRes = await superagentWebFetch(
      { url: 'https://api.example.com/data', max_bytes: 512 },
      {
        dnsLookup: publicDns,
        fetcher: async () => new Response(bigJson, { status: 200, headers: { 'content-type': 'application/json' } }),
      },
    )
    expect(jsonRes.truncated).toBe(true)
    expect(Buffer.byteLength(jsonRes.text, 'utf8')).toBeLessThanOrEqual(512)
  })

  test('blocks SSRF targets (loopback, link-local, private DNS, non-http schemes, private redirect)', async () => {
    let calls = 0
    const fetcher: WebFetch = async () => {
      calls += 1
      return new Response('should never run')
    }
    for (const forbidden of [
      'http://127.0.0.1/secret',
      'http://localhost:8080/admin',
      'http://169.254.169.254/latest/meta-data/',
      'file:///etc/passwd',
      'javascript:alert(1)',
      'chrome://settings',
    ]) {
      await expect(superagentWebFetch({ url: forbidden }, { fetcher, dnsLookup: publicDns })).rejects.toThrow()
    }
    expect(calls).toBe(0)

    // Private DNS answer rejected before fetch
    await expect(
      superagentWebFetch({ url: 'https://rebind.example.com/' }, { fetcher, dnsLookup: async () => ['10.0.0.5'] }),
    ).rejects.toThrow()
    expect(calls).toBe(0)

    // Redirect to loopback rejected
    await expect(
      superagentWebFetch(
        { url: 'https://public.example.com/start' },
        {
          dnsLookup: publicDns,
          fetcher: async () => new Response('', { status: 302, headers: { location: 'http://127.0.0.1/internal' } }),
        },
      ),
    ).rejects.toThrow()
  })
})

describe('readPublicGitHubRepository', () => {
  test('supports issues, prs, ci, releases, and base64-decoded readme with 32 KiB bounds and redaction', async () => {
    const readmeSource = `# EasyDeL\n\nFast JAX training with token secret-gh-tok-999.\n${'details '.repeat(6000)}`
    const fetcher: WebFetch = async url => {
      if (url.endsWith('/issues?state=all&per_page=15')) {
        return Response.json([{ number: 12, title: 'Open bug', state: 'open', body: 'Details' }])
      }
      if (url.endsWith('/pulls?state=all&per_page=15')) {
        return Response.json([{ number: 34, title: 'Add TPU support', state: 'open', body: 'PR body', draft: false }])
      }
      if (url.endsWith('/actions/runs?per_page=15')) {
        return Response.json({ workflow_runs: [{ id: 88, name: 'CI', status: 'completed', conclusion: 'success' }] })
      }
      if (url.endsWith('/releases?per_page=15')) {
        return Response.json([
          {
            id: 501,
            tag_name: 'v0.1.0',
            name: 'Release 0.1.0',
            draft: false,
            prerelease: false,
            published_at: '2026-01-01T00:00:00Z',
            body: 'Changelog with secret-gh-tok-999',
          },
        ])
      }
      if (url.endsWith('/readme')) {
        return Response.json({
          name: 'README.md',
          path: 'README.md',
          encoding: 'base64',
          content: Buffer.from(readmeSource, 'utf8').toString('base64'),
        })
      }
      return new Response('', { status: 404 })
    }

    const opts = { token: 'secret-gh-tok-999', fetcher, dnsLookup: publicDns }
    expect(await readPublicGitHubRepository({ repository: 'erfanzar/EasyDeL', view: 'issues' }, opts)).toMatchObject({
      repository: 'erfanzar/EasyDeL',
      view: 'issues',
      untrusted: true,
    })
    expect(await readPublicGitHubRepository({ repository: 'erfanzar/EasyDeL', view: 'prs' }, opts)).toMatchObject({
      view: 'prs',
      items: [{ number: 34, draft: false }],
    })
    expect(await readPublicGitHubRepository({ repository: 'erfanzar/EasyDeL', view: 'ci' }, opts)).toMatchObject({
      view: 'ci',
      items: [{ id: 88, conclusion: 'success' }],
    })

    const releases = await readPublicGitHubRepository({ repository: 'erfanzar/EasyDeL', view: 'releases' }, opts)
    expect(releases).toMatchObject({
      repository: 'erfanzar/EasyDeL',
      view: 'releases',
      untrusted: true,
      items: [
        {
          id: 501,
          tag_name: 'v0.1.0',
          name: 'Release 0.1.0',
          body: `Changelog with ${REDACTED}`,
          url: 'https://github.com/erfanzar/EasyDeL/releases/tag/v0.1.0',
        },
      ],
    })
    expect(JSON.stringify(releases)).not.toContain('secret-gh-tok-999')

    const readme = await readPublicGitHubRepository({ repository: 'erfanzar/EasyDeL', view: 'readme' }, opts)
    expect(readme).toMatchObject({
      repository: 'erfanzar/EasyDeL',
      view: 'readme',
      name: 'README.md',
      path: 'README.md',
      truncated: true,
      url: 'https://github.com/erfanzar/EasyDeL/blob/HEAD/README.md',
      untrusted: true,
    })
    expect(String(readme.text)).toContain('# EasyDeL')
    expect(String(readme.text)).toContain(REDACTED)
    expect(JSON.stringify(readme)).not.toContain('secret-gh-tok-999')
    expect(Buffer.byteLength(JSON.stringify(readme), 'utf8')).toBeLessThanOrEqual(32 * 1024)

    await expect(readPublicGitHubRepository({ repository: '../bad', view: 'readme' }, opts)).rejects.toThrow()
    await expect(readPublicGitHubRepository({ repository: 'https://github.com/a/b', view: 'readme' }, opts)).rejects.toThrow()
  })

  test('accepts large (>128 KiB, up to 1 MiB) verbose GitHub JSON responses while keeping projected output <= 32 KiB', async () => {
    // 15 verbose GitHub issues totaling ~260 KiB raw JSON (well above the legacy 128 KiB limit)
    const verboseBody = 'A'.repeat(16_000)
    const payload = Array.from({ length: 15 }, (_, idx) => ({
      number: idx + 1,
      title: `Verbose issue ${idx + 1}`,
      state: 'open',
      body: verboseBody,
      extra_github_metadata: 'm'.repeat(1_200),
    }))
    const rawBytes = Buffer.byteLength(JSON.stringify(payload), 'utf8')
    expect(rawBytes).toBeGreaterThan(200 * 1024)

    const result = await readPublicGitHubRepository(
      { repository: 'erfanzar/EasyDeL', view: 'issues' },
      {
        dnsLookup: publicDns,
        fetcher: async url => {
          expect(url).toBe('https://api.github.com/repos/erfanzar/EasyDeL/issues?state=all&per_page=15')
          return Response.json(payload)
        },
      },
    )
    expect(result.repository).toBe('erfanzar/EasyDeL')
    expect(result.view).toBe('issues')
    expect(result.untrusted).toBe(true)
    expect(Array.isArray(result.items)).toBe(true)
    expect((result.items as unknown[]).length).toBeGreaterThan(0)
    expect(Buffer.byteLength(JSON.stringify(result), 'utf8')).toBeLessThanOrEqual(32 * 1024)
  })
})

describe('superagentBrowserAction', () => {
  function createMockBrowserManager(): {
    manager: BrowserManagerLike
    connectedEndpoints: string[]
    closed: () => boolean
  } {
    let connected = false
    let endpoint: string | undefined
    let isClosed = false
    const connectedEndpoints: string[] = []
    let currentPage: BrowserPageResult = {
      refId: 'page_1',
      url: 'https://example.com/',
      title: 'Example Domain',
      contentPreview: 'Hello from Example Domain with sk-proj1234567890abcdefghij',
      links: [
        { id: 1, url: 'https://example.com/docs' },
        { id: 2, url: 'https://example.com/about' },
      ],
    }
    const pages = new Map<string, BrowserPageResult>()

    const manager: BrowserManagerLike = {
      connectionStatus: () => ({ connected, kind: connected ? 'cdp' : 'none', ...(endpoint === undefined ? {} : { endpoint }) }),
      connectCdp: async target => {
        connected = true
        endpoint = target
        connectedEndpoints.push(target)
        return { connected: true, kind: 'cdp', endpoint: target }
      },
      open: async options => {
        if (options.url) {
          currentPage = { ...currentPage, url: options.url, refId: options.refId ?? 'page_1' }
        }
        pages.set(currentPage.refId, currentPage)
        return currentPage
      },
      click: async (refId, options) => {
        const nextUrl = options.linkId === 1 ? 'https://example.com/docs' : currentPage.url
        currentPage = { ...currentPage, refId, url: nextUrl, title: 'Docs Page', contentPreview: 'Clicked target' }
        pages.set(refId, currentPage)
        return currentPage
      },
      snapshot: async refId => {
        const target = refId ?? currentPage.refId
        return pages.get(target) ?? currentPage
      },
      type: async (refId, options) => {
        currentPage = { ...currentPage, refId, contentPreview: `Typed: ${options.text}` }
        pages.set(refId, currentPage)
        return currentPage
      },
      scroll: async (refId, deltaY) => ({
        ...currentPage,
        refId,
        scrollY: Math.max(0, deltaY),
      }),
      listPages: () => [...pages.values()].map(p => ({ refId: p.refId, title: p.title, url: p.url })),
      close: async () => {
        connected = false
        isClosed = true
        pages.clear()
      },
    }
    return { manager, connectedEndpoints, closed: () => isClosed }
  }

  test('executes navigate, status, snapshot, links, click, type, scroll, and close with redaction and untrusted tag', async () => {
    const { manager, connectedEndpoints, closed } = createMockBrowserManager()
    const opts = {
      manager,
      env: { XERXES_BROWSER_CDP_URL: 'http://127.0.0.1:9222' },
      dnsLookup: publicDns,
    }

    const nav = await superagentBrowserAction({ action: 'navigate', url: 'https://example.com/' }, opts)
    expect(connectedEndpoints).toEqual(['http://127.0.0.1:9222'])
    expect(nav).toMatchObject({
      ok: true,
      available: true,
      action: 'navigate',
      ref_id: 'page_1',
      url: 'https://example.com/',
      untrusted: true,
    })
    expect(String(nav.text)).not.toContain('sk-proj1234567890abcdefghij')

    const status = await superagentBrowserAction({ action: 'status' }, opts)
    expect(status).toMatchObject({ ok: true, available: true, connected: true, kind: 'cdp', untrusted: true })

    const snap = await superagentBrowserAction({ action: 'snapshot', ref_id: 'page_1' }, opts)
    expect(snap).toMatchObject({ ok: true, action: 'snapshot', ref_id: 'page_1', untrusted: true })

    const links = await superagentBrowserAction({ action: 'links', ref_id: 'page_1' }, opts)
    expect(links).toMatchObject({
      ok: true,
      action: 'links',
      links: [
        { id: 1, url: 'https://example.com/docs' },
        { id: 2, url: 'https://example.com/about' },
      ],
      untrusted: true,
    })

    const clicked = await superagentBrowserAction({ action: 'click', ref_id: 'page_1', link_id: 1 }, opts)
    expect(clicked).toMatchObject({ ok: true, action: 'click', url: 'https://example.com/docs', untrusted: true })

    const typed = await superagentBrowserAction({ action: 'type', ref_id: 'page_1', selector: '#q', text: 'xerxes', submit: true }, opts)
    expect(typed).toMatchObject({ ok: true, action: 'type', text: 'Typed: xerxes', untrusted: true })

    const scrolled = await superagentBrowserAction({ action: 'scroll', ref_id: 'page_1', delta_y: 800 }, opts)
    expect(scrolled).toMatchObject({ ok: true, action: 'scroll', scroll_y: 800, untrusted: true })

    const closeRes = await superagentBrowserAction({ action: 'close' }, opts)
    expect(closeRes).toMatchObject({ ok: true, action: 'close', closed: true })
    expect(closed()).toBe(true)
  })

  test('returns truthful unavailable error when no CDP browser is attached and refuses non-public navigate URLs', async () => {
    const { manager } = createMockBrowserManager()
    const unreachable = await superagentBrowserAction(
      { action: 'status' },
      {
        manager,
        env: {},
        probeFetch: async () => { throw new Error('ECONNREFUSED') },
      },
    )
    expect(unreachable).toEqual({
      ok: false,
      available: false,
      error: NO_CDP_BROWSER_ERROR,
    })

    // Refuses dangerous schemes and private/loopback hosts BEFORE touching browser
    for (const forbidden of [
      'file:///etc/passwd',
      'chrome://extensions',
      'javascript:alert(1)',
      'http://127.0.0.1:9222/json',
      'http://169.254.169.254/latest/meta-data',
    ]) {
      await expect(
        superagentBrowserAction(
          { action: 'navigate', url: forbidden },
          { manager, env: { XERXES_BROWSER_CDP_URL: 'http://127.0.0.1:9222' }, dnsLookup: publicDns },
        ),
      ).rejects.toThrow()
    }
    expect(manager.connectionStatus().connected).toBe(false)
  })
})
