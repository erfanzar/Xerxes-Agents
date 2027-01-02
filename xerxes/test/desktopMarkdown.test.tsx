// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'

import { Markdown, splitCarouselSlides } from '../src/desktop/renderer/markdown.js'
import { expectMarkupContainsAll } from './support/desktopHarness.js'

const render = (text: string): string => renderToStaticMarkup(createElement(Markdown, { text }))
const visible = (html: string): string => html.replace(/<[^>]+>/g, '')
const notContainsAll = (html: string, items: readonly string[]) => { for (const s of items) expect(html).not.toContain(s) }

test('agent markdown renders headings, lists, and emphasis', () => {
  expectMarkupContainsAll(render('# Plan\n\n- **first** thing\n- *second* thing\n\n1. ordered\n'), ['<h1>Plan</h1>', '<strong>first</strong>', '<em>second</em>', '<ul>', 'ordered'])
})

test('fenced code renders as a pre block, not styled like inline code', () => {
  const html = render('before\n\n```ts\nconst a = 1\nconst b = 2\n```\n\nafter')
  expectMarkupContainsAll(html, ['md__code', 'data-lang="ts"', '<pre class="md__code" data-lang="ts"><code>', 'before', 'after'])
  expect(visible(html)).toContain('const a = 1\nconst b = 2')
})

test('an unclosed fence from a streaming cut still renders as code', () => {
  const html = render('text\n```py\nprint(1)')
  expect(html).toContain('md__code')
  expect(visible(html)).toContain('print(1)')
})

test('inline code, links, and tables render without any raw HTML passing through', () => {
  expectMarkupContainsAll(render('use `bun test` and see [the docs](https://example.com)\n\n| tool | state |\n| --- | --- |\n| ls | done |\n'), ['<code>bun test</code>', 'md__link', 'href="https://example.com"', 'md__table', '<th>tool</th>', '<td>done</td>'])
})

test('bold links to temporary HTML previews accept destination padding and bracketed paths', () => {
  const path = '/private/tmp/eyvan-review.eDgmZ2/Eyvan.html'
  for (const destination of [path, ' ' + path + ' ', '<' + path + '>', path + ' "Review"']) {
    const html = render('**[Open the interactive redesign](' + destination + ')** — switch themes')
    expectMarkupContainsAll(html, ['<strong><a class="md__link md__link--file"', 'title="' + path + '"', '>Open the interactive redesign</a></strong>'])
    expect(visible(html)).toBe('Open the interactive redesign — switch themes')
  }
  expect(render('[Preview]( </tmp/my review.html> )')).toContain('title="/tmp/my review.html"')
  expect(render('[unsafe]( <javascript:alert(1)> )')).toContain('md__link--inert')
})

test('a <br> tag is a line break, never visible text, except inside code', () => {
  expect(render('One.\n\n<br>\n\nTwo.')).toContain('<p>One.</p><p>Two.</p>')
  for (const text of ['One.\n\n<br>', 'One.\n\n<br />\n<BR/>\n']) expect(render(text)).toBe('<div class="md"><p>One.</p></div>')
  expect(render('One\n<br>\nTwo')).toContain('<p>One<br/>Two</p>')
  expect(render('a<br>**b<BR />c**')).toContain('a<br/><strong>b<br/>c</strong>')
  expect(render('| a | b |\n| --- | --- |\n| x<br>y | z |')).toContain('<td>x<br/>y</td>')
  expect(render('use `<br>` here')).toContain('<code>&lt;br&gt;</code>')
  expect(render('```\n<br>\n```')).toContain('&lt;br')
  expect(render('<br onclick=alert(1)>')).toContain('&lt;br onclick')
  const streaming = renderToStaticMarkup(createElement(Markdown, { text: 'One.\n\n<br>', tail: createElement('i') }))
  expect(streaming).toContain('One.'); notContainsAll(streaming, ['&lt;br', '<br'])
})

test('link markup can never inject attributes or elements', () => {
  const html = render('[x](javascript:alert(1)) <img src=x onerror=alert(1)> **bold**')
  notContainsAll(html, ['href=', '<img'])
  expectMarkupContainsAll(html, ['md__link--inert', '&lt;img'])
})

test('blockquotes and horizontal rules fold into their own blocks', () => {
  expectMarkupContainsAll(render('> quoted line\n\ntext\n\n---\n\nmore'), ['<blockquote>', 'quoted line', '<hr'])
})

test('markdownBlocks keeps streaming-friendly tolerance for partial tables', () => {
  const html = render('| tool |\n')
  expect(html).not.toContain('md__table')
  expect(html).toContain('| tool |')
})

test('the tail glues to the end of trailing prose, not a line of its own', () => {
  const caret = createElement('span', { className: 'caret' })
  const html = renderToStaticMarkup(createElement(Markdown, { text: 'first line\nstill going', tail: caret }))
  expect(html).toContain('still going<span class="caret">')
  expect(html.match(/<p>/g)).toHaveLength(1)
  expect(renderToStaticMarkup(createElement(Markdown, { text: 'prose\n```ts\nx\n```', tail: caret }))).toContain('</pre></figure><span class="caret">')
})

test('a fenced block names its language and offers a copy control', () => {
  const html = render('```ts\nconst a = 1\n```')
  expectMarkupContainsAll(html, ['<span class="md__lang">ts</span>', 'aria-label="Copy code"', '<code><span class="hljs-keyword">const</span>'])
  expect(visible(html)).toContain('const a = 1')
  expect(render('```\nplain\n```')).toContain('<span class="md__lang">text</span>')
})

test('a known fence language is syntax-highlighted as React spans, an unknown one stays plain', () => {
  expect(render('```ts\nconst a = 1\n```')).toContain('<span class="hljs-keyword">const</span>')
  expect(render('```nosuchlang\nconst a = 1\n```')).toContain('<code>const a = 1</code>')
  const hostile = render('```html\n<img src=x onerror=alert(1)>\n```')
  expect(hostile).not.toContain('<img')
  expect(hostile).toContain('&lt;')
})

test('inline and display math render as MathML, and prices stay text', () => {
  const inline = render('Area is $x^2$ here.')
  expectMarkupContainsAll(inline, ['<math', '<msup>'])
  expect(inline).not.toContain('annotation')
  expectMarkupContainsAll(render('$$\n\\frac{a}{b}\n$$'), ['md__mathblock', '<mfrac>'])
  for (const s of ['It costs $5 and $10 today.', 'Copy it to $HOME/$USER first.', 'Then export $PATH:$HOME again.']) expect(render(s)).not.toContain('<math')
  expect(render('$$ not closed')).not.toContain('md__mathblock')
})

test('math cannot produce links, scripts or unknown elements', () => {
  notContainsAll(render('$\\href{javascript:alert(1)}{x}$ and $$\\url{https://evil.example}$$'), ['href=', '<a', '<script'])
})

test('a mermaid fence becomes a diagram block that shows its source until drawn', () => {
  expectMarkupContainsAll(render('```mermaid\ngraph TD; A-->B\n```'), ['md__mermaid', 'Drawing the diagram', 'graph TD; A--&gt;B', 'aria-label="Copy diagram source"'])
  expect(render('```mermaid\ngraph TD; A["<img src=x onerror=alert(1)>"]\n```')).not.toContain('<img')
})

test('mixed inline list content shares one text flow beside its marker', () => {
  expectMarkupContainsAll(render('- **Capture** the diff with `git diff` and read it.\n- [ ] Keep *all* text together.'), [
    '<span class="md__item"><strong>Capture</strong> the diff with <code>git diff</code> and read it.</span>',
    '<span class="md__item">Keep <em>all</em> text together.</span>',
  ])
})

test('GFM alerts render styled callouts with nested lists and preserve snake_case identifiers', () => {
  const html = render([
    '> [!IMPORTANT] **Verified GCS Checkpoints (`commit_success.json` present):**',
    '> - `K=2` (`exp1_channel`): `gs://modelbucket/qwen3_5/run-100/`',
    '> - `K=3` (`exp2_k3_channel`): `gs://modelbucket/qwen3_5/run-100/` (plus midpoint `run-50/`)',
  ].join('\n'))
  expectMarkupContainsAll(html, ['class="md__alert md__alert--important"', 'role="note"', 'data-alert="important"', '<span>Important</span>', '<ul>', '<code>commit_success.json</code>', '<code>exp1_channel</code>'])
  notContainsAll(html, ['[!IMPORTANT]', '<em>'])
  expect(html.match(/<li/g)).toHaveLength(2)
  for (const [tag, label] of [['NOTE', 'Note'], ['TIP', 'Tip'], ['WARNING', 'Warning'], ['CAUTION', 'Caution']] as const) {
    expectMarkupContainsAll(render(`> [!${tag}]\n> Details for **${label}**.`), [`md__alert--${tag.toLowerCase()}`, `<span>${label}</span>`, `<strong>${label}</strong>`])
  }
})

test('blockquotes render nested blocks, lists, and code instead of flattening lines', () => {
  expectMarkupContainsAll(render('> First paragraph\n>\n> - item one\n> - item two\n>\n> ```ts\n> const x = 1\n> ```'), ['<blockquote>', '<p>First paragraph</p>', '<ul>', 'item one', 'item two', 'md__code'])
})

test('GFM inline syntax, nested lists, table column alignments, and hard breaks work cleanly', () => {
  const html = render(['Compare ~~old~~ with ***both***, __strong__, _emph_, and snake_case_ident.', '', 'Line one  ', 'Line two\\', 'Line three', '', '+ Parent item', '  - Nested child', '', 'Metric | Count | Share', ':--- | :---: | ---:', 'Runs | 12 | 98%'].join('\n'))
  expectMarkupContainsAll(html, [
    '<del>old</del>', '<strong><em>both</em></strong>', '<strong>strong</strong>', '<em>emph</em>', 'snake_case_ident',
    'Line one<br/>Line two<br/>Line three', '<span class="md__item">Parent item<ul><li><span class="md__item">Nested child</span></li></ul></span>',
    '<th style="text-align:left">Metric</th>', '<th style="text-align:center">Count</th>', '<th style="text-align:right">Share</th>', '<td style="text-align:right">98%</td>',
  ])
  expect(html).not.toContain('<em>case</em>')
})

test('carousel fences split slides on <!-- slide --> and render images/markdown without raw HTML', () => {
  const md = ['````carousel', '![01 — Sessions](/tmp/01-sessions.png)', '<!-- slide -->', '```ts', '// <!-- slide --> inside code must stay in the same slide', 'const slide = 2', '```', '<!-- slide -->', '<script>alert(1)</script> **Safe slide**', '````'].join('\n')
  const slides = splitCarouselSlides(md.split('\n').slice(1, -1).join('\n'))
  expect(slides).toHaveLength(3)
  expect(slides[1]).toContain('const slide = 2')
  const html = render(md)
  expectMarkupContainsAll(html, ['class="md__carousel"', 'aria-roledescription="carousel"', '01 — Sessions', '1 / 3', 'aria-label="Previous slide"', 'aria-label="Next slide"', 'Loading image: 01 — Sessions'])
  notContainsAll(html, ['data-lang="carousel"', '<script>'])
})
