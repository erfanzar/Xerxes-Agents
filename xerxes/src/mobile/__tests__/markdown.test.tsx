// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { describe, expect, it } from 'vitest'

import { Markdown } from '../components/Markdown.js'
import { renderEl } from './renderHelpers.js'

const html = (text: string): string => renderEl(<Markdown text={text} />)

describe('phone markdown', () => {
  it('renders bold, inline code and italics instead of literal markers', () => {
    const out = html('**Where things stand** run `git status` and *then* stop')
    for (const s of ['<strong>Where things stand</strong>', '<code>git status</code>', '<em>then</em>']) expect(out).toContain(s)
    expect(out).not.toContain('**'); expect(out).not.toContain('`')
  })
  it('nests indented bullets under their parent item', () => {
    expect(html('- **Commits:**\n  - `03ef4850`: computer control\n  - `565b1c15`: release\n- Last')).toBe('<div class="md"><ul><li><strong>Commits:</strong><ul><li><code>03ef4850</code>: computer control</li><li><code>565b1c15</code>: release</li></ul></li><li>Last</li></ul></div>')
  })
  it('keeps ordered list numbering and joins wrapped item lines', () => {
    expect(html('3. first\n   continues\n4. second')).toContain('<ol start="3"><li>first continues</li><li>second</li></ol>')
  })
  it('renders fenced code, headings, quotes, rules and tables', () => {
    const out = html('## Title\n\n```sh\nbun test\n```\n\n> quoted\n\n---\n\n| a | b |\n|---|---|\n| 1 | `2` |')
    for (const s of ['<h3>Title</h3>', '<pre class="md-code" data-lang="sh"><code>bun test</code></pre>', '<blockquote><p>quoted</p></blockquote>', '<hr/>', '<th>a</th>', '<td><code>2</code></td>']) expect(out).toContain(s)
  })
  it('separates paragraphs on blank lines and keeps single line breaks', () => {
    expect(html('one\ntwo\n\nthree')).toBe('<div class="md"><p>one<br/>two</p><p>three</p></div>')
  })
  it('treats a <br> tag as a line break, never as visible text, except inside code', () => {
    expect(html('One.\n\n<br>')).toBe('<div class="md"><p>One.</p></div>')
    expect(html('One\n<br />\nTwo')).toBe('<div class="md"><p>One<br/>Two</p></div>')
    expect(html('a<BR>**b<br/>c** `<br>`')).toBe('<div class="md"><p>a<br/><strong>b<br/>c</strong> <code>&lt;br&gt;</code></p></div>')
    expect(html('<br onclick=alert(1)>')).toContain('&lt;br onclick')
  })
  it('never injects markup and only links http(s) or mailto targets', () => {
    const out = html('<img src=x onerror=alert(1)> [ok](https://example.com) [bad](javascript:alert(1))')
    for (const s of ['&lt;img', '<a href="https://example.com" target="_blank" rel="noopener noreferrer">ok</a>', 'bad']) expect(out).toContain(s)
    expect(out).not.toContain('<img'); expect(out).not.toContain('javascript:')
  })
  it('renders an unclosed fence (streaming) as code', () => {
    expect(html('```\npartial')).toContain('<pre class="md-code"><code>partial</code></pre>')
  })
  it('renders GFM alerts, strikethrough, underscore emphasis safely, and table alignments', () => {
    const out = html('> [!IMPORTANT] **Verified GCS Checkpoints (`commit_success.json`):**\n> - `K=2` (`exp1_channel`): ~~stale~~ _fresh_ __ok__\n\nName | Value\n:--- | ---:\nfoo_bar_baz | 42')
    for (const s of ['class="md-alert md-alert--important"', '<p class="md-alert-title">Important</p>', '<ul><li><code>K=2</code>', '<del>stale</del>', '<em>fresh</em>', '<strong>ok</strong>', 'foo_bar_baz', '<th style="text-align:left">Name</th>', '<th style="text-align:right">Value</th>', '<td style="text-align:right">42</td>']) expect(out).toContain(s)
    expect(out).not.toContain('[!IMPORTANT]'); expect(out).not.toContain('<em>bar</em>')
  })
  it('parses nested code and file:// links inside bold, plus bold-italic and bare autolinks', () => {
    const out = html('- **`~/.cache/uv`**: 23.6 GiB\n- **[`xerxes/dist/`](file:///tmp/workspace/xerxes/dist)**: 18.4 GiB\n- ***urgent*** see https://example.com/docs.')
    for (const s of ['<strong><code>~/.cache/uv</code></strong>', '<strong><span class="md-file-ref"><code>xerxes/dist/</code></span></strong>', '<strong><em>urgent</em></strong>', '<a href="https://example.com/docs" target="_blank" rel="noopener noreferrer">https://example.com/docs</a>.']) expect(out).toContain(s)
    expect(out).not.toContain('file:///tmp')
  })
})
