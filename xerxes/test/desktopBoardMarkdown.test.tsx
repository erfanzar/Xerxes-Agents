// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { beforeEach, expect, test } from 'bun:test'
import { renderToStaticMarkup } from 'react-dom/server'

import { Markdown, clearMarkdownCache, markdownBlocks } from '../src/desktop/renderer/markdown.js'

const link = '[Open the Immortals UI](sidecar://immortals/board/?auto_open=false)'
const render = (text: string, live = false) => renderToStaticMarkup(<Markdown text={text} tail={live ? <i>caret</i> : null} />)
const paragraphs = (html: string) => Array.from(html.matchAll(/<p(?: [^>]*)?>(.*?)<\/p>/gs), m => m[1]!.replace(/<[^>]*>/g, ''))
const label = 'Open the Immortals UI'

beforeEach(() => clearMarkdownCache())

test('isolates repeated line-leading board actions from flattened updates on settled, cached and streamed paths', () => {
  const text = `Ready.\n${link}The signed package.\n${link}Desktop restarted.`
  const expected = ['Ready.', label, 'The signed package.', label, 'Desktop restarted.']
  for (const html of [render(text), render(text), renderToStaticMarkup(<>{markdownBlocks(text, 'md', false, true)}</>)]) {
    expect(paragraphs(html)).toEqual(expected)
    expect(html.match(/<p data-board-hint="true"><a class="md__link md__link--swarm"/g)).toHaveLength(2)
  }
  expect(paragraphs(render(text, true))).toEqual([...expected.slice(0, -1), 'Desktop restarted.caret'])
  expect(paragraphs(render(`${text}\n\nWorking`, true))).toEqual([...expected, 'Workingcaret'])
  expect(paragraphs(render(`${link}${link}Done`))).toEqual([label, label, 'Done'])
})

test('streaming a partial action, single line breaks and the first next token keeps exactly one caret', () => {
  const head = 'Finished.\n\nUpdate:\r\n'
  expect(render(head + link.slice(0, -1), true)).not.toContain('data-board-hint')
  for (const suffix of ['', 'T', 'Text', '\r\nText']) {
    const html = render(head + link + suffix, true)
    expect(html.match(/<i>caret<\/i>/g)).toHaveLength(1)
    expect(paragraphs(html)).toEqual(['Finished.', 'Update:', ...(suffix ? [label, `${suffix.trim()}caret`] : [`${label}caret`])])
    expect(html).toContain('<p data-board-hint="true"><a')
  }
  expect(render(`Ready.\n\n${link}`)).toEndWith('</span></a></p></div>')
})

test('glued formatted updates keep their markup and live caret, but punctuation stays inline', () => {
  for (const live of [false, true]) {
    for (const [source, markup] of [['**Verified**', '<strong>Verified</strong>'], ['`bun test`', '<code>bun test</code>']]) {
      const html = render(`${link}${source} passed.`, live)
      expect(html).toContain(`</a></p><p>${markup} passed.${live ? '<i>caret</i>' : ''}</p>`)
    }
    expect(render(`${link}. **Verified**`, live)).toContain('</a>. <strong>Verified</strong>')
  }
})

test('does not split ordinary inline links, punctuation, inline code or fenced examples', () => {
  for (const live of [false, true]) {
    for (const text of [`See ${link} now.`, `${link}, then continue.`, `${link} for details`, '[Read](https://example.org)Text', `\`${link}Text\``]) {
      const html = render(text, live)
      expect(html).not.toContain('data-board-hint')
      expect(paragraphs(html)).toHaveLength(1)
    }
    const html = render(`\`\`\`text\n${link}Example\n\`\`\``, live)
    expect(html).not.toContain('md__link--swarm')
    expect(html).toContain('<pre')
  }
})
