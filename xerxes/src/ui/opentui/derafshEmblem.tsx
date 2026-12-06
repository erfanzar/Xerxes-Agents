// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
//
// Official Xerxes-Agents celestial Simurgh emblem compiled deterministically
// from `assets/logo.png` into truecolor half-block (`▀`/`▄`/`█`) 1:1 square
// pixel grids with zero runtime PNG decoding or external dependencies.
//
// Monospace terminal cells have ~1:2 (width:height) proportions, so stacking
// two vertical pixels per cell (`▀` with exact 24-bit top `fg` and bottom `bg`,
// `▀`/`▄` with unset `bg` when one half is transparent, and `' '` with unset
// `fg`/`bg` when both halves are transparent) yields crisp 1:1 square pixels
// floating cleanly on transparent or solid terminal surfaces across three
// native presets:
//   - `full`:    40×18 cells (40×36 square pixels)
//   - `compact`: 26×12 cells (26×24 square pixels)
//   - `mini`:    18×6  cells (18×12 square pixels)
import type { Theme } from '../theme.js'

import type { SpriteRun } from './immortalSprites.js'
import { Box, Text, toRenderableColor } from './primitives.js'

export type DerafshEmblemSize = 'compact' | 'full' | 'mini'

export const DERAFSH_EMBLEM_DIMENSIONS: Readonly<
  Record<DerafshEmblemSize, { readonly cols: number; readonly rows: number }>
> = {
  full: { cols: 40, rows: 18 },
  compact: { cols: 26, rows: 12 },
  mini: { cols: 18, rows: 6 }
}

const TONE_CHARS = 'abcdefghijklmnopqrstuvwx' // 24 tonal levels ('.' = transparent)

/** Official Xerxes-Agents cool amethyst-to-starlight ramp (dark surfaces). */
const DARK_AMETHYST_RAMP: readonly string[] = [
  '#2c1848',
  '#341c53',
  '#3b215f',
  '#43256a',
  '#4a2976',
  '#522e81',
  '#5a348a',
  '#623b94',
  '#6b429d',
  '#7348a6',
  '#7b4faf',
  '#8456b8',
  '#8c5fbe',
  '#9468c4',
  '#9d72ca',
  '#a57bd0',
  '#ad85d7',
  '#b791dd',
  '#c2a0e4',
  '#cdb0ec',
  '#d8bff3',
  '#e4d0f9',
  '#f0e4fc',
  '#fcf8ff'
]

/** High-contrast imperial plum-to-amethyst ramp (light surfaces). */
const LIGHT_AMETHYST_RAMP: readonly string[] = [
  '#c4b2e0',
  '#bba6da',
  '#b29ad5',
  '#a98dcf',
  '#a081ca',
  '#9775c4',
  '#8e6abf',
  '#8762b9',
  '#805bb3',
  '#7953ad',
  '#724ba7',
  '#6b43a2',
  '#643c9c',
  '#5e3795',
  '#58328e',
  '#522d87',
  '#4c2880',
  '#462379',
  '#401e71',
  '#391b68',
  '#33175e',
  '#2d1455',
  '#26114b',
  '#200e42'
]

/** 40×36 square-pixel official `assets/logo.png` celestial Simurgh (`full`, 40×18 cells). */
const FULL_LOGO_MASK: readonly string[] = [
  '.cj..............inqrng.............fof.',
  '.jjf.b........fstng.chpwqb........eljjbc',
  '..okdcb......lui........quh......ehmmd..',
  '.khsrcb.....ntbd..bcgdb.akwg....eepspkab',
  '.jpqrtqhld.gue.a.c..b...a.pq..jijmrsqm..',
  '.fsttskmltjno.c...flhg.ca.buerpnjputtgea',
  '.kqtqrinqjsoi...iwtpofg...cpqojplpqspo..',
  '.cmtusmmskmvlb.qxmvjlrf....vnlqpkstuqi.d',
  '.gntonkksomlw...dcnqkd....orkiqpjmpslh.b',
  '..istolkrlojwh....rwnif...tnojqnjortpj..',
  '..jnutmhrpkkpb.g..vxli..genjolsklqsqjeb.',
  '.g.jrrpmnqjlloli.oxsii.fkiqkmmojlqurib..',
  '.b.hnusmkunmjlsmetrngc.kppkoluolqrtnc...',
  '....fppskjqjmljlqwung.utmkomorhqqsod....',
  '.....ostsmltnpiistqnjelkmomnoinorrl.....',
  '......drtqlntljgpspojenmkhrojmrsla......',
  '.......binqnkpnjqrpmjcjlnoljlllf........',
  '..........dfebigkuqnhdeggdaedb..........',
  '.............bpgmmorlgcimj..............',
  '..............llgmlmjjddjjiea...........',
  '...............d.gljpmkg...g.c..........',
  '................blgemedlkjmhhech........',
  '..................id.lhgkige.eiii.......',
  '..................lh.dpghpgqmlnmoqg.....',
  '.................dj.cjmikmqgqpcedcde....',
  '.............cdggjechngbrhisilqfdjdd....',
  '............klgcdfifufgcjqbrklflcffe....',
  '............bkppnmsxkfdajx.mjl.oghfb....',
  '...........fisiflokedfcjntdnii.neic.....',
  '...........lbknf.ggeggkcui.pg.cnbg......',
  '...........eg.ctomnjijcnmekm.fdi........',
  '...........dgmc.ihhjlotjflnecf.c........',
  '.............gjhflpnkhcb.igef...........',
  '.............dgdfprobefejjeb............',
  '...............djtxqidcec...............',
  '................dnnme...................'
]

/** 26×24 square-pixel official `assets/logo.png` celestial Simurgh (`compact`, 26×12 cells). */
const COMPACT_LOGO_MASK: readonly string[] = [
  '.k........frrsqc.......hn.',
  '.mi.....bul....pu....bkle.',
  'clvmg...v...ad..iv...grti.',
  '.rtunqkoi...gdd..qfronwwi.',
  '.rwskqou..puspg..isnonutk.',
  '.muqktmsk.knskd..rnmqntseb',
  '.hvrjrmnp..bxmc..sonomvpg.',
  'bcqvnoolmi.oxkchhomrjpwnd.',
  '..ivrlqllrjvrddsonormuug..',
  '...nurmqojpxpfolnopmqul...',
  '....jwpqtioupgklntlquf....',
  '......ikfkkupgfmjeie......',
  '.........qjprlakk.........',
  '.........deklojcbg........',
  '...........keigkjjgbg.....',
  '............k.mgmjjnnp....',
  '...........eegmlmonnedh...',
  '........offjeqedplokjhe...',
  '........mpprujceucnglhf...',
  '.......hmi.hdegjshkcmi....',
  '.......eeipmljhphmcdg.....',
  '........ieejmombkif.......',
  '.........hgssbghja........',
  '..........euuf............'
]

/** 18×12 square-pixel official `assets/logo.png` wings + halo + crested head (`mini`, 18×6 cells). */
const MINI_LOGO_MASK: readonly string[] = [
  'ed.....roqr....bm.',
  'drd..fp....u...lq.',
  'hwtpdr..de..sjnuw.',
  'exqqrm.swob.rpouu.',
  '.unpns..tk..tnosq.',
  '.rspnnd.xkaipplvp.',
  '.hvmpmpovcoooqpwg.',
  '..pvpqjutfnoqotm..',
  '...gsrlsqfnlopc...',
  '......nntifk......',
  '.......hmnj.......',
  '........ggg.......'
]

const LOGO_MASKS: Readonly<Record<DerafshEmblemSize, readonly string[]>> = {
  full: FULL_LOGO_MASK,
  compact: COMPACT_LOGO_MASK,
  mini: MINI_LOGO_MASK
}

const HEX_RE = /^#?([0-9a-f]{6})$/i

function isLightSurface(t: Theme): boolean {
  const sample = HEX_RE.exec(t.ds.screen.trim()) ?? HEX_RE.exec(t.color.overlayBg.trim())
  if (!sample) {
    return false
  }
  const n = Number.parseInt(sample[1]!, 16)
  const r = (n >> 16) & 0xff
  const g = (n >> 8) & 0xff
  const b = n & 0xff
  return (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255 >= 0.6
}

/**
 * Pure builder returning the exact 1:1 square half-block pixel matrix
 * (`[rows * 2][cols]`) for the requested official Xerxes Simurgh emblem size.
 */
export function buildDerafshSubpixels(size: DerafshEmblemSize, t: Theme): (string | null)[][] {
  const ramp = isLightSurface(t) ? LIGHT_AMETHYST_RAMP : DARK_AMETHYST_RAMP
  const mask = LOGO_MASKS[size]
  return mask.map(row =>
    [...row].map(ch => {
      if (ch === '.') {
        return null
      }
      const idx = TONE_CHARS.indexOf(ch)
      return idx >= 0 ? (ramp[idx] ?? null) : null
    })
  )
}

/**
 * Compiles a `[rows * 2][cols]` square-pixel color matrix into minimal
 * truecolor half-block (`▀`/`▄`/`█`) runs, preserving 100% transparency on
 * empty cells and empty half-cells.
 */
export function compileHalfBlockGrid(pixels: readonly (readonly (string | null)[])[]): SpriteRun[][] {
  const height = pixels.length
  const width = pixels[0]?.length ?? 0
  const termRows = Math.ceil(height / 2)
  const out: SpriteRun[][] = []

  for (let row = 0; row < termRows; row += 1) {
    const topRow = pixels[row * 2]
    const botRow = pixels[row * 2 + 1]
    const runs: SpriteRun[] = []

    for (let col = 0; col < width; col += 1) {
      const top = topRow?.[col] ?? null
      const bot = botRow?.[col] ?? null
      let glyph: string
      let fg: string | undefined
      let bg: string | undefined

      if (top === null && bot === null) {
        glyph = ' '
      } else if (top !== null && bot === null) {
        glyph = '▀'
        fg = top
      } else if (top === null && bot !== null) {
        glyph = '▄'
        fg = bot
      } else if (top === bot) {
        glyph = '█'
        fg = top!
      } else {
        glyph = '▀'
        fg = top!
        bg = bot!
      }

      const prev = runs[runs.length - 1]
      if (prev && prev.fg === fg && prev.bg === bg) {
        prev.text += glyph
      } else {
        runs.push({
          text: glyph,
          ...(fg === undefined ? {} : { fg }),
          ...(bg === undefined ? {} : { bg })
        })
      }
    }
    out.push(runs)
  }

  return out
}

function EmblemRows({ rows, width }: { rows: readonly (readonly SpriteRun[])[]; width: number }) {
  return (
    <Box flexDirection="column" flexShrink={0} width={width}>
      {rows.map((runs, rowIndex) => (
        <Text key={rowIndex} wrap="truncate-end">
          {runs.map((run, runIndex) =>
            run.fg === undefined && run.bg === undefined ? (
              run.text
            ) : (
              <span
                bg={run.bg === undefined ? undefined : toRenderableColor(run.bg)}
                fg={run.fg === undefined ? undefined : toRenderableColor(run.fg)}
                key={runIndex}
              >
                {run.text}
              </span>
            )
          )}
        </Text>
      ))}
    </Box>
  )
}

export interface DerafshEmblemProps {
  /** Native resolution preset: `full` (40×18), `compact` (26×12), or `mini` (18×6). */
  size?: DerafshEmblemSize
  t: Theme
}

/**
 * Official Xerxes-Agents celestial Simurgh home-screen emblem rendered in
 * truecolor half-blocks (`▀`/`▄`/`█`) with 1:1 square pixels and transparent
 * outer background.
 */
export function DerafshEmblem({ size = 'full', t }: DerafshEmblemProps) {
  const { cols } = DERAFSH_EMBLEM_DIMENSIONS[size]
  const rows = compileHalfBlockGrid(buildDerafshSubpixels(size, t))

  return <EmblemRows rows={rows} width={cols} />
}
