// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.
/** @jsxImportSource @opentui/react */
// Official Xerxes-Agents celestial Simurgh emblem compiled deterministically
// from `assets/logo.png` into truecolor half-block (`▀`/`▄`/`█`) 1:1 square grids.
import type { Theme } from '../theme.js'
import { decodeRle, isLightTheme, PixelSpriteRows, type SpriteRun } from './immortalSprites.js'

export type DerafshEmblemSize = 'compact' | 'full' | 'mini'

export const DERAFSH_EMBLEM_DIMENSIONS: Readonly<
  Record<DerafshEmblemSize, { readonly cols: number; readonly rows: number }>
> = {
  full: { cols: 40, rows: 18 },
  compact: { cols: 26, rows: 12 },
  mini: { cols: 18, rows: 6 }
}

const TONE_CHARS = 'abcdefghijklmnopqrstuvwx'
const parseRamp = (hexes: string): readonly string[] => hexes.split(' ').map(h => `#${h}`)
const DARK_AMETHYST_RAMP = parseRamp('2c1848 341c53 3b215f 43256a 4a2976 522e81 5a348a 623b94 6b429d 7348a6 7b4faf 8456b8 8c5fbe 9468c4 9d72ca a57bd0 ad85d7 b791dd c2a0e4 cdb0ec d8bff3 e4d0f9 f0e4fc fcf8ff')
const LIGHT_AMETHYST_RAMP = parseRamp('c4b2e0 bba6da b29ad5 a98dcf a081ca 9775c4 8e6abf 8762b9 805bb3 7953ad 724ba7 6b43a2 643c9c 5e3795 58328e 522d87 4c2880 462379 401e71 391b68 33175e 2d1455 26114b 200e42')

const unpackMask = (rle: string, cols: number): readonly string[] => {
  const flat = decodeRle(rle)
  const rows: string[] = []
  for (let i = 0; i < flat.length; i += cols) rows.push(flat.slice(i, i + cols))
  return rows
}

const LOGO_MASKS: Readonly<Record<DerafshEmblemSize, readonly string[]>> = {
  full: unpackMask(
    '.cj14.inqrng13.fof..jjf.b8.fstng.chpwqb8.eljjbc..okdcb6.lui8.quh6.ehmmd3.khsrcb5.ntbd..bcgdb.akwg4.eepspkab.jpqrtqhld.gu' +
    'e.a.c..b3.a.pq..jijmrsqm3.fsttskmltjno.c3.flhg.ca.buerpnjputtgea.kqtqrinqjsoi3.iwtpofg3.cpqojplpqspo3.cmtusmmskmvlb.qxmv' +
    'jlrf4.vnlqpkstuqi.d.gntonkksomlw3.dcnqkd4.orkiqpjmpslh.b..istolkrlojwh4.rwnif3.tnojqnjortpj4.jnutmhrpkkpb.g..vxli..genjo' +
    'lsklqsqjeb..g.jrrpmnqjlloli.oxsii.fkiqkmmojlqurib3.b.hnusmkunmjlsmetrngc.kppkoluolqrtnc7.fppskjqjmljlqwung.utmkomorhqqso' +
    'd9.ostsmltnpiistqnjelkmomnoinorrl11.drtqlntljgpspojenmkhrojmrsla13.binqnkpnjqrpmjcjlnolj3lf18.dfebigkuqnhdeggdaedb23.bpg' +
    'mmorlgcimj28.llgmlmjjddjjiea26.d.gljpmkg3.g.c26.blgemedlkjmhhech26.id.lhgkige.e3i25.lh.dpghpgqmlnmoqg22.dj.cjmikmqgqpced' +
    'cde17.cdggjechngbrhisilqfdjdd16.klgcdfifufgcjqbrklflcffe16.bkppnmsxkfdajx.mjl.oghfb15.fisiflokedfcjntdnii.neic16.lbknf.g' +
    'geggkcui.pg.cnbg17.eg.ctomnjijcnmekm.fdi19.dgmc.ihhjlotjflnecf.c21.gjhflpnkhcb.igef24.dgdfprobefejjeb27.djtxqidcec31.dnn' +
    'me19.',
    40
  ),
  compact: unpackMask(
    '.k8.frrsqc7.hn..mi5.bul4.pu4.bkle.clvmg3.v3.ad..iv3.grti..rtunqkoi3.gdd..qfronwwi..rwskqou..puspg..isnonutk..muqktmsk.kn' +
    'skd..rnmqntseb.hvrjrmnp..bxmc..sonomvpg.bcqvnoolmi.oxkchhomrjpwnd3.ivrlqllrjvrddsonormuug5.nurmqojpxpfolnopmqul7.jwpqtio' +
    'upgklntlquf10.ikfkkupgfmjeie15.qjprlakk18.deklojcbg19.keigkjjgbg17.k.mgmjjnnp15.eegmlmonnedh11.offjeqedplokjhe11.mpprujc' +
    'eucnglhf10.hmi.hdegjshkcmi11.eeipmljhphmcdg13.ieejmombkif16.hgssbghja18.euuf12.',
    26
  ),
  mini: unpackMask(
    'ed5.roqr4.bm.drd..fp4.u3.lq.hwtpdr..de..sjnuw.exqqrm.swob.rpouu..unpns..tk..tnosq..rspnnd.xkaipplvp..hvmpmpovc3oqpwg3.pv' +
    'pqjutfnoqotm5.gsrlsqfnlopc9.nntifk13.hmnj15.3g7.',
    18
  )
}

/** Pure builder returning the exact 1:1 square half-block pixel matrix (`[rows * 2][cols]`). */
export function buildDerafshSubpixels(size: DerafshEmblemSize, t: Theme): (string | null)[][] {
  const ramp = isLightTheme(t) ? LIGHT_AMETHYST_RAMP : DARK_AMETHYST_RAMP
  return LOGO_MASKS[size].map(row => [...row].map(ch => {
    if (ch === '.') return null
    const idx = TONE_CHARS.indexOf(ch)
    return idx >= 0 ? (ramp[idx] ?? null) : null
  }))
}

/** Compile a `[rows * 2][cols]` square-pixel color matrix into minimal half-block (`▀`/`▄`/`█`) runs. */
export function compileHalfBlockGrid(pixels: readonly (readonly (string | null)[])[]): SpriteRun[][] {
  const width = pixels[0]?.length ?? 0
  const termRows = Math.ceil(pixels.length / 2)
  const out: SpriteRun[][] = []
  for (let row = 0; row < termRows; row += 1) {
    const topRow = pixels[row * 2], botRow = pixels[row * 2 + 1]
    const runs: SpriteRun[] = []
    for (let col = 0; col < width; col += 1) {
      const top = topRow?.[col] ?? null, bot = botRow?.[col] ?? null
      const glyph = top === null && bot === null ? ' ' : bot === null ? '▀' : top === null ? '▄' : top === bot ? '█' : '▀'
      const fg = top ?? bot ?? undefined
      const bg = top !== null && bot !== null && top !== bot ? bot : undefined
      const prev = runs.at(-1)
      if (prev && prev.fg === fg && prev.bg === bg) prev.text += glyph
      else runs.push({ text: glyph, ...(fg === undefined ? {} : { fg }), ...(bg === undefined ? {} : { bg }) })
    }
    out.push(runs)
  }
  return out
}

export interface DerafshEmblemProps { size?: DerafshEmblemSize; t: Theme }

/** Official Xerxes-Agents celestial Simurgh home-screen emblem in truecolor half-blocks. */
export function DerafshEmblem({ size = 'full', t }: DerafshEmblemProps) {
  return <PixelSpriteRows rows={compileHalfBlockGrid(buildDerafshSubpixels(size, t))} width={DERAFSH_EMBLEM_DIMENSIONS[size].cols} />
}
