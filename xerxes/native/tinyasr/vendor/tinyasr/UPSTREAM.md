# tinyasr, vendored

Unmodified source of <https://github.com/dkaraush/tinyasr> at commit
`c2e03f26442ab2e4b9e14c3919a85eede2f86d84` (Apache-2.0, see `LICENSE`). The upstream repository keeps
every model in its history, which makes it a download of over 1 GB, so Cargo does not fetch it. Only
the files the library needs are here. `SHA256SUMS` lists them; check with `shasum -a 256 -c SHA256SUMS`.

To update: replace the files, rewrite this commit and `SHA256SUMS`, and pin matching model files in
`xerxes/src/desktop/main/speechModel.ts`.
