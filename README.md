# memory-indexer

In-memory multilingual full-text indexer with pinyin-first search, prefix and fuzzy recall—built for chat memory, note-taking, or local knowledge bases.

## Highlights

- [x] Out-of-the-box CJK support

    - [x] chinese and pinyin fuzzy search

    - [x] japanese/korean n-grams with custom dictionaries

    - [x] mixed-script text supported

- [x] Ranking and routing

    - [x] BM25 with minimum-should-match

    - [x] ASCII queries auto-route exact → pinyin → fuzzy

    - [x] non-ASCII uses 2/3-gram + Levenshtein fuzzy

- [x] Highlight-friendly offsets: UTF-8/UTF-16 positions supported
- [x] Index snapshots: compressed binary format for persistence and fast loading
- [x] Pluggable dictionaries: inject or train Japanese/Hangul dictionaries for better tokenization

## Quick start

```rust
use memory_indexer::{
    Document, FieldOptions, MemoryIndex, Query, Schema, SearchMode, SearchOptions, TextOptions,
};

let mut builder = Schema::builder();
let workspace = builder.keyword("workspace", FieldOptions::indexed_stored());
let content = builder.text(
    "content",
    TextOptions::multilingual()
        .with_pinyin()
        .with_prefix()
        .with_fuzzy()
        .with_positions(),
    FieldOptions::indexed_stored(),
);
let schema = builder.build()?;
let mut index = MemoryIndex::new(schema.clone());

for (id, text) in [
    ("doc-cn", "你好世界 memory-indexer"),
    ("doc-en", "fuzzy search handles typos"),
] {
    let mut document = Document::new(id);
    document.add(workspace, "kb").add(content, text);
    index.upsert(document)?;
}

// `Auto` tries exact terms first, then pinyin (`nihao`, `nhsj`) and fuzzy
// recall; `Hybrid` ranks every recall path in one pass (as-you-type search).
let mut options = SearchOptions::new(10);
options.highlight_fields = vec![content];
let query = Query::boolean(
    vec![
        Query::term(workspace, "kb"),
        Query::text(content, "serch typos", SearchMode::Auto),
    ],
    vec![],
    vec![],
);
let result = index.search(&query, options)?;
assert_eq!(result.hits[0].id, "doc-en");
// Highlight spans use UTF-16 offsets by default (`PositionEncoding`).
assert!(!result.hits[0].highlights.is_empty());

// Checkpoints are checksummed, compressed snapshots for fast restarts.
let checkpoint = index.checkpoint()?;
let restored = MemoryIndex::from_checkpoint(schema, &checkpoint.bytes)?;
assert_eq!(restored.len(), 2);
# Ok::<(), memory_indexer::Error>(())
```

## Cargo features

| feature | default | effect |
| --- | --- | --- |
| `checkpoint-zstd` | on | zstd-compressed checkpoints (RFC 8878) via the pure-Rust `zstd-rs`: no C toolchain, works on `wasm32-unknown-unknown`, frames interoperate with the reference zstd. Without it checkpoints are written uncompressed (`CheckpointCodec::Raw`) and zstd checkpoints are rejected with an error. |
| `pinyin` | on | pinyin full/initial derivation (only the `plain` reading table is compiled in). |
| `chinese-jieba` | off | optional jieba dictionary segmentation for Chinese (adds the jieba dictionary and a C toolchain dependency through `include-flate`/`zstd-sys`). Without it Han text is indexed dictionary-free as unigrams + bigrams, ranked with ordered-cluster tiers and a single-character fallback. |

The default build is pure Rust and compiles for `wasm32-unknown-unknown` as is:

```toml
memory-indexer = "*"
# opt into dictionary segmentation (native targets with a C toolchain):
# memory-indexer = { version = "*", features = ["chinese-jieba"] }
```

Checkpoints written by this version use format 4 (zstd) or 5 (raw) with analyzer revision 3. They no longer persist the n-gram/prefix recall tables (rebuilt on load) and record an analyzer signature (`chinese-jieba` / `pinyin` features plus an analyzer revision): restoring a checkpoint into a build with a different analyzer fails with an `analyzer mismatch (rebuild required)` error instead of silently mixing differently tokenized postings. Their zstd frames omit the content-size field, so decoding grows its output with the blocks that really decode (at most 1 GiB) and never preallocates a size taken from the header; frames that declare a content size are refused. Checkpoints are a rebuildable cache: other formats (including the unsigned format 1 of 0.4.x) are refused with a `rebuild required` error.

## Client APIs

- `SearchMode::Hybrid`: one-pass recall over exact (1.0), pinyin (0.9 / 0.85 prefix), original prefix (0.8), in-term substring (0.75) and fuzzy (0.7) matches; unlike `Auto`, an exact hit does not hide prefix or pinyin matches (as-you-type search).

- `MemoryIndex::highlight_values(query, id, field, values)`: highlights from text the caller keeps itself, so text fields do not have to be `stored`.
- `MemoryIndex::highlighter(query, fields)`: resolves the terms a query recalls once; `Highlighter::highlight_values(id, field, values)` then highlights each document like `highlight_values` without evaluating the query again (many hits of one search).
- `MemoryIndex::replace_by_query(query, documents)`: atomic replacement of all documents matching a query (e.g. all blocks of a page).
- `MemoryIndex::memory_usage_bytes()` / `MemoryIndex::dead_term_count()`: memory watermark and dead-term counters for deciding when to call `optimize()`.

## Development

-   Tests: `cargo test`
-   Benchmarks: `cargo bench`

## License

> AGPL-3.0-or-later
