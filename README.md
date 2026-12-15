# memory-indexer

An in-memory full-text search index for Rust.

## Highlights

- **Multilingual search.** Search mixed-language text, Chinese characters, full pinyin and initials. Supply or train dictionaries for Japanese kana and Korean Hangul.
- **Typo tolerance and ranking.** Combine exact, prefix, substring and fuzzy matches. BM25 ranks results, with bonuses for phrases and nearby terms in query order when positions are enabled.
- **Structured queries.** Combine required, optional and excluded clauses, boost individual clauses and filter by keyword, integer or boolean values.
- **Result navigation.** Sort by score or field, page through hits with a cursor and group results by keyword with optional top hits per group.
- **Highlighting.** Get UTF-8 byte or UTF-16 code unit ranges for text stored in the index or supplied by your application.
- **Index updates and snapshots.** Apply atomic batches, replace documents by query and restore from raw or zstd-compressed checkpoints.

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

## Search

Use `SearchMode::Auto` to try exact matches first. For as-you-type search, `SearchMode::Hybrid` also returns matches from other enabled paths. For example, with prefix search enabled, typing `doc` finds both `doc` and `document` even when an exact match exists.

Use `highlight_values` for text stored outside the index. For a page of results, build one `highlighter` and reuse it across hits.

## Cargo features

Both features are enabled by default.

| Feature | Effect |
| --- | --- |
| `pinyin` | Index full readings and initials on fields configured with `with_pinyin()`. |
| `checkpoint-zstd` | Compress checkpoints with zstd. The decoded payload limit is 1 GiB. Use `CheckpointCodec::Raw` for larger snapshots. |

## Persistence

Restore checkpoints with the same schema and analyzer settings. Publish snapshots in sequence order and call `mark_checkpoint_persisted` after the write succeeds.

## Development

Run `cargo test` for the test suite and `cargo bench --bench indexer` for benchmarks. The mixed-field benchmarks measure batch insertion and Chinese search with highlighting over 1,024 documents. Stride 1 fills every field. Stride 5 fills every fifth field, rotating the starting column per row.

## License

AGPL-3.0-or-later
