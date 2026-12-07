//! Crate-internal tests: end-to-end API behaviour, plus regression tests for
//! client-side (Wasm / mobile) usage: bounded recall tables under repeated
//! edits, literal/prefix matching and precise UTF-16 highlights, conditional
//! table building, checkpoints and maintenance APIs.

mod api;
mod checkpoint;
mod highlight;
mod mutation;
mod recall;

use crate::{
    Document, FieldId, FieldOptions, Highlight, MemoryIndex, PositionEncoding, Query, Schema,
    SearchMode, SearchOptions, SearchResult, TextOptions,
    index::{FieldIndex, TextIndex},
};

struct Fixture {
    schema: Schema,
    workspace: FieldId,
    content: FieldId,
}

fn fixture(text: TextOptions, options: FieldOptions) -> Fixture {
    let mut builder = Schema::builder().position_encoding(PositionEncoding::Utf16);
    let workspace = builder.keyword("workspace", FieldOptions::indexed_stored());
    let content = builder.text("content", text, options);
    Fixture {
        schema: builder.build().unwrap(),
        workspace,
        content,
    }
}

fn full_text() -> TextOptions {
    TextOptions::multilingual()
        .with_pinyin()
        .with_prefix()
        .with_fuzzy()
        .with_positions()
}

fn client_fixture() -> Fixture {
    fixture(full_text(), FieldOptions::indexed_stored())
}

fn doc(fixture: &Fixture, id: &str, workspace: &str, text: &str) -> Document {
    let mut document = Document::new(id);
    document.add(fixture.workspace, workspace);
    document.add(fixture.content, text);
    document
}

fn text_index(index: &MemoryIndex, field: FieldId) -> &TextIndex {
    match &index.state.fields[field.index()] {
        FieldIndex::Text(index) => index,
        _ => panic!("not a text field"),
    }
}

fn search(index: &MemoryIndex, fixture: &Fixture, query: &str) -> SearchResult {
    let mut options = SearchOptions::new(20);
    options.highlight_fields = vec![fixture.content];
    index
        .search(
            &Query::text(fixture.content, query, SearchMode::Auto),
            options,
        )
        .unwrap()
}

fn spans(highlights: &[Highlight]) -> Vec<(u32, u32)> {
    highlights
        .iter()
        .flat_map(|highlight| highlight.spans.iter().copied())
        .collect()
}

fn ids(result: &SearchResult) -> Vec<String> {
    result.hits.iter().map(|hit| hit.id.clone()).collect()
}

const SAMPLE: &str = "😀 Quasar 移动端同步 C#";

fn semantic_index() -> (Fixture, MemoryIndex) {
    let fixture = client_fixture();
    let mut index = MemoryIndex::new(fixture.schema.clone());
    for (id, text) in [
        ("sample", SAMPLE),
        ("c-language", "C language"),
        ("ordered", "red blue green"),
        ("reversed", "blue green red"),
        ("other", "unrelated words about gardening"),
    ] {
        index.upsert(doc(&fixture, id, "w1", text)).unwrap();
    }
    (fixture, index)
}

fn assert_top(index: &MemoryIndex, fixture: &Fixture, query: &str, expected: &[(u32, u32)]) {
    let result = search(index, fixture, query);
    let top = result
        .hits
        .first()
        .unwrap_or_else(|| panic!("no hit for {query}"));
    assert_eq!(top.id, "sample", "top hit for {query}: {:?}", ids(&result));
    assert_eq!(spans(&top.highlights), expected, "highlight for {query}");
}
