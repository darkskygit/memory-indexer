use super::{
    Document, FieldId, FieldOptions, MemoryIndex, PositionEncoding, Query, Schema, SearchMode,
    SearchOptions, SearchResult, TextOptions,
};

pub(crate) struct Fixture {
    pub(crate) schema: Schema,
    pub(crate) workspace: FieldId,
    pub(crate) content: FieldId,
}

pub(crate) fn fixture(text: TextOptions, options: FieldOptions) -> Fixture {
    let mut builder = Schema::builder().position_encoding(PositionEncoding::Utf16);
    let workspace = builder.keyword("workspace", FieldOptions::indexed_stored());
    let content = builder.text("content", text, options);
    Fixture {
        schema: builder.build().unwrap(),
        workspace,
        content,
    }
}

pub(crate) fn full_text() -> TextOptions {
    TextOptions::multilingual()
        .with_pinyin()
        .with_prefix()
        .with_fuzzy()
        .with_positions()
}

pub(crate) fn client_fixture() -> Fixture {
    fixture(full_text(), FieldOptions::indexed_stored())
}

pub(crate) fn doc(fixture: &Fixture, id: &str, workspace: &str, text: &str) -> Document {
    let mut document = Document::new(id);
    document.add(fixture.workspace, workspace);
    document.add(fixture.content, text);
    document
}

pub(crate) fn search(index: &MemoryIndex, fixture: &Fixture, query: &str) -> SearchResult {
    let mut options = SearchOptions::new(20);
    options.highlight_fields = vec![fixture.content];
    index
        .search(
            &Query::text(fixture.content, query, SearchMode::Auto),
            options,
        )
        .unwrap()
}

pub(crate) fn ids(result: &SearchResult) -> Vec<String> {
    result.hits.iter().map(|hit| hit.id.clone()).collect()
}

pub(crate) const SAMPLE: &str = "😀 Quasar 移动端同步 C#";

pub(crate) fn semantic_index() -> (Fixture, MemoryIndex) {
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
