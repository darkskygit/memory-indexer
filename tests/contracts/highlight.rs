//! Highlight spans: literal narrowing, UTF-16/byte offsets, external text.

use super::*;

fn assert_top(index: &MemoryIndex, fixture: &Fixture, query: &str, expected: &[(u32, u32)]) {
    let result = search(index, fixture, query);
    let top = result
        .hits
        .first()
        .unwrap_or_else(|| panic!("no hit for {query}"));
    assert_eq!(top.id, "sample", "top hit for {query}: {:?}", ids(&result));
    assert_eq!(spans(&top.highlights), expected, "highlight for {query}");
}

#[test]
fn literal_prefix_substring_and_utf16_highlights() {
    let (fixture, index) = semantic_index();
    assert_top(&index, &fixture, "quasar", &[(3, 9)]);
    assert_top(&index, &fixture, "Quasar", &[(3, 9)]);
    assert_top(&index, &fixture, "quasr", &[(3, 9)]);
    assert_top(&index, &fixture, "移动端同步", &[(10, 15)]);
    assert_top(&index, &fixture, "qua", &[(3, 6)]);
    assert_top(&index, &fixture, "uasa", &[(4, 8)]);
    assert_top(&index, &fixture, "C#", &[(16, 18)]);
}

#[cfg(feature = "pinyin")]
#[test]
fn pinyin_highlight_covers_only_matched_characters() {
    let (fixture, index) = semantic_index();
    assert_top(&index, &fixture, "yidong", &[(10, 12)]);
    assert_top(&index, &fixture, "yidongduan", &[(10, 13)]);
    assert_top(&index, &fixture, "ydd", &[(10, 13)]);
}

#[test]
fn must_not_clauses_are_not_highlighted() {
    let fixture = client_fixture();
    let mut index = MemoryIndex::new(fixture.schema.clone());
    index
        .upsert(doc(&fixture, "a", "w1", "alpha beta"))
        .unwrap();
    let query = Query::boolean(
        vec![Query::text(fixture.content, "alpha", SearchMode::Exact)],
        vec![],
        vec![Query::boolean(
            vec![
                Query::text(fixture.content, "beta", SearchMode::Exact),
                Query::term(fixture.workspace, "w2"),
            ],
            vec![],
            vec![],
        )],
    );
    let mut options = SearchOptions::new(10);
    options.highlight_fields = vec![fixture.content];
    let result = index.search(&query, options).unwrap();
    assert_eq!(ids(&result), vec!["a"]);
    assert_eq!(spans(&result.hits[0].highlights), vec![(0, 5)]);
}

#[test]
fn external_text_highlights_without_stored_field() {
    let fixture = fixture(full_text(), FieldOptions::new().indexed());
    let mut index = MemoryIndex::new(fixture.schema.clone());
    index.upsert(doc(&fixture, "sample", "w1", SAMPLE)).unwrap();
    let query = Query::text(fixture.content, "qua", SearchMode::Auto);
    // Stored-field highlighting is rejected for a non-stored field...
    let mut options = SearchOptions::new(10);
    options.highlight_fields = vec![fixture.content];
    assert!(index.search(&query, options).is_err());
    // ...but the caller can provide the text it keeps itself.
    let highlights = index
        .highlight_values(&query, "sample", fixture.content, &[SAMPLE])
        .unwrap();
    assert_eq!(spans(&highlights), vec![(3, 6)]);
    assert!(
        index
            .highlight_values(&query, "missing", fixture.content, &[SAMPLE])
            .unwrap()
            .is_empty()
    );
}

#[test]
fn highlight_values_requires_every_value_and_counts_utf16() {
    let fixture = fixture(full_text(), FieldOptions::new().indexed().multi_value());
    let mut index = MemoryIndex::new(fixture.schema.clone());
    let first = "plain quasar";
    let second = "😀 quasar 😀";
    let mut document = Document::new("multi");
    document.add(fixture.workspace, "w1");
    document.add_values(fixture.content, [Value::from(first), Value::from(second)]);
    index.upsert(document).unwrap();
    let query = Query::text(fixture.content, "quasar", SearchMode::Auto);
    let highlights = index
        .highlight_values(&query, "multi", fixture.content, &[first, second])
        .unwrap();
    assert_eq!(highlights.len(), 2);
    assert_eq!(highlights[0].spans, vec![(6, 12)]);
    assert_eq!(highlights[1].value_index, 1);
    assert_eq!(highlights[1].spans, vec![(3, 9)]);
    assert!(
        index
            .highlight_values(&query, "multi", fixture.content, &[first])
            .is_err()
    );
}

/// Fallback hits highlight the single characters that matched,
/// both in search results and through `highlight_values`, in UTF-16 and bytes.
#[test]
fn unigram_fallback_hits_are_highlighted() {
    let text = "😀块级锚固点";
    for (encoding, expected) in [
        (PositionEncoding::Utf16, vec![(2, 3), (4, 5), (6, 7)]),
        (PositionEncoding::Bytes, vec![(4, 7), (10, 13), (16, 19)]),
    ] {
        let mut builder = Schema::builder().position_encoding(encoding);
        let workspace = builder.keyword("workspace", FieldOptions::indexed_stored());
        let content = builder.text("content", full_text(), FieldOptions::indexed_stored());
        let fixture = Fixture {
            schema: builder.build().unwrap(),
            workspace,
            content,
        };
        let mut index = MemoryIndex::new(fixture.schema.clone());
        index.upsert(doc(&fixture, "anchor", "w1", text)).unwrap();
        index
            .upsert(doc(&fixture, "bigram", "w1", "块锚点击"))
            .unwrap();
        for mode in [SearchMode::Auto, SearchMode::Hybrid] {
            let query = Query::text(fixture.content, "块锚点", mode);
            // The bigram hit keeps bigram highlights (no fallback needed).
            let mut options = SearchOptions::new(10);
            options.highlight_fields = vec![fixture.content];
            let result = index.search(&query, options.clone()).unwrap();
            assert_eq!(ids(&result), vec!["bigram"], "{encoding:?} {mode:?}");
            // Without the bigram block, the fallback finds and highlights the
            // single characters.
            let mut only_anchor = MemoryIndex::new(fixture.schema.clone());
            only_anchor
                .upsert(doc(&fixture, "anchor", "w1", text))
                .unwrap();
            let result = only_anchor.search(&query, options).unwrap();
            assert_eq!(ids(&result), vec!["anchor"], "{encoding:?} {mode:?}");
            assert_eq!(
                spans(&result.hits[0].highlights),
                expected,
                "{encoding:?} {mode:?}"
            );
            let external = only_anchor
                .highlight_values(&query, "anchor", fixture.content, &[text])
                .unwrap();
            assert_eq!(spans(&external), expected, "{encoding:?} {mode:?}");
            // On the full index the bigram block answers the clause, so no
            // fallback applies: the anchor block has no content highlight,
            // exactly as a search hit for it would carry.
            let external = index
                .highlight_values(&query, "anchor", fixture.content, &[text])
                .unwrap();
            assert!(external.is_empty(), "{encoding:?} {mode:?} {external:?}");
        }
    }
}

/// `highlight_values` decides the fallback over the whole index, like `search`:
/// in an OR query where another block answers the text clause, a block that
/// only matches through the other clause gets no content highlight in either.
#[test]
fn highlight_values_matches_search_for_or_queries() {
    let text = "😀块级锚固点";
    for encoding in [PositionEncoding::Utf16, PositionEncoding::Bytes] {
        let mut builder = Schema::builder().position_encoding(encoding);
        let workspace = builder.keyword("workspace", FieldOptions::indexed_stored());
        let content = builder.text("content", full_text(), FieldOptions::indexed_stored());
        let fixture = Fixture {
            schema: builder.build().unwrap(),
            workspace,
            content,
        };
        let mut index = MemoryIndex::new(fixture.schema.clone());
        index.upsert(doc(&fixture, "a", "plain", "块锚点")).unwrap();
        index.upsert(doc(&fixture, "b", "pinned", text)).unwrap();
        for mode in [SearchMode::Auto, SearchMode::Hybrid] {
            let query = Query::boolean(
                vec![],
                vec![
                    Query::text(fixture.content, "块锚点", mode),
                    Query::term(fixture.workspace, "pinned"),
                ],
                vec![],
            );
            let mut options = SearchOptions::new(10);
            options.highlight_fields = vec![fixture.content];
            let result = index.search(&query, options).unwrap();
            let mut found = ids(&result);
            found.sort();
            assert_eq!(found, vec!["a", "b"], "{encoding:?} {mode:?}");
            let hit = result.hits.iter().find(|hit| hit.id == "b").unwrap();
            assert!(hit.highlights.is_empty(), "{encoding:?} {mode:?}");
            let external = index
                .highlight_values(&query, "b", fixture.content, &[text])
                .unwrap();
            assert_eq!(external, hit.highlights, "{encoding:?} {mode:?}");
        }
    }
}

/// A highlighter built once per query highlights every document exactly like
/// `highlight_values`, in UTF-16 and bytes.
#[test]
fn highlighter_matches_highlight_values() {
    let texts = [
        ("sample", SAMPLE),
        ("plain", "plain quasar notes"),
        ("anchor", "😀块级锚固点"),
        ("mixed", "部署 cache 移动 deploy"),
    ];
    let mut queries = vec![
        ("quasar", SearchMode::Exact),
        ("qua", SearchMode::Auto),
        ("uasa", SearchMode::Hybrid),
        ("quasr", SearchMode::Auto),
        ("移动端同步", SearchMode::Hybrid),
        ("块锚点", SearchMode::Hybrid),
        ("块锚点", SearchMode::Auto),
        ("部署 cache", SearchMode::Hybrid),
    ];
    if cfg!(feature = "pinyin") {
        queries.extend([("yidong", SearchMode::Hybrid), ("ydd", SearchMode::Auto)]);
    }
    for encoding in [PositionEncoding::Utf16, PositionEncoding::Bytes] {
        let mut builder = Schema::builder().position_encoding(encoding);
        let workspace = builder.keyword("workspace", FieldOptions::indexed_stored());
        let content = builder.text("content", full_text(), FieldOptions::new().indexed());
        let fixture = Fixture {
            schema: builder.build().unwrap(),
            workspace,
            content,
        };
        let mut index = MemoryIndex::new(fixture.schema.clone());
        for (id, text) in texts {
            index.upsert(doc(&fixture, id, "w1", text)).unwrap();
        }
        for (q, mode) in &queries {
            let query = Query::boolean(
                vec![],
                vec![
                    Query::text(fixture.content, *q, *mode),
                    Query::term(fixture.workspace, "w2"),
                ],
                vec![],
            );
            let highlighter = index.highlighter(&query, &[fixture.content]).unwrap();
            for (id, text) in texts.iter().chain([&("missing", "")]) {
                let expected = index.highlight_values(&query, id, fixture.content, &[text]);
                let actual = highlighter.highlight_values(id, fixture.content, &[text]);
                assert_eq!(actual, expected, "{encoding:?} {q} {mode:?} {id}");
            }
            assert!(
                highlighter
                    .highlight_values("sample", fixture.content, &[])
                    .is_err()
            );
            assert!(
                highlighter
                    .highlight_values("sample", fixture.workspace, &["w1"])
                    .is_err(),
                "a field outside the highlighter is refused"
            );
        }
        let query = Query::text(fixture.content, "quasar", SearchMode::Auto);
        assert!(index.highlighter(&query, &[fixture.workspace]).is_err());
    }
}

#[test]
fn filtered_recall_and_highlights_ignore_other_workspaces() {
    let (mut index, t, g) = corpus();
    for n in 0..150 {
        let mut doc = Document::new(n.to_string());
        doc.add(t, format!("doa{n}")).add(g, "A");
        index.upsert(doc).unwrap();
    }
    for (term, mode) in [("doc", SearchMode::Auto), ("do", SearchMode::Hybrid)] {
        let q = Query::boolean(
            vec![Query::term(g, "B"), Query::text(t, term, mode)],
            vec![],
            vec![],
        );
        let mut options = SearchOptions::new(10);
        options.highlight_fields.push(t);
        let result = index.search(&q, options).unwrap();
        assert_eq!(result.total, 1);
        let hit = &result.hits[0];
        assert_eq!(hit.id, "B");
        assert!(!hit.highlights.is_empty());
        assert_eq!(
            index
                .highlight_values(&q, "B", t, &["块级评论锚点 target document"])
                .unwrap(),
            hit.highlights
        );
    }
}
