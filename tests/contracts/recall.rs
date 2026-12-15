//! Recall tables, prefix/fuzzy/substring/pinyin recall and ranking.

use super::*;

#[test]
fn symbol_tokens_rank_before_bare_letters() {
    let (fixture, index) = semantic_index();
    let result = search(&index, &fixture, "C#");
    let order = ids(&result);
    let sample = order.iter().position(|id| id == "sample");
    let language = order.iter().position(|id| id == "c-language");
    assert_eq!(sample, Some(0), "{order:?}");
    assert!(language.is_none_or(|language| language > 0), "{order:?}");
    // The bare letter still finds both.
    let bare = ids(&search(&index, &fixture, "c"));
    assert!(bare.contains(&"sample".to_string()) && bare.contains(&"c-language".to_string()));
}

#[test]
fn phrase_order_ranks_literal_match_first() {
    let (fixture, index) = semantic_index();
    let result = search(&index, &fixture, "red blue green");
    assert_eq!(ids(&result), vec!["ordered", "reversed"]);
    assert!(result.hits[0].score > result.hits[1].score);
    let reversed = search(&index, &fixture, "blue green red");
    assert_eq!(ids(&reversed), vec!["reversed", "ordered"]);
    assert!(reversed.hits[0].score > reversed.hits[1].score);
}

/// Every Han syllable starts some derived pinyin term.
#[cfg(feature = "pinyin")]
#[test]
fn every_syllable_starts_a_pinyin_match() {
    let fixture = client_fixture();
    let mut index = MemoryIndex::new(fixture.schema.clone());
    index
        .upsert(doc(&fixture, "hello", "w1", "你好世界"))
        .unwrap();
    index
        .upsert(doc(&fixture, "lone", "w1", "好 friend"))
        .unwrap();
    for query in ["nihao", "hao", "shi", "jie", "nhsj", "sj", "j"] {
        assert!(
            ids(&search(&index, &fixture, query)).contains(&"hello".to_string()),
            "{query}"
        );
    }
    assert!(ids(&search(&index, &fixture, "hao")).contains(&"lone".to_string()));
}

/// Long terms that share many n-grams with the query (here: words glued
/// together without spaces) must not crowd the real near-miss out of the
/// fuzzy shortlist.
#[test]
fn fuzzy_recall_survives_many_longer_ngram_neighbours() {
    let fixture = client_fixture();
    let mut index = MemoryIndex::new(fixture.schema.clone());
    let words = ["quasar", "workspace", "editor", "rust", "affine", "c#"];
    let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
    for id in 0..2_000 {
        let mut text = String::new();
        for _ in 0..8 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            text.push_str(words[(state % words.len() as u64) as usize]);
            if !state.is_multiple_of(3) {
                text.push(' ');
            }
        }
        index
            .upsert(doc(&fixture, &format!("d{id}"), "w1", &text))
            .unwrap();
    }
    let total = |query: &str, mode: SearchMode| {
        index
            .search(
                &Query::text(fixture.content, query, mode),
                SearchOptions::new(1),
            )
            .unwrap()
            .total
    };
    let exact = total("quasar", SearchMode::Exact);
    assert!(exact > 0);
    assert!(total("quasr", SearchMode::Fuzzy) >= exact);
    assert!(total("quasr", SearchMode::Auto) >= exact);
}

#[test]
fn substring_recall_is_not_capped_before_filters() {
    let fixture = client_fixture();
    let mut index = MemoryIndex::new(fixture.schema.clone());
    // 80 distinct equal-length terms containing `uasa`; only the
    // lexicographically last one lives in the filtered page.
    let suffix = |n: usize| -> String {
        (0..3)
            .map(|k| (b'a' + ((n / 26usize.pow(k)) % 26) as u8) as char)
            .rev()
            .collect()
    };
    for n in 0..80 {
        let page = if n == 79 { "target" } else { "other" };
        index
            .upsert(doc(
                &fixture,
                &format!("b{n}"),
                page,
                &format!("luasa{}", suffix(n)),
            ))
            .unwrap();
    }
    let query = Query::boolean(
        vec![
            Query::term(fixture.workspace, "target"),
            Query::text(fixture.content, "uasa", SearchMode::Auto),
        ],
        vec![],
        vec![],
    );
    let mut options = SearchOptions::new(10);
    options.highlight_fields = vec![fixture.content];
    let result = index.search(&query, options).unwrap();
    assert_eq!(ids(&result), vec!["b79"]);
    assert_eq!(spans(&result.hits[0].highlights), vec![(1, 5)]);
}

/// A deleted exact term must not short-circuit fuzzy recall.
#[test]
fn deleted_exact_term_does_not_hide_fuzzy_matches() {
    let fixture = client_fixture();
    let mut incremental = MemoryIndex::new(fixture.schema.clone());
    let mut cold = MemoryIndex::new(fixture.schema.clone());
    incremental.upsert(doc(&fixture, "old", "w", "a")).unwrap();
    incremental.delete("old");
    for index in [&mut incremental, &mut cold] {
        index.upsert(doc(&fixture, "live", "w", "ab")).unwrap();
    }
    let lookup = |index: &MemoryIndex| {
        ids(&index
            .search(
                &Query::text(fixture.content, "a", SearchMode::Fuzzy),
                SearchOptions::new(10),
            )
            .unwrap())
    };
    assert_eq!(lookup(&cold), vec!["live"]);
    assert_eq!(lookup(&incremental), lookup(&cold));
}

#[test]
fn hybrid_mode_keeps_prefix_and_pinyin_beside_exact_hits() {
    let fixture = client_fixture();
    let mut index = MemoryIndex::new(fixture.schema.clone());
    for (id, text) in [
        ("exact", "doc notes"),
        ("prefix", "document draft"),
        ("can", "can opener"),
        ("pinyin", "参考资料"),
    ] {
        index.upsert(doc(&fixture, id, "w1", text)).unwrap();
    }
    let run = |query: &str, mode: SearchMode| {
        ids(&index
            .search(
                &Query::text(fixture.content, query, mode),
                SearchOptions::new(10),
            )
            .unwrap())
    };
    // Auto stops at the exact hit; Hybrid ranks it first and keeps the rest.
    assert_eq!(run("doc", SearchMode::Auto), vec!["exact"]);
    assert_eq!(run("doc", SearchMode::Hybrid), vec!["exact", "prefix"]);
    let can = run("can", SearchMode::Hybrid);
    assert_eq!(can.first().map(String::as_str), Some("can"));
    if cfg!(feature = "pinyin") {
        assert!(can.contains(&"pinyin".to_string()), "{can:?}");
    }
}

#[cfg(feature = "pinyin")]
#[test]
fn pinyin_finds_words_inside_long_unpunctuated_sentences() {
    let fixture = client_fixture();
    let mut index = MemoryIndex::new(fixture.schema.clone());
    let sentence = "我们正在开发一个全新的移动客户端用于离线同步和团队协作功能";
    index.upsert(doc(&fixture, "long", "w1", sentence)).unwrap();
    let start = sentence[..sentence.find("客户端").unwrap()]
        .encode_utf16()
        .count() as u32;
    for query in ["kehuduan", "khd", "kehud"] {
        let result = search(&index, &fixture, query);
        assert_eq!(ids(&result), vec!["long"], "{query}");
        assert_eq!(
            spans(&result.hits[0].highlights),
            vec![(start, start + 3)],
            "{query}"
        );
    }
}

/// Without prefix expansion the exact bigram/unigram
/// pinyin postings are kept; with it, sliding windows add in-sentence word
/// recall. Both keep exact syllable-pair queries working.
#[cfg(feature = "pinyin")]
#[test]
fn pinyin_with_and_without_prefix() {
    for prefix in [false, true] {
        let mut text = TextOptions::multilingual().with_pinyin().with_positions();
        if prefix {
            text = text.with_prefix();
        }
        let fixture = fixture(text, FieldOptions::indexed_stored());
        let mut index = MemoryIndex::new(fixture.schema.clone());
        index
            .upsert(doc(&fixture, "live", "w1", "我们开发客户端用于移动搜索"))
            .unwrap();
        let total = |query: &str| {
            index
                .search(
                    &Query::text(fixture.content, query, SearchMode::Pinyin),
                    SearchOptions::new(10),
                )
                .unwrap()
                .total
        };
        for query in ["kaifa", "kf", "kehu", "kh", "yidong"] {
            assert_eq!(total(query), 1, "prefix={prefix} {query}");
        }
        if prefix {
            for query in ["kehuduan", "khd"] {
                assert_eq!(total(query), 1, "prefix={prefix} {query}");
            }
        }
    }
}

fn ranked(index: &MemoryIndex, fixture: &Fixture, query: &str, mode: SearchMode) -> Vec<String> {
    ids(&index
        .search(
            &Query::text(fixture.content, query, mode),
            SearchOptions::new(10),
        )
        .unwrap())
}

/// A compact ordered cluster covering the query beats
/// blocks that only contain overlapping query bigrams elsewhere.
#[test]
fn compact_clusters_outrank_scattered_bigrams() {
    let fixture = client_fixture();
    let mut index = MemoryIndex::new(fixture.schema.clone());
    for (id, text) in [
        ("sync-engine", "移动端同步引擎"),
        ("decoy-sync", "移动电源支持自动同步本地时钟"),
        ("kb-search", "本地知识库全文检索"),
        ("decoy-kb", "知识图谱与数据库检索"),
    ] {
        index.upsert(doc(&fixture, id, "w1", text)).unwrap();
    }
    for mode in [SearchMode::Auto, SearchMode::Hybrid] {
        let sync = ranked(&index, &fixture, "移动同步", mode);
        assert_eq!(
            sync.first().map(String::as_str),
            Some("sync-engine"),
            "{mode:?} {sync:?}"
        );
        let kb = ranked(&index, &fixture, "知识库检索", mode);
        assert_eq!(
            kb.first().map(String::as_str),
            Some("kb-search"),
            "{mode:?} {kb:?}"
        );
    }
}

/// When the query bigrams never co-occur, single
/// character postings still find the block, ranked by clustering.
#[test]
fn han_unigram_fallback_finds_split_words() {
    let fixture = client_fixture();
    let mut index = MemoryIndex::new(fixture.schema.clone());
    for (id, text) in [
        ("anchor", "块级评论锚点"),
        ("decoy", "代码块与定点数"),
        ("other", "离线同步"),
    ] {
        index.upsert(doc(&fixture, id, "w1", text)).unwrap();
    }
    for mode in [SearchMode::Auto, SearchMode::Hybrid] {
        let hits = ranked(&index, &fixture, "块锚点", mode);
        assert_eq!(
            hits.first().map(String::as_str),
            Some("anchor"),
            "{mode:?} {hits:?}"
        );
        assert!(!hits.contains(&"other".to_string()), "{hits:?}");
    }
    // Exact mode never falls back.
    assert!(ranked(&index, &fixture, "块锚点", SearchMode::Exact).is_empty());
}

/// Several prefix expansions of one query token (polyphone readings) count once
/// per document, so a block with many readings does not outrank a true match.
#[cfg(feature = "pinyin")]
#[test]
fn polyphone_expansions_take_the_best_not_the_sum() {
    let fixture = client_fixture();
    let mut index = MemoryIndex::new(fixture.schema.clone());
    for (id, text) in [("sync", "移动端同步"), ("decoy", "迁移的灰度")] {
        index.upsert(doc(&fixture, id, "w1", text)).unwrap();
    }
    let hits = ranked(&index, &fixture, "yid", SearchMode::Hybrid);
    assert_eq!(hits.first().map(String::as_str), Some("sync"), "{hits:?}");
}

#[test]
fn boolean_permutations_select_the_same_documents_for_reads_and_writes() {
    for reverse in [false, true] {
        let (mut index, t, g) = corpus();
        let mut clauses = vec![
            Query::text(t, "块锚点", SearchMode::Auto),
            Query::text(t, "target", SearchMode::Exact),
        ];
        let mut exclusions = vec![clauses[0].clone(), Query::text(t, "doc", SearchMode::Exact)];
        if reverse {
            exclusions.reverse();
            clauses.reverse();
        }
        let must = Query::boolean(clauses, vec![], vec![]);
        let exclude = Query::boolean(vec![Query::All], vec![], exclusions);
        assert_eq!(
            index.search(&must, SearchOptions::new(10)).unwrap().total,
            0
        );
        let remaining = index.search(&exclude, SearchOptions::new(10)).unwrap();
        assert_eq!(remaining.total, 1);
        assert_eq!(remaining.hits[0].id, "B");
        assert_eq!(
            index
                .aggregate(
                    &must,
                    TermsAggregation {
                        field: g,
                        limit: 10,
                        offset: 0,
                        top_hits: None
                    }
                )
                .unwrap()
                .total,
            0
        );
        assert_eq!(index.delete_by_query(&must).unwrap(), 0);
        assert_eq!(index.replace_by_query(&must, vec![]).unwrap().deleted, 0);
        assert_eq!(index.len(), 2);
    }
}

#[test]
fn han_fallback_crosses_machine_word_boundaries() {
    let (mut index, t, _) = corpus();
    let mut d = Document::new("long");
    d.add(t, "云 雨 ".repeat(66));
    index.upsert(d).unwrap();
    for len in [64, 65, 66] {
        let q = Query::text(t, "云".repeat(len), SearchMode::Auto);
        assert_eq!(index.search(&q, SearchOptions::new(1)).unwrap().total, 1);
    }
}

#[test]
fn fuzzy_budget_is_local_to_the_filter() {
    let mut builder = Schema::builder();
    let field = builder.text(
        "name",
        TextOptions::multilingual().with_fuzzy(),
        FieldOptions::new().indexed(),
    );
    let active = builder.bool("active", FieldOptions::new().indexed());
    let mut index = MemoryIndex::new(builder.build().unwrap());
    for i in 0..100 {
        let mut d = Document::new(i.to_string());
        d.add(field, format!("search{i:02}")).add(active, i == 99);
        index.upsert(d).unwrap();
    }
    let query = Query::boolean(
        vec![
            Query::term(active, true),
            Query::text(field, "searchzz", SearchMode::Fuzzy),
        ],
        vec![],
        vec![],
    );
    let result = index.search(&query, SearchOptions::new(1)).unwrap();
    assert_eq!(result.total, 1);
    assert_eq!(result.hits[0].id, "99");
}
