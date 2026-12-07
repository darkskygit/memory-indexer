//! Recall tables, prefix/fuzzy/substring/pinyin recall and ranking.

use std::collections::{BTreeMap, BTreeSet};

use super::*;
use crate::{CheckpointCodec, analysis::TermDomain};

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

/// Word orders that share trigrams and pinyin prefixes, cycled through one block.
fn edit_variant(step: usize) -> String {
    const WORDS: [&str; 6] = ["quasar", "quartz", "移动端", "同步", "affine", "desktop"];
    let rotate = step % WORDS.len();
    let swap = (step / WORDS.len()) % WORDS.len();
    let mut words = WORDS.to_vec();
    words.rotate_left(rotate);
    words.swap(0, swap);
    words.join(" ")
}

fn ngram_buckets(index: &TextIndex) -> BTreeMap<String, BTreeSet<String>> {
    index
        .recall
        .ngrams
        .iter()
        .map(|(gram, terms)| {
            (
                gram.to_string(),
                terms
                    .iter()
                    .filter(|term| {
                        !index.postings[TermDomain::Original][**term as usize].is_empty()
                    })
                    .map(|term| index.terms[*term as usize].to_string())
                    .collect(),
            )
        })
        .filter(|(_, terms): &(String, BTreeSet<String>)| !terms.is_empty())
        .collect()
}

/// Per-domain live prefix dictionaries as term strings. They must only ever
/// hold live terms, so no liveness filtering is applied here.
fn ordered_terms(index: &TextIndex) -> Vec<BTreeSet<String>> {
    index
        .recall
        .ordered
        .iter()
        .map(|(domain, ordered)| {
            ordered
                .iter()
                .map(|(term, id)| {
                    assert!(
                        !index.postings[domain][*id as usize].is_empty(),
                        "dead term {term} in prefix dictionary {domain:?}"
                    );
                    term.to_string()
                })
                .collect()
        })
        .collect()
}

#[test]
fn repeated_block_edits_keep_recall_tables_bounded() {
    let fixture = client_fixture();
    let mut index = MemoryIndex::new(fixture.schema.clone());
    index
        .upsert(doc(&fixture, "static", "w1", "quasar notes and 移动 sync"))
        .unwrap();
    for step in 0..36 {
        index
            .upsert(doc(&fixture, "block", "w1", &edit_variant(step)))
            .unwrap();
    }
    let warm = text_index(&index, fixture.content).recall.sizes();
    let fuzzy = Query::text(fixture.content, "quasr", SearchMode::Fuzzy);
    // Best of several rounds: the minimum is robust against other tests and
    // machine load running in parallel, a real regression still shows up.
    let time_fuzzy = |index: &MemoryIndex| {
        (0..7)
            .map(|_| {
                let started = std::time::Instant::now();
                for _ in 0..50 {
                    index.search(&fuzzy, SearchOptions::new(10)).unwrap();
                }
                started.elapsed()
            })
            .min()
            .unwrap_or_default()
    };
    let before = time_fuzzy(&index);
    for step in 0..10_000 {
        index
            .upsert(doc(&fixture, "block", "w1", &edit_variant(step)))
            .unwrap();
    }
    let after_sizes = text_index(&index, fixture.content).recall.sizes();
    assert_eq!(after_sizes, warm, "recall tables grew under repeated edits");
    let after = time_fuzzy(&index);
    assert!(
        after <= before * 3 + std::time::Duration::from_millis(5),
        "fuzzy latency regressed: {before:?} -> {after:?}"
    );
    // Recall tables are rebuilt from the live terms on restore.
    let checkpoint = index.checkpoint_with(CheckpointCodec::Raw).unwrap();
    let restored = MemoryIndex::from_checkpoint(fixture.schema.clone(), &checkpoint.bytes).unwrap();
    assert_eq!(
        ngram_buckets(text_index(&restored, fixture.content)),
        ngram_buckets(text_index(&index, fixture.content))
    );
}

#[test]
fn incremental_maintenance_matches_cold_rebuild() {
    let fixture = client_fixture();
    let mut incremental = MemoryIndex::new(fixture.schema.clone());
    let mut finals: BTreeMap<String, String> = BTreeMap::new();
    for step in 0..10_000usize {
        let block = format!("block-{}", step % 7);
        match step % 11 {
            // Periodic deletes of a block that is re-created later.
            10 => {
                incremental.delete(&block);
                finals.remove(&block);
            }
            _ => {
                let text = format!("{} {}", edit_variant(step), step % 13);
                incremental
                    .upsert(doc(&fixture, &block, "w1", &text))
                    .unwrap();
                finals.insert(block, text);
            }
        }
    }
    let mut cold = MemoryIndex::new(fixture.schema.clone());
    for (id, text) in &finals {
        cold.upsert(doc(&fixture, id, "w1", text)).unwrap();
    }
    let queries = [
        "quasar",
        "quasr",
        "qua",
        "uasa",
        "移动端",
        "同步",
        "yidong",
        "tb",
        "affi",
        "desk",
        "quartz desktop",
        "7",
    ];
    let compare = |incremental: &MemoryIndex, label: &str| {
        for query in queries {
            let left = search(incremental, &fixture, query);
            let right = search(&cold, &fixture, query);
            assert_eq!(ids(&left), ids(&right), "{label}: hits for {query}");
            for (a, b) in left.hits.iter().zip(&right.hits) {
                assert!(
                    (a.score - b.score).abs() < 1e-4,
                    "{label}: score for {query}"
                );
                assert_eq!(
                    a.highlights, b.highlights,
                    "{label}: highlights for {query}"
                );
            }
        }
    };
    compare(&incremental, "before optimize");
    let live = text_index(&incremental, fixture.content);
    let cold_text = text_index(&cold, fixture.content);
    assert_eq!(ngram_buckets(live), ngram_buckets(cold_text));
    assert_eq!(ordered_terms(live), ordered_terms(cold_text));

    let removed = incremental.optimize();
    assert_eq!(incremental.dead_term_count(), 0);
    let _ = removed;
    let live = text_index(&incremental, fixture.content);
    assert_eq!(live.recall.sizes(), cold_text.recall.sizes());
    assert_eq!(live.terms.len(), cold_text.terms.len());
    assert_eq!(ngram_buckets(live), ngram_buckets(cold_text));
    compare(&incremental, "after optimize");
}

#[test]
fn disabled_options_build_no_extra_tables() {
    let fixture = fixture(TextOptions::multilingual(), FieldOptions::indexed_stored());
    let mut index = MemoryIndex::new(fixture.schema.clone());
    for step in 0..50 {
        index
            .upsert(doc(
                &fixture,
                &format!("b{step}"),
                "w1",
                &edit_variant(step),
            ))
            .unwrap();
    }
    let text = text_index(&index, fixture.content);
    assert!(text.recall.ngrams.is_empty());
    assert!(text.recall.ngram_registered.is_empty());
    assert!(
        text.recall
            .ordered
            .values()
            .all(|ordered| ordered.is_empty())
    );
    assert!(text.doc_states.iter().flatten().all(|state| {
        state
            .values
            .iter()
            .all(|value| value.positions.is_empty() && value.derived.is_empty())
    }));
    let result = index
        .search(
            &Query::text(fixture.content, "quasar", SearchMode::Auto),
            SearchOptions::new(100),
        )
        .unwrap();
    assert_eq!(result.total, 50);
}

/// Dictionary-free mode: every Han syllable starts some derived pinyin term
/// (jieba mode keeps its word-level behaviour).
#[cfg(all(feature = "pinyin", not(feature = "chinese-jieba")))]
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

/// Fable repro: a deleted exact term must not short-circuit fuzzy recall.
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

/// Fable repro: thousands of dead prefix-sharing terms must not exhaust prefix
/// expansion; the live dictionary only ever holds live terms.
#[test]
fn dead_terms_do_not_consume_prefix_expansion() {
    let fixture = client_fixture();
    let mut incremental = MemoryIndex::new(fixture.schema.clone());
    let mut cold = MemoryIndex::new(fixture.schema.clone());
    for n in 0..8_300usize {
        let suffix: String = (0..4)
            .map(|k| (b'a' + ((n / 26usize.pow(k)) % 26) as u8) as char)
            .collect();
        incremental
            .upsert(doc(&fixture, "old", "w", &format!("pra{suffix}")))
            .unwrap();
    }
    incremental.delete("old");
    for index in [&mut incremental, &mut cold] {
        index.upsert(doc(&fixture, "live", "w", "przebra")).unwrap();
    }
    assert_eq!(ids(&search(&cold, &fixture, "pr")), vec!["live"]);
    assert_eq!(
        ids(&search(&incremental, &fixture, "pr")),
        ids(&search(&cold, &fixture, "pr"))
    );
    let live = text_index(&incremental, fixture.content);
    let rebuilt = text_index(&cold, fixture.content);
    assert_eq!(ordered_terms(live), ordered_terms(rebuilt));
    assert!(incremental.dead_term_count() >= 8_000);
    incremental.optimize();
    assert_eq!(
        ids(&search(&incremental, &fixture, "pr")),
        ids(&search(&cold, &fixture, "pr"))
    );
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

/// Dictionary-free pinyin: without prefix expansion the exact bigram/unigram
/// pinyin postings are kept; with it, sliding windows add in-sentence word
/// recall. Both keep exact syllable-pair queries working.
#[cfg(all(feature = "pinyin", not(feature = "chinese-jieba")))]
#[test]
fn dictionary_free_pinyin_with_and_without_prefix() {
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

#[cfg(not(feature = "chinese-jieba"))]
fn ranked(index: &MemoryIndex, fixture: &Fixture, query: &str, mode: SearchMode) -> Vec<String> {
    ids(&index
        .search(
            &Query::text(fixture.content, query, mode),
            SearchOptions::new(10),
        )
        .unwrap())
}

/// Dictionary-free ranking: a compact ordered cluster covering the query beats
/// blocks that only contain overlapping query bigrams elsewhere.
#[cfg(not(feature = "chinese-jieba"))]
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

/// Dictionary-free last resort: when the query bigrams never co-occur, single
/// character postings still find the block, ranked by clustering.
#[cfg(not(feature = "chinese-jieba"))]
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
#[cfg(all(feature = "pinyin", not(feature = "chinese-jieba")))]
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
