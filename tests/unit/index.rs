#[path = "index/restore.rs"]
mod restore;
use std::collections::{BTreeMap, BTreeSet};

use super::TextIndex;
use crate::{
    CheckpointCodec, FieldOptions, MemoryIndex, Query, SearchMode, SearchOptions, TextOptions,
    analysis::TermDomain, fixtures::*,
};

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
        .lexicon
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

fn ordered_terms(index: &TextIndex) -> Vec<BTreeSet<String>> {
    index
        .lexicon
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
    let warm = index
        .state
        .text_index(fixture.content)
        .unwrap()
        .lexicon
        .sizes();
    for step in 0..10_000 {
        index
            .upsert(doc(&fixture, "block", "w1", &edit_variant(step)))
            .unwrap();
    }
    let after_sizes = index
        .state
        .text_index(fixture.content)
        .unwrap()
        .lexicon
        .sizes();
    assert_eq!(after_sizes, warm, "recall tables grew under repeated edits");
    // Recall tables are rebuilt from the live terms on restore.
    let checkpoint = index.checkpoint_with(CheckpointCodec::Raw).unwrap();
    let restored = MemoryIndex::from_checkpoint(fixture.schema.clone(), &checkpoint.bytes).unwrap();
    assert_eq!(
        ngram_buckets(restored.state.text_index(fixture.content).unwrap()),
        ngram_buckets(index.state.text_index(fixture.content).unwrap())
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
    let live = incremental.state.text_index(fixture.content).unwrap();
    let cold_text = cold.state.text_index(fixture.content).unwrap();
    assert_eq!(ngram_buckets(live), ngram_buckets(cold_text));
    assert_eq!(ordered_terms(live), ordered_terms(cold_text));

    incremental.optimize();
    assert_eq!(incremental.dead_term_count(), 0);
    let live = incremental.state.text_index(fixture.content).unwrap();
    assert_eq!(live.lexicon.sizes(), cold_text.lexicon.sizes());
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
    let text = index.state.text_index(fixture.content).unwrap();
    assert!(text.lexicon.ngrams.is_empty());
    assert!(text.lexicon.ngram_registered.is_empty());
    assert!(
        text.lexicon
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

#[test]
fn prefix_dictionary_contains_only_live_terms() {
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
    let live = incremental.state.text_index(fixture.content).unwrap();
    let rebuilt = cold.state.text_index(fixture.content).unwrap();
    assert_eq!(ordered_terms(live), ordered_terms(rebuilt));
    assert!(incremental.dead_term_count() >= 8_000);
    incremental.optimize();
    assert_eq!(
        ids(&search(&incremental, &fixture, "pr")),
        ids(&search(&cold, &fixture, "pr"))
    );
}
