//! Batch mutations and maintenance counters.

use super::*;

#[test]
fn replace_by_query_is_atomic_per_page() {
    let fixture = client_fixture();
    let mut index = MemoryIndex::new(fixture.schema.clone());
    for (id, workspace) in [
        ("p1/b1", "page-1"),
        ("p1/b2", "page-1"),
        ("p2/b1", "page-2"),
    ] {
        index
            .upsert(doc(&fixture, id, workspace, "original text"))
            .unwrap();
    }
    let sequence = index.change_sequence();
    let page = Query::term(fixture.workspace, "page-1");
    let result = index
        .replace_by_query(
            &page,
            vec![
                doc(&fixture, "p1/b2", "page-1", "edited text"),
                doc(&fixture, "p1/b3", "page-1", "new block"),
            ],
        )
        .unwrap();
    assert_eq!((result.upserted, result.deleted), (2, 1));
    assert_eq!(index.change_sequence(), sequence + 1);
    let mut remaining = ids(&index.search(&page, SearchOptions::new(10)).unwrap());
    remaining.sort();
    assert_eq!(remaining, vec!["p1/b2", "p1/b3"]);
    // Invalid replacement leaves the index untouched.
    let mut invalid = Document::new("");
    invalid.add(fixture.content, "x");
    assert!(index.replace_by_query(&page, vec![invalid]).is_err());
    assert_eq!(index.change_sequence(), sequence + 1);
    assert_eq!(index.len(), 3);
}

#[test]
fn maintenance_counters_track_dead_terms_and_memory() {
    let fixture = client_fixture();
    let mut index = MemoryIndex::new(fixture.schema.clone());
    let empty = index.memory_usage_bytes();
    for step in 0..200 {
        index
            .upsert(doc(
                &fixture,
                &format!("b{step}"),
                "w1",
                &format!("term{step} shared"),
            ))
            .unwrap();
    }
    let filled = index.memory_usage_bytes();
    assert!(filled > empty);
    assert_eq!(index.dead_term_count(), 0);
    for step in 0..100 {
        index.delete(&format!("b{step}"));
    }
    assert!(index.dead_term_count() >= 100);
    let result = index.optimize();
    assert!(result.removed_terms >= 100);
    assert_eq!(index.dead_term_count(), 0);
    assert!(index.memory_usage_bytes() < filled);
}

#[test]
fn memory_index_is_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<MemoryIndex>();
}

#[test]
fn replacement_rejects_collisions_before_deleting_anything() {
    let (mut index, _, g) = corpus();
    let scope = Query::term(g, "A");
    let sequence = index.change_sequence();
    for docs in [
        vec![Document::new("B")],
        vec![Document::new("new"), Document::new("new")],
    ] {
        assert!(index.replace_by_query(&scope, docs).is_err());
        assert_eq!(index.change_sequence(), sequence);
        assert_eq!(index.len(), 2);
        assert_eq!(
            index.search(&scope, SearchOptions::new(0)).unwrap().total,
            1
        );
    }
}
