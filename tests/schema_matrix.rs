#[path = "../benches/support/mod.rs"]
mod support;

use memory_indexer::{FieldType, MemoryIndex, Query, SearchMode, SearchOptions, Sort, Value};

#[test]
fn mixed_fields_survive_replacement_slot_reuse_and_restore() {
    const ROWS: usize = 105;
    for (width, stride) in [(1, 1), (4, 1), (17, 5), (64, 3)] {
        let schema = support::schema(width);
        let mut index = MemoryIndex::new(schema.clone());
        for row in 0..ROWS {
            index.upsert(support::document(&schema, row, 1)).unwrap();
        }
        let documents: Vec<_> = (0..ROWS)
            .map(|row| support::document(&schema, row, stride))
            .collect();
        for doc in documents.iter().step_by(2) {
            assert!(index.delete(&doc.id));
        }
        for doc in &documents {
            index.upsert(doc.clone()).unwrap();
        }
        let verify = |index: &MemoryIndex| {
            for field in schema.fields() {
                let needle = match field.field_type {
                    FieldType::Text(_) => Value::from("全文搜索"),
                    FieldType::Keyword => Value::from("group0"),
                    FieldType::I64 => Value::from(0_i64),
                    FieldType::Bool => Value::from(true),
                };
                let query = match (&field.field_type, &needle) {
                    (FieldType::Text(_), Value::String(text)) => {
                        Query::text(field.id, text, SearchMode::Exact)
                    }
                    _ => Query::term(field.id, needle.clone()),
                };
                // The text values in this corpus are disjoint. A scan of source
                // values gives the expected IDs without reproducing tokenization.
                let mut expected: Vec<_> = documents
                    .iter()
                    .filter(|doc| {
                        doc.fields
                            .iter()
                            .any(|(id, values)| *id == field.id && values.contains(&needle))
                    })
                    .map(|doc| doc.id.clone())
                    .collect();
                expected.sort();
                let mut options = SearchOptions::new(ROWS);
                options.sort = vec![Sort::DocumentId];
                let result = index.search(&query, options).unwrap();
                let actual: Vec<_> = result.hits.into_iter().map(|hit| hit.id).collect();
                assert_eq!(
                    actual, expected,
                    "width={width} stride={stride} field={}",
                    field.name
                );
            }
        };
        verify(&index);
        index.optimize();
        verify(&index);
        let snapshot = index.checkpoint().unwrap();
        verify(&MemoryIndex::from_checkpoint(schema.clone(), &snapshot.bytes).unwrap());
    }
}
