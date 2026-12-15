use super::*;

#[test]
fn scalar_lists_index_every_value_and_unlink_on_replacement() {
    let mut b = Schema::builder();
    let n = b.i64("n", FieldOptions::indexed_stored().multi_value());
    let flag = b.bool("flag", FieldOptions::new().indexed().multi_value());
    let schema = b.build().unwrap();
    let mut index = MemoryIndex::new(schema.clone());
    let mut d = Document::new("d");
    d.add(n, 1i64)
        .add(n, 2i64)
        .add(n, 1i64)
        .add(flag, true)
        .add(flag, false);
    index.upsert(d).unwrap();
    let queries = [
        Query::term(n, 2i64),
        Query::term(flag, false),
        Query::term(n, 1i64),
        Query::term(flag, true),
    ];
    let counts = |index: &MemoryIndex| {
        queries
            .each_ref()
            .map(|q| index.search(q, SearchOptions::new(0)).unwrap().total)
    };
    assert_eq!(counts(&index), [1; 4]);
    let mut index =
        MemoryIndex::from_checkpoint(schema.clone(), &index.checkpoint().unwrap().bytes).unwrap();
    assert_eq!(counts(&index), [1; 4]);
    let mut d = Document::new("d");
    d.add(n, 2i64).add(flag, false);
    index.upsert(d).unwrap();
    index.optimize();
    assert_eq!(counts(&index), [1, 1, 0, 0]);
    assert!(index.delete("d"));
    index.upsert(Document::new("e")).unwrap();
    assert_eq!(counts(&index), [0; 4]);
}

#[test]
fn schema_deserialization_checks_identity() {
    let (index, _, _) = corpus();
    let schema = index.schema();
    let value = serde_json::to_value(schema).unwrap();
    assert_eq!(
        serde_json::from_value::<Schema>(value.clone())
            .unwrap()
            .fingerprint(),
        schema.fingerprint()
    );
    for (key, bad) in [
        ("name", serde_json::json!("renamed")),
        ("id", serde_json::json!(1)),
    ] {
        let mut changed = value.clone();
        changed["fields"][0][key] = bad;
        assert!(serde_json::from_value::<Schema>(changed).is_err());
    }
}
