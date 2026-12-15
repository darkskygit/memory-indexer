use crate::CheckpointCodec;
use crate::{
    FieldOptions, MemoryIndex, Schema,
    analysis::TermDomain,
    fixtures::*,
    index::{FieldIndex, TextIndex},
};

/// A checkpoint whose occupied slot is missing from the live set is refused:
/// search would skip the document while `highlight_values` (through its
/// external id) would still read it.
#[test]
fn checkpoint_rejects_occupied_slot_outside_live_docs() {
    let (fixture, mut index) = semantic_index();
    let doc = index.state.live_docs.min().unwrap();
    index.state.live_docs.remove(doc);
    for codec in [CheckpointCodec::Raw, CheckpointCodec::Auto] {
        let bytes = index.checkpoint_with(codec).unwrap().bytes;
        let error = MemoryIndex::from_checkpoint(fixture.schema.clone(), &bytes)
            .err()
            .map(|error| error.to_string())
            .unwrap_or_default();
        assert!(
            error.contains("occupied document slots do not match live documents"),
            "{codec:?}: {error}"
        );
    }
}

type Corrupt = fn(&mut MemoryIndex, &Fixture);

fn text_mut<'a>(index: &'a mut MemoryIndex, fixture: &Fixture) -> &'a mut TextIndex {
    match &mut index.state.fields[fixture.content.index()] {
        FieldIndex::Text(index) => index,
        _ => unreachable!("content is a text field"),
    }
}

/// Corrupt the state before encoding so the checksum remains valid.
fn restore_corrupted(corrupt: Corrupt) -> crate::Result<MemoryIndex> {
    let (fixture, mut index) = semantic_index();
    corrupt(&mut index, &fixture);
    let checkpoint = index.checkpoint_with(CheckpointCodec::Raw).unwrap();
    MemoryIndex::from_checkpoint(fixture.schema, &checkpoint.bytes)
}

#[test]
fn structurally_inconsistent_checkpoints_are_rejected() {
    let cases: [(&str, Corrupt); 3] = [
        ("text term without postings", |index, fixture| {
            text_mut(index, fixture).terms.push("ghost".into());
        }),
        (
            "keyword value without postings",
            |index, fixture| match &mut index.state.fields[fixture.workspace.index()] {
                FieldIndex::Keyword(keyword) => keyword.values.push("ghost".into()),
                _ => unreachable!("workspace is a keyword field"),
            },
        ),
        ("free slot in use", |index, _| {
            let live = index.state.live_docs.min().unwrap_or_default();
            index.state.documents.free.push(live);
        }),
    ];
    for (name, corrupt) in cases {
        let result = restore_corrupted(corrupt);
        assert!(
            matches!(result, Err(crate::Error::InvalidCheckpoint(_))),
            "{name}: {:?}",
            result.err()
        );
    }
}

#[test]
fn inconsistent_text_state_is_rejected() {
    let cases: [(&str, Corrupt); 4] = [
        ("wrong total", |index, fixture| {
            text_mut(index, fixture).total_lengths[TermDomain::Original] += 1
        }),
        ("wrong field length", |index, fixture| {
            text_mut(index, fixture).field_lengths[0][TermDomain::Original] += 1
        }),
        ("text posting out of range", |index, fixture| {
            let postings = &mut text_mut(index, fixture).postings[TermDomain::Original];
            for posting in postings.iter_mut().flatten() {
                posting.doc = u32::MAX;
            }
        }),
        ("text state with unknown term", |index, fixture| {
            for state in text_mut(index, fixture).doc_states.iter_mut().flatten() {
                for entry in &mut state.terms {
                    entry.term = u32::MAX;
                }
                for value in &mut state.values {
                    for entry in &mut value.positions {
                        entry.term = u32::MAX;
                    }
                }
            }
        }),
    ];
    for (name, corrupt) in cases {
        assert!(
            matches!(
                restore_corrupted(corrupt),
                Err(crate::Error::InvalidCheckpoint(_))
            ),
            "{name}"
        );
    }
}

#[test]
fn scalar_list_schema_requires_multivalue_postings() {
    let mut builder = Schema::builder();
    let id = builder.i64("numbers", FieldOptions::new().indexed().multi_value());
    let schema = builder.build().unwrap();
    let mut index = MemoryIndex::new(schema.clone());
    let mut field = schema.field(id).unwrap().clone();
    field.options.multi_value = false;
    index.state.fields[id.index()] = FieldIndex::new(&field);
    let bytes = index.checkpoint().unwrap().bytes;
    assert!(
        matches!(MemoryIndex::from_checkpoint(schema,&bytes),Err(crate::Error::InvalidCheckpoint(message)) if message.contains("rebuild required"))
    );
}
