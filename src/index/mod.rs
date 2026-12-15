mod field;
mod lexicon;
mod maintenance;
mod mutation;
mod prepare;
mod scalar;
mod store;
#[cfg(test)]
#[path = "../../tests/unit/index.rs"]
mod tests;
mod text;
mod value;

use std::collections::HashSet;

use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use crate::{FieldId, Schema, Value};

pub(crate) use field::FieldIndex;
pub use maintenance::OptimizeResult;
pub use mutation::{BatchResult, Mutation, MutationResult};
use prepare::PreparedField;
use store::DocumentStore;
pub(crate) use text::{TextDocState, TextIndex};

pub(crate) type DocId = u32;
pub(crate) type TermId = u32;

/// Everything an index holds besides its schema; the checkpoint payload.
#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct IndexState {
    documents: DocumentStore,
    fields: Vec<FieldIndex>,
    live_docs: RoaringBitmap,
    pub(crate) change_sequence: u64,
    pub(crate) persisted_sequence: u64,
}

impl IndexState {
    pub(crate) fn live_docs(&self) -> &RoaringBitmap {
        &self.live_docs
    }

    pub(crate) fn slot_count(&self) -> usize {
        self.documents.slots.len()
    }

    pub(crate) fn doc_id(&self, id: &str) -> Option<DocId> {
        self.documents.external_ids.get(id).copied()
    }

    pub(crate) fn new(schema: &Schema) -> Self {
        Self {
            documents: DocumentStore::default(),
            fields: schema.fields().iter().map(FieldIndex::new).collect(),
            live_docs: RoaringBitmap::new(),
            change_sequence: 0,
            persisted_sequence: 0,
        }
    }

    pub(crate) fn memory_usage_bytes(&self) -> usize {
        self.documents.memory_usage_bytes()
            + self.live_docs.serialized_size()
            + self.fields.capacity() * std::mem::size_of::<FieldIndex>()
            + self
                .fields
                .iter()
                .map(FieldIndex::memory_usage_bytes)
                .sum::<usize>()
    }

    #[inline]
    pub(crate) fn external_id(&self, doc: DocId) -> Option<&str> {
        self.documents
            .slot(doc)
            .map(|slot| slot.external_id.as_str())
    }

    pub(crate) fn stored_values(&self, doc: DocId, field: FieldId) -> Option<&[Value]> {
        self.documents
            .slot(doc)?
            .stored
            .get(field.index())?
            .as_ref()
            .map(store::StoredValues::as_slice)
    }

    #[inline]
    pub(crate) fn field(&self, field: FieldId) -> Option<&FieldIndex> {
        self.fields.get(field.index())
    }

    #[inline]
    pub(crate) fn text_index(&self, field: FieldId) -> Option<&TextIndex> {
        match self.field(field)? {
            FieldIndex::Text(index) => Some(index),
            _ => None,
        }
    }

    /// Check cross-references before rebuilding derived lookup tables.
    pub(crate) fn validate_and_rebuild(&mut self, schema: &Schema) -> Result<(), String> {
        let slots = self.documents.slots.len();
        if self.fields.len() != schema.fields().len() || u32::try_from(slots).is_err() {
            return Err("field or document capacity mismatch".into());
        }
        // Live documents and occupied slots are the same set: search reads the
        // former, external ids (and so `highlight_values`) the latter.
        let occupied = self.documents.slots.iter().flatten().count();
        if occupied as u64 != self.live_docs.len() {
            return Err("occupied document slots do not match live documents".into());
        }
        for doc in &self.live_docs {
            let Some(slot) = self.documents.slot(doc) else {
                return Err(format!("live document {doc} has no slot"));
            };
            if slot.stored.len() != self.fields.len() {
                return Err(format!("live document {doc} has inconsistent field state"));
            }
        }
        let mut free = HashSet::with_capacity(self.documents.free.len());
        for &doc in &self.documents.free {
            if self.documents.slot(doc).is_some() || (doc as usize) >= slots || !free.insert(doc) {
                return Err(format!("free document {doc} is in use"));
            }
        }
        if occupied + free.len() != slots {
            return Err("incomplete free list".into());
        }
        for (index, field) in self.fields.iter().zip(schema.fields()) {
            if !index.matches(field) {
                return Err(format!(
                    "field {} does not match the schema (rebuild required)",
                    field.name
                ));
            }
            if !index.exists().is_subset(&self.live_docs) {
                return Err(format!("field {} references deleted documents", field.name));
            }
            index.validate(slots)?;
        }
        self.documents.rebuild_lookup_map();
        for field in &mut self.fields {
            field.rebuild_lookup_map();
        }
        // Every live document has its own external id.
        if self.documents.external_ids.len() as u64 != self.live_docs.len() {
            return Err("live documents have inconsistent external ids".into());
        }
        if !self.fields.iter().all(FieldIndex::lookup_is_complete) {
            return Err("field term table has duplicate entries".into());
        }
        Ok(())
    }
}
