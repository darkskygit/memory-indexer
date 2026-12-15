use crate::{Document, MemoryIndex, Query, Result};

use super::{DocId, IndexState, prepare::PreparedDocument, store::DocumentSlot};

#[derive(Debug, Clone)]
pub enum Mutation {
    Upsert(Document),
    Delete(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MutationResult {
    pub inserted: bool,
    pub sequence: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchResult {
    pub upserted: usize,
    pub deleted: usize,
    pub sequence: u64,
}

impl MemoryIndex {
    pub fn upsert(&mut self, document: Document) -> Result<MutationResult> {
        let inserted = !self
            .state
            .documents
            .external_ids
            .contains_key(document.id.as_str());
        let prepared = self.prepare_document(document)?;
        self.state.apply(prepared);
        Ok(MutationResult {
            inserted,
            sequence: self.state.bump_sequence(),
        })
    }

    pub fn delete(&mut self, id: &str) -> bool {
        let deleted = self.state.delete(id);
        if deleted {
            self.state.bump_sequence();
        }
        deleted
    }

    /// Applies `mutations` in order as one change sequence. Every upsert is
    /// validated first: an invalid document leaves the index untouched.
    pub fn apply_batch(&mut self, mutations: Vec<Mutation>) -> Result<BatchResult> {
        let prepared = mutations
            .into_iter()
            .map(|mutation| {
                Ok(match mutation {
                    Mutation::Upsert(document) => {
                        PreparedMutation::Upsert(self.prepare_document(document)?)
                    }
                    Mutation::Delete(id) => PreparedMutation::Delete(id),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut upserted = 0;
        let mut deleted = 0;
        for mutation in prepared {
            match mutation {
                PreparedMutation::Upsert(document) => {
                    self.state.apply(document);
                    upserted += 1;
                }
                PreparedMutation::Delete(id) => deleted += usize::from(self.state.delete(&id)),
            }
        }
        Ok(self.finish_batch(upserted, deleted))
    }

    /// Atomically replaces the matching documents. New IDs are allowed.
    /// IDs must be unique and cannot overwrite documents outside the match set.
    pub fn replace_by_query(
        &mut self,
        query: &Query,
        documents: Vec<Document>,
    ) -> Result<BatchResult> {
        let prepared = documents
            .into_iter()
            .map(|document| self.prepare_document(document))
            .collect::<Result<Vec<_>>>()?;
        let mut stale = self.matching_docs(query)?;
        let mut seen = std::collections::HashSet::with_capacity(prepared.len());
        for document in &prepared {
            if !seen.insert(&document.external_id) {
                return Err(crate::Error::InvalidDocument(
                    "duplicate replacement ID".into(),
                ));
            }
            if let Some(&id) = self.state.documents.external_ids.get(&document.external_id)
                && !stale.remove(id)
            {
                return Err(crate::Error::InvalidDocument(format!(
                    "replacement ID {} is outside the match set",
                    document.external_id
                )));
            }
        }
        let deleted = stale
            .into_iter()
            .filter(|&doc| self.state.remove_doc(doc))
            .count();
        let upserted = prepared.len();
        for document in prepared {
            self.state.apply(document);
        }
        Ok(self.finish_batch(upserted, deleted))
    }

    /// Deletes every live document matching `query`; returns how many.
    pub fn delete_by_query(&mut self, query: &Query) -> Result<usize> {
        let deleted = self
            .matching_docs(query)?
            .into_iter()
            .filter(|&doc| self.state.remove_doc(doc))
            .count();
        if deleted > 0 {
            self.state.bump_sequence();
        }
        Ok(deleted)
    }

    fn finish_batch(&mut self, upserted: usize, deleted: usize) -> BatchResult {
        if upserted > 0 || deleted > 0 {
            self.state.bump_sequence();
        }
        BatchResult {
            upserted,
            deleted,
            sequence: self.state.change_sequence,
        }
    }
}

impl IndexState {
    fn bump_sequence(&mut self) -> u64 {
        self.change_sequence += 1;
        self.change_sequence
    }

    fn delete(&mut self, id: &str) -> bool {
        self.documents
            .external_ids
            .get(id)
            .copied()
            .is_some_and(|doc| self.remove_doc(doc))
    }

    fn apply(&mut self, prepared: PreparedDocument) {
        let doc = if let Some(&existing) = self.documents.external_ids.get(&prepared.external_id) {
            // Replaced in place, keeping its id mapping (a stale mapping to an
            // empty slot is simply reused).
            self.clear_slot(existing);
            existing
        } else if let Some(reused) = self.documents.free.pop() {
            reused
        } else {
            self.next_doc_id()
        };
        let capacity = doc as usize + 1;
        if self.documents.slots.len() < capacity {
            self.documents.slots.resize_with(capacity, || None);
        }
        for (field, value) in self.fields.iter_mut().zip(prepared.indexed) {
            field.ensure_doc_capacity(capacity);
            field.insert(doc, value);
        }
        self.live_docs.insert(doc);
        self.documents
            .external_ids
            .insert(prepared.external_id.clone(), doc);
        self.documents.slots[doc as usize] = Some(DocumentSlot {
            external_id: prepared.external_id,
            stored: prepared.stored,
        });
    }

    /// Document ids span the u32 range: an index never holds 2^32 slots.
    #[allow(clippy::cast_possible_truncation)]
    fn next_doc_id(&self) -> DocId {
        self.documents.slots.len() as DocId
    }

    /// Removes a document from every index but keeps its external id mapped
    /// to its slot, for an upsert to fill it again.
    fn clear_slot(&mut self, doc: DocId) -> Option<DocumentSlot> {
        let slot = self.documents.slots.get_mut(doc as usize)?.take()?;
        for field in &mut self.fields {
            field.remove(doc);
        }
        self.live_docs.remove(doc);
        Some(slot)
    }

    /// Deletes a document, releasing its id for reuse.
    pub(super) fn remove_doc(&mut self, doc: DocId) -> bool {
        let Some(slot) = self.clear_slot(doc) else {
            return false;
        };
        self.documents.external_ids.remove(&slot.external_id);
        self.documents.free.push(doc);
        true
    }
}

enum PreparedMutation {
    Upsert(PreparedDocument),
    Delete(String),
}
