use std::collections::BTreeMap;

use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use super::DocId;

/// Per-document single values of a numeric/boolean field.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub(super) struct DocValues<T>(Vec<Option<T>>);

impl<T: Copy> DocValues<T> {
    pub(super) fn ensure_capacity(&mut self, capacity: usize) {
        if self.0.len() < capacity {
            self.0.resize(capacity, None);
        }
    }

    #[inline]
    pub(super) fn get(&self, doc: DocId) -> Option<T> {
        self.0.get(doc as usize).copied().flatten()
    }

    fn set(&mut self, doc: DocId, value: T) {
        if let Some(slot) = self.0.get_mut(doc as usize) {
            *slot = Some(value);
        }
    }

    fn take(&mut self, doc: DocId) -> Option<T> {
        self.0.get_mut(doc as usize)?.take()
    }

    fn heap_bytes(&self) -> usize {
        self.0.capacity() * std::mem::size_of::<Option<T>>()
    }
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct I64Index {
    /// Value -> documents; only for indexed fields.
    pub(super) exact: Option<BTreeMap<i64, RoaringBitmap>>,
    pub(super) values: DocValues<i64>,
    pub(super) exists: RoaringBitmap,
}

impl I64Index {
    pub(crate) fn sort_value(&self, doc: DocId) -> Option<i64> {
        self.values.get(doc)
    }

    pub(super) fn new(indexed: bool) -> Self {
        Self {
            exact: indexed.then(BTreeMap::new),
            values: DocValues::default(),
            exists: RoaringBitmap::new(),
        }
    }

    pub(super) fn insert(&mut self, doc: DocId, value: i64) {
        if let Some(exact) = &mut self.exact {
            exact.entry(value).or_default().insert(doc);
        }
        self.values.set(doc, value);
        self.exists.insert(doc);
    }

    pub(super) fn remove(&mut self, doc: DocId) {
        let Some(value) = self.values.take(doc) else {
            return;
        };
        if let Some(postings) = self.exact.as_mut().and_then(|exact| exact.get_mut(&value)) {
            postings.remove(doc);
        }
        self.exists.remove(doc);
    }

    pub(super) fn term(&self, value: i64) -> Option<&RoaringBitmap> {
        self.exact.as_ref()?.get(&value)
    }

    pub(super) fn memory_usage_bytes(&self) -> usize {
        self.values.heap_bytes()
            + self.exists.serialized_size()
            + self.exact.as_ref().map_or(0, |exact| {
                exact
                    .values()
                    .map(|docs| docs.serialized_size() + 48)
                    .sum::<usize>()
            })
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub(crate) struct BoolIndex {
    pub(super) false_docs: RoaringBitmap,
    pub(super) true_docs: RoaringBitmap,
    pub(super) values: DocValues<bool>,
    pub(super) exists: RoaringBitmap,
}

impl BoolIndex {
    pub(crate) fn sort_value(&self, doc: DocId) -> Option<bool> {
        self.values.get(doc)
    }

    pub(super) fn insert(&mut self, doc: DocId, value: bool) {
        if value {
            self.true_docs.insert(doc);
        } else {
            self.false_docs.insert(doc);
        }
        self.values.set(doc, value);
        self.exists.insert(doc);
    }

    pub(super) fn remove(&mut self, doc: DocId) {
        let Some(value) = self.values.take(doc) else {
            return;
        };
        if value {
            self.true_docs.remove(doc);
        } else {
            self.false_docs.remove(doc);
        }
        self.exists.remove(doc);
    }

    pub(super) const fn term(&self, value: bool) -> &RoaringBitmap {
        if value {
            &self.true_docs
        } else {
            &self.false_docs
        }
    }

    pub(super) fn memory_usage_bytes(&self) -> usize {
        self.values.heap_bytes()
            + self.exists.serialized_size()
            + self.true_docs.serialized_size()
            + self.false_docs.serialized_size()
    }
}
