use std::collections::HashMap;

use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};

use super::{DocId, maintenance::hash_map_bytes};

#[derive(Debug, Serialize, Deserialize)]
#[serde(bound(deserialize = "T: Deserialize<'de>"))]
pub(crate) struct ValueIndex<T> {
    pub(super) values: Vec<T>,
    #[serde(skip)]
    pub(super) value_ids: HashMap<T, u32>,
    pub(super) postings: Vec<RoaringBitmap>,
    pub(super) exists: RoaringBitmap,
    pub(super) sortable_values: Option<Vec<Option<u32>>>,
    pub(super) doc_values: Vec<Vec<u32>>,
}

impl<T: Eq + std::hash::Hash + Clone> ValueIndex<T> {
    pub(super) fn new(sortable: bool) -> Self {
        Self {
            values: Vec::new(),
            value_ids: HashMap::new(),
            postings: Vec::new(),
            exists: RoaringBitmap::new(),
            sortable_values: sortable.then(Vec::new),
            doc_values: Vec::new(),
        }
    }

    pub(super) fn validate(&self, slots: usize) -> Result<(), String> {
        let values = self.values.len();
        if self.postings.len() != values {
            return Err("postings do not match the value table".into());
        }
        if self.doc_values.len() != slots
            || self
                .sortable_values
                .as_ref()
                .is_some_and(|v| v.len() != slots)
        {
            return Err("value index capacity mismatch".into());
        }
        let mut count = 0u64;
        for (doc, ids) in (0u32..).zip(&self.doc_values) {
            if self.exists.contains(doc) == ids.is_empty()
                || !ids.windows(2).all(|w| w[0] < w[1])
                || self
                    .sortable_values
                    .as_ref()
                    .is_some_and(|v| ids.len() > 1 || v[doc as usize] != ids.first().copied())
                || ids.iter().any(|&id| {
                    !self
                        .postings
                        .get(id as usize)
                        .is_some_and(|list| list.contains(doc))
                })
            {
                return Err("value postings do not match document".into());
            }
            count += ids.len() as u64;
        }
        if count != self.postings.iter().map(RoaringBitmap::len).sum::<u64>() {
            return Err("unreferenced value postings".into());
        }
        Ok(())
    }

    pub(super) fn rebuild_lookup_map(&mut self) {
        self.value_ids = (0..)
            .zip(&self.values)
            .map(|(id, value)| (value.clone(), id))
            .collect();
    }

    pub(super) fn ensure_doc_capacity(&mut self, capacity: usize) {
        if self.doc_values.len() < capacity {
            self.doc_values.resize_with(capacity, Vec::new);
        }
        if let Some(values) = &mut self.sortable_values
            && values.len() < capacity
        {
            values.resize(capacity, None);
        }
    }

    pub(super) fn insert(&mut self, doc: DocId, values: Vec<T>) {
        let mut ids = values
            .into_iter()
            .map(|value| {
                if let Some(id) = self.value_ids.get(&value) {
                    return *id;
                }
                // Value ids are bounded by the u32 document space.
                #[allow(clippy::cast_possible_truncation)]
                let id = self.values.len() as u32;
                self.value_ids.insert(value.clone(), id);
                self.values.push(value);
                self.postings.push(RoaringBitmap::new());
                id
            })
            .collect::<Vec<_>>();
        ids.sort_unstable();
        ids.dedup();
        for &id in &ids {
            if let Some(postings) = self.postings.get_mut(id as usize) {
                postings.insert(doc);
            }
        }
        self.exists.insert(doc);
        if let Some(slot) = self
            .sortable_values
            .as_mut()
            .and_then(|sortable| sortable.get_mut(doc as usize))
        {
            *slot = ids.first().copied();
        }
        if let Some(slot) = self.doc_values.get_mut(doc as usize) {
            *slot = ids;
        }
    }

    pub(super) fn remove(&mut self, doc: DocId) {
        let ids = self
            .doc_values
            .get_mut(doc as usize)
            .map(std::mem::take)
            .unwrap_or_default();
        for id in ids {
            if let Some(postings) = self.postings.get_mut(id as usize) {
                postings.remove(doc);
            }
        }
        self.exists.remove(doc);
        if let Some(value) = self
            .sortable_values
            .as_mut()
            .and_then(|sortable| sortable.get_mut(doc as usize))
        {
            *value = None;
        }
    }

    pub(super) fn term<Q: std::hash::Hash + Eq + ?Sized>(&self, value: &Q) -> Option<&RoaringBitmap>
    where
        T: std::borrow::Borrow<Q>,
    {
        self.postings.get(*self.value_ids.get(value)? as usize)
    }

    #[inline]
    pub(crate) fn value_ids(&self, doc: DocId) -> &[u32] {
        self.doc_values.get(doc as usize).map_or(&[], Vec::as_slice)
    }

    pub(crate) fn value(&self, id: u32) -> Option<&T> {
        self.values.get(id as usize)
    }

    pub(crate) fn sort_value(&self, doc: DocId) -> Option<&T> {
        let id = (*self.sortable_values.as_ref()?.get(doc as usize)?)?;
        self.values.get(id as usize)
    }

    /// Drops values without documents, renumbering the rest. Returns the
    /// number of removed values.
    pub(super) fn optimize(&mut self) -> usize {
        let mut mapping = vec![None; self.values.len()];
        let mut values = Vec::new();
        let mut postings = Vec::new();
        let old = std::mem::take(&mut self.values)
            .into_iter()
            .zip(std::mem::take(&mut self.postings));
        for ((value, docs), mapped) in old.zip(&mut mapping) {
            if docs.is_empty() {
                continue;
            }
            // Bounded by the old value count.
            #[allow(clippy::cast_possible_truncation)]
            let id = values.len() as u32;
            *mapped = Some(id);
            values.push(value);
            postings.push(docs);
        }
        let removed = mapping.len() - values.len();
        self.values = values;
        self.postings = postings;
        self.rebuild_lookup_map();
        let remap = |id: u32| mapping.get(id as usize).copied().flatten();
        if let Some(sortable) = &mut self.sortable_values {
            for value in sortable.iter_mut() {
                *value = value.and_then(remap);
            }
        }
        for ids in &mut self.doc_values {
            ids.retain_mut(|id| remap(*id).map(|new| *id = new).is_some());
        }
        removed
    }

    pub(super) fn dead_value_count(&self) -> usize {
        self.postings.iter().filter(|docs| docs.is_empty()).count()
    }

    pub(super) fn memory_usage_bytes(&self, heap: fn(&T) -> usize) -> usize {
        use std::mem::size_of;
        self.values.capacity() * size_of::<T>()
            + self.values.iter().map(heap).sum::<usize>()
            + hash_map_bytes::<T, u32>(self.value_ids.capacity())
            + self.postings.capacity() * size_of::<RoaringBitmap>()
            + self
                .postings
                .iter()
                .map(RoaringBitmap::serialized_size)
                .sum::<usize>()
            + self.exists.serialized_size()
            + self
                .sortable_values
                .as_ref()
                .map_or(0, |values| values.capacity() * size_of::<Option<u32>>())
            + self.doc_values.capacity() * size_of::<Vec<u32>>()
            + self
                .doc_values
                .iter()
                .map(|values| values.capacity() * size_of::<u32>())
                .sum::<usize>()
    }
}
