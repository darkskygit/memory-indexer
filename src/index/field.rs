use std::collections::{BTreeMap, HashMap};

use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use smol_str::SmolStr;

use crate::{Field, FieldType, OptimizeResult, Value};

use super::{
    DocId, PreparedField, TextIndex,
    maintenance::{hash_map_bytes, smol_heap},
};

#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum FieldIndex {
    Text(Box<TextIndex>),
    Keyword(KeywordIndex),
    I64(I64Index),
    Bool(BoolIndex),
}

impl FieldIndex {
    pub(crate) fn new(field: &Field) -> Self {
        match field.field_type {
            FieldType::Text(options) => Self::Text(Box::new(TextIndex::new(options))),
            FieldType::Keyword => Self::Keyword(KeywordIndex::new(field.options.sortable)),
            FieldType::I64 => Self::I64(I64Index::new(field.options.indexed)),
            FieldType::Bool => Self::Bool(BoolIndex::default()),
        }
    }

    /// Whether this index was built for `field` (same type, options and
    /// optional tables).
    pub(crate) fn matches(&self, field: &Field) -> bool {
        match (self, &field.field_type) {
            (Self::Text(index), FieldType::Text(options)) => index.options == *options,
            (Self::Keyword(index), FieldType::Keyword) => {
                index.sortable_values.is_some() == field.options.sortable
            }
            (Self::I64(index), FieldType::I64) => index.exact.is_some() == field.options.indexed,
            (Self::Bool(_), FieldType::Bool) => true,
            _ => false,
        }
    }

    /// Structural invariants of a decoded index that later code indexes by.
    pub(crate) fn validate(&self) -> Result<(), String> {
        match self {
            Self::Text(index) => index.validate(),
            Self::Keyword(index) => index.validate(),
            Self::I64(_) | Self::Bool(_) => Ok(()),
        }
    }

    pub(crate) fn exists(&self) -> &RoaringBitmap {
        match self {
            Self::Text(index) => &index.exists,
            Self::Keyword(index) => &index.exists,
            Self::I64(index) => &index.exists,
            Self::Bool(index) => &index.exists,
        }
    }

    /// Documents whose value equals `value`; `None` when there are none.
    pub(crate) fn term(&self, value: &Value) -> Option<&RoaringBitmap> {
        match (self, value) {
            (Self::Keyword(index), Value::String(value)) => index.term(value),
            (Self::I64(index), Value::I64(value)) => index.term(*value),
            (Self::Bool(index), Value::Bool(value)) => Some(index.term(*value)),
            _ => None,
        }
    }

    pub(crate) fn ensure_doc_capacity(&mut self, capacity: usize) {
        match self {
            Self::Text(index) => index.ensure_doc_capacity(capacity),
            Self::Keyword(index) => index.ensure_doc_capacity(capacity),
            Self::I64(index) => index.values.ensure_capacity(capacity),
            Self::Bool(index) => index.values.ensure_capacity(capacity),
        }
    }

    /// Indexes a field prepared from the same schema; `Missing` (and a value
    /// prepared for another field type) leaves the document out.
    pub(crate) fn insert(&mut self, doc: DocId, value: PreparedField) {
        match (self, value) {
            (Self::Text(index), PreparedField::Text(values)) => index.insert(doc, values),
            (Self::Keyword(index), PreparedField::Keyword(values)) => index.insert(doc, values),
            (Self::I64(index), PreparedField::I64(value)) => index.insert(doc, value),
            (Self::Bool(index), PreparedField::Bool(value)) => index.insert(doc, value),
            _ => {}
        }
    }

    pub(crate) fn remove(&mut self, doc: DocId) {
        match self {
            Self::Text(index) => index.remove(doc),
            Self::Keyword(index) => index.remove(doc),
            Self::I64(index) => index.remove(doc),
            Self::Bool(index) => index.remove(doc),
        }
    }

    pub(crate) fn rebuild_lookup_map(&mut self) {
        match self {
            Self::Text(index) => index.rebuild_lookup_map(),
            Self::Keyword(index) => index.rebuild_lookup_map(),
            Self::I64(_) | Self::Bool(_) => {}
        }
    }

    /// Whether every term/value has its own lookup entry (no duplicates).
    pub(crate) fn lookup_is_complete(&self) -> bool {
        match self {
            Self::Text(index) => index.term_ids.len() == index.terms.len(),
            Self::Keyword(index) => index.value_ids.len() == index.values.len(),
            Self::I64(_) | Self::Bool(_) => true,
        }
    }

    /// Text terms and keyword values no live document references any more.
    pub(crate) fn dead_count(&self) -> usize {
        match self {
            Self::Text(index) => index.dead_term_count(),
            Self::Keyword(index) => index.dead_value_count(),
            Self::I64(_) | Self::Bool(_) => 0,
        }
    }

    pub(crate) fn optimize(&mut self, result: &mut OptimizeResult) {
        match self {
            Self::Text(index) => result.removed_terms += index.optimize(),
            Self::Keyword(index) => result.removed_keyword_values += index.optimize(),
            Self::I64(index) => {
                if let Some(exact) = &mut index.exact {
                    exact.retain(|_, docs| !docs.is_empty());
                }
            }
            Self::Bool(_) => {}
        }
    }

    pub(crate) fn memory_usage_bytes(&self) -> usize {
        match self {
            Self::Text(index) => std::mem::size_of::<TextIndex>() + index.memory_usage_bytes(),
            Self::Keyword(index) => index.memory_usage_bytes(),
            Self::I64(index) => index.memory_usage_bytes(),
            Self::Bool(index) => index.memory_usage_bytes(),
        }
    }
}

/// Per-document single values of a numeric/boolean field.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct DocValues<T>(Vec<Option<T>>);

impl<T: Copy> DocValues<T> {
    fn ensure_capacity(&mut self, capacity: usize) {
        if self.0.len() < capacity {
            self.0.resize(capacity, None);
        }
    }

    #[inline]
    pub(crate) fn get(&self, doc: DocId) -> Option<T> {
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
pub(crate) struct KeywordIndex {
    pub(crate) values: Vec<SmolStr>,
    #[serde(skip, default)]
    pub(crate) value_ids: HashMap<SmolStr, u32>,
    pub(crate) postings: Vec<RoaringBitmap>,
    pub(crate) exists: RoaringBitmap,
    pub(crate) sortable_values: Option<Vec<Option<u32>>>,
    pub(crate) doc_values: Vec<Vec<u32>>,
}

impl KeywordIndex {
    fn new(sortable: bool) -> Self {
        Self {
            values: Vec::new(),
            value_ids: HashMap::new(),
            postings: Vec::new(),
            exists: RoaringBitmap::new(),
            sortable_values: sortable.then(Vec::new),
            doc_values: Vec::new(),
        }
    }

    fn validate(&self) -> Result<(), String> {
        let values = self.values.len();
        if self.postings.len() != values {
            return Err("keyword postings do not match the value table".into());
        }
        let valid = |id: &u32| (*id as usize) < values;
        if !self.doc_values.iter().flatten().all(valid)
            || !self.sortable_values.iter().flatten().flatten().all(valid)
        {
            return Err("keyword document values reference unknown values".into());
        }
        Ok(())
    }

    fn rebuild_lookup_map(&mut self) {
        self.value_ids = (0..)
            .zip(&self.values)
            .map(|(id, value)| (value.clone(), id))
            .collect();
    }

    fn ensure_doc_capacity(&mut self, capacity: usize) {
        if self.doc_values.len() < capacity {
            self.doc_values.resize_with(capacity, Vec::new);
        }
        if let Some(values) = &mut self.sortable_values
            && values.len() < capacity
        {
            values.resize(capacity, None);
        }
    }

    /// `values` are distinct (see `prepare_document`).
    fn insert(&mut self, doc: DocId, values: Vec<SmolStr>) {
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

    fn remove(&mut self, doc: DocId) {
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

    pub(crate) fn term(&self, value: &str) -> Option<&RoaringBitmap> {
        self.postings.get(*self.value_ids.get(value)? as usize)
    }

    #[inline]
    pub(crate) fn sort_value(&self, doc: DocId) -> Option<&str> {
        let id = (*self.sortable_values.as_ref()?.get(doc as usize)?)?;
        self.values.get(id as usize).map(SmolStr::as_str)
    }

    /// Drops values without documents, renumbering the rest. Returns the
    /// number of removed values.
    fn optimize(&mut self) -> usize {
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

    fn dead_value_count(&self) -> usize {
        self.postings.iter().filter(|docs| docs.is_empty()).count()
    }

    fn memory_usage_bytes(&self) -> usize {
        use std::mem::size_of;
        self.values.capacity() * size_of::<SmolStr>()
            + self.values.iter().map(smol_heap).sum::<usize>()
            + hash_map_bytes::<SmolStr, u32>(self.value_ids.capacity())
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

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct I64Index {
    /// Value -> documents; only for indexed fields.
    pub(crate) exact: Option<BTreeMap<i64, RoaringBitmap>>,
    pub(crate) values: DocValues<i64>,
    pub(crate) exists: RoaringBitmap,
}

impl I64Index {
    fn new(indexed: bool) -> Self {
        Self {
            exact: indexed.then(BTreeMap::new),
            values: DocValues::default(),
            exists: RoaringBitmap::new(),
        }
    }

    fn insert(&mut self, doc: DocId, value: i64) {
        if let Some(exact) = &mut self.exact {
            exact.entry(value).or_default().insert(doc);
        }
        self.values.set(doc, value);
        self.exists.insert(doc);
    }

    fn remove(&mut self, doc: DocId) {
        let Some(value) = self.values.take(doc) else {
            return;
        };
        if let Some(postings) = self.exact.as_mut().and_then(|exact| exact.get_mut(&value)) {
            postings.remove(doc);
        }
        self.exists.remove(doc);
    }

    fn term(&self, value: i64) -> Option<&RoaringBitmap> {
        self.exact.as_ref()?.get(&value)
    }

    fn memory_usage_bytes(&self) -> usize {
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
    pub(crate) false_docs: RoaringBitmap,
    pub(crate) true_docs: RoaringBitmap,
    pub(crate) values: DocValues<bool>,
    pub(crate) exists: RoaringBitmap,
}

impl BoolIndex {
    fn insert(&mut self, doc: DocId, value: bool) {
        if value {
            self.true_docs.insert(doc);
        } else {
            self.false_docs.insert(doc);
        }
        self.values.set(doc, value);
        self.exists.insert(doc);
    }

    fn remove(&mut self, doc: DocId) {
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

    const fn term(&self, value: bool) -> &RoaringBitmap {
        if value {
            &self.true_docs
        } else {
            &self.false_docs
        }
    }

    fn memory_usage_bytes(&self) -> usize {
        self.values.heap_bytes()
            + self.exists.serialized_size()
            + self.true_docs.serialized_size()
            + self.false_docs.serialized_size()
    }
}
