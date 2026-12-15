use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use smol_str::SmolStr;

use crate::{Field, FieldType, OptimizeResult, Value};

use super::{
    DocId, PreparedField, TextIndex,
    maintenance::smol_heap,
    scalar::{BoolIndex, I64Index},
    value::ValueIndex,
};

#[derive(Debug, Serialize, Deserialize)]
pub(crate) enum FieldIndex {
    Text(Box<TextIndex>),
    Keyword(ValueIndex<SmolStr>),
    I64(I64Index),
    Bool(BoolIndex),
    MultiScalar(ValueIndex<Value>),
}

impl FieldIndex {
    pub(super) fn new(field: &Field) -> Self {
        if field.indexes_scalar_list() {
            return Self::MultiScalar(ValueIndex::new(false));
        }
        match field.field_type {
            FieldType::Text(options) => Self::Text(Box::new(TextIndex::new(options))),
            FieldType::Keyword => Self::Keyword(ValueIndex::new(field.options.sortable)),
            FieldType::I64 => Self::I64(I64Index::new(field.options.indexed)),
            FieldType::Bool => Self::Bool(BoolIndex::default()),
        }
    }

    /// Whether this index was built for `field` (same type, options and
    /// optional tables).
    pub(super) fn matches(&self, field: &Field) -> bool {
        if field.indexes_scalar_list() {
            return matches!(self, Self::MultiScalar(index) if index.sortable_values.is_none() && index.values.iter().all(|value| field.accepts(value)));
        }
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
    pub(super) fn validate(&self, slots: usize) -> Result<(), String> {
        match self {
            Self::Text(index) => index.validate(slots),
            Self::Keyword(index) => index.validate(slots),
            Self::MultiScalar(index) => index.validate(slots),
            Self::I64(_) | Self::Bool(_) => Ok(()),
        }
    }

    pub(crate) fn exists(&self) -> &RoaringBitmap {
        match self {
            Self::Text(index) => &index.exists,
            Self::Keyword(index) => &index.exists,
            Self::MultiScalar(index) => &index.exists,
            Self::I64(index) => &index.exists,
            Self::Bool(index) => &index.exists,
        }
    }

    /// Documents whose value equals `value`; `None` when there are none.
    pub(crate) fn term(&self, value: &Value) -> Option<&RoaringBitmap> {
        match (self, value) {
            (Self::Keyword(index), Value::String(value)) => index.term(value.as_str()),
            (Self::MultiScalar(index), value) => index.term(value),
            (Self::I64(index), Value::I64(value)) => index.term(*value),
            (Self::Bool(index), Value::Bool(value)) => Some(index.term(*value)),
            _ => None,
        }
    }

    pub(super) fn ensure_doc_capacity(&mut self, capacity: usize) {
        match self {
            Self::Text(index) => index.ensure_doc_capacity(capacity),
            Self::Keyword(index) => index.ensure_doc_capacity(capacity),
            Self::MultiScalar(index) => index.ensure_doc_capacity(capacity),
            Self::I64(index) => index.values.ensure_capacity(capacity),
            Self::Bool(index) => index.values.ensure_capacity(capacity),
        }
    }

    /// Indexes a field prepared from the same schema; `Missing` (and a value
    /// prepared for another field type) leaves the document out.
    pub(super) fn insert(&mut self, doc: DocId, value: PreparedField) {
        match (self, value) {
            (Self::Text(index), PreparedField::Text(values)) => index.insert(doc, values),
            (Self::Keyword(index), PreparedField::Keyword(values)) => index.insert(doc, values),
            (Self::MultiScalar(index), PreparedField::MultiScalar(values)) => {
                index.insert(doc, values)
            }
            (Self::I64(index), PreparedField::I64(value)) => index.insert(doc, value),
            (Self::Bool(index), PreparedField::Bool(value)) => index.insert(doc, value),
            _ => {}
        }
    }

    pub(super) fn remove(&mut self, doc: DocId) {
        match self {
            Self::Text(index) => index.remove(doc),
            Self::Keyword(index) => index.remove(doc),
            Self::MultiScalar(index) => index.remove(doc),
            Self::I64(index) => index.remove(doc),
            Self::Bool(index) => index.remove(doc),
        }
    }

    pub(super) fn rebuild_lookup_map(&mut self) {
        match self {
            Self::Text(index) => index.rebuild_lookup_map(),
            Self::Keyword(index) => index.rebuild_lookup_map(),
            Self::MultiScalar(index) => index.rebuild_lookup_map(),
            Self::I64(_) | Self::Bool(_) => {}
        }
    }

    /// Whether every term/value has its own lookup entry (no duplicates).
    pub(super) fn lookup_is_complete(&self) -> bool {
        match self {
            Self::Text(index) => index.term_ids.len() == index.terms.len(),
            Self::Keyword(index) => index.value_ids.len() == index.values.len(),
            Self::MultiScalar(index) => index.value_ids.len() == index.values.len(),
            Self::I64(_) | Self::Bool(_) => true,
        }
    }

    /// Text terms and keyword values no live document references any more.
    pub(super) fn dead_count(&self) -> usize {
        match self {
            Self::Text(index) => index.dead_term_count(),
            Self::Keyword(index) => index.dead_value_count(),
            Self::I64(_) | Self::Bool(_) | Self::MultiScalar(_) => 0,
        }
    }

    pub(super) fn optimize(&mut self, result: &mut OptimizeResult) {
        match self {
            Self::Text(index) => result.removed_terms += index.optimize(),
            Self::Keyword(index) => result.removed_keyword_values += index.optimize(),
            Self::I64(index) => {
                if let Some(exact) = &mut index.exact {
                    exact.retain(|_, docs| !docs.is_empty());
                }
            }
            Self::MultiScalar(index) => {
                index.optimize();
            }
            Self::Bool(_) => {}
        }
    }

    pub(super) fn memory_usage_bytes(&self) -> usize {
        match self {
            Self::Text(index) => std::mem::size_of::<TextIndex>() + index.memory_usage_bytes(),
            Self::Keyword(index) => index.memory_usage_bytes(smol_heap),
            Self::MultiScalar(index) => index.memory_usage_bytes(Value::heap_bytes),
            Self::I64(index) => index.memory_usage_bytes(),
            Self::Bool(index) => index.memory_usage_bytes(),
        }
    }
}
