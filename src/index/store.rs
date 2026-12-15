use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use smol_str::SmolStr;

use crate::Value;

use super::{
    DocId,
    maintenance::{hash_map_bytes, smol_heap},
};

/// Document slots by internal id, with the external id mapping and the ids
/// freed for reuse.
#[derive(Debug, Default, Serialize, Deserialize)]
pub(super) struct DocumentStore {
    pub(super) slots: Vec<Option<DocumentSlot>>,
    #[serde(skip, default)]
    pub(super) external_ids: HashMap<SmolStr, DocId>,
    pub(super) free: Vec<DocId>,
}

#[derive(Debug, Serialize, Deserialize)]
pub(super) struct DocumentSlot {
    pub(super) external_id: SmolStr,
    pub(super) stored: Vec<Option<StoredValues>>,
}

/// Stored values of one field; a single value avoids the `Vec` allocation.
#[derive(Debug, Serialize, Deserialize)]
pub(super) enum StoredValues {
    One(Value),
    Many(Vec<Value>),
}

impl StoredValues {
    pub(super) fn new(mut values: Vec<Value>) -> Self {
        if values.len() == 1
            && let Some(value) = values.pop()
        {
            Self::One(value)
        } else {
            Self::Many(values)
        }
    }

    pub(super) fn as_slice(&self) -> &[Value] {
        match self {
            Self::One(value) => std::slice::from_ref(value),
            Self::Many(values) => values,
        }
    }
}

impl DocumentStore {
    #[inline]
    pub(super) fn slot(&self, doc: DocId) -> Option<&DocumentSlot> {
        self.slots.get(doc as usize)?.as_ref()
    }

    pub(super) fn rebuild_lookup_map(&mut self) {
        self.external_ids = (0..)
            .zip(&self.slots)
            .filter_map(|(doc, slot)| Some((slot.as_ref()?.external_id.clone(), doc)))
            .collect();
    }

    pub(super) fn memory_usage_bytes(&self) -> usize {
        use std::mem::size_of;
        let mut bytes = self.slots.capacity() * size_of::<Option<DocumentSlot>>();
        for slot in self.slots.iter().flatten() {
            bytes += smol_heap(&slot.external_id);
            bytes += slot.stored.capacity() * size_of::<Option<StoredValues>>();
            for values in slot.stored.iter().flatten() {
                if let StoredValues::Many(values) = values {
                    bytes += values.capacity() * size_of::<Value>();
                }
                bytes += values
                    .as_slice()
                    .iter()
                    .map(Value::heap_bytes)
                    .sum::<usize>();
            }
        }
        bytes += hash_map_bytes::<SmolStr, DocId>(self.external_ids.capacity());
        bytes += self.free.capacity() * size_of::<DocId>();
        bytes
    }
}
