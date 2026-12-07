use smol_str::SmolStr;

use crate::MemoryIndex;

use super::FieldIndex;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OptimizeResult {
    pub removed_terms: usize,
    pub removed_keyword_values: usize,
}

impl MemoryIndex {
    /// Drops dead terms/keyword values and rebuilds the recall tables (n-gram and
    /// prefix dictionaries) from the live term set.
    pub fn optimize(&mut self) -> OptimizeResult {
        let mut result = OptimizeResult::default();
        for field in &mut self.state.fields {
            field.optimize(&mut result);
        }
        result
    }

    /// Number of text terms and keyword values no live document references any
    /// more. They keep memory until [`MemoryIndex::optimize`] runs, so clients
    /// can use this as a trigger for it.
    #[must_use]
    pub fn dead_term_count(&self) -> usize {
        self.state.fields.iter().map(FieldIndex::dead_count).sum()
    }

    /// Approximate heap bytes held by the index (documents, stored values,
    /// postings, recall tables). An estimate for memory-watermark decisions, not
    /// an exact allocator figure.
    #[must_use]
    pub fn memory_usage_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.state.memory_usage_bytes()
    }
}

/// Approximate bytes of a `HashMap<K, V>` with `capacity` (entries plus one
/// control byte each).
pub(crate) const fn hash_map_bytes<K, V>(capacity: usize) -> usize {
    capacity * (std::mem::size_of::<K>() + std::mem::size_of::<V>() + 1)
}

/// Heap bytes of a `SmolStr` (short strings are stored inline).
pub(crate) fn smol_heap(value: &SmolStr) -> usize {
    if value.is_heap_allocated() {
        value.len()
    } else {
        0
    }
}
