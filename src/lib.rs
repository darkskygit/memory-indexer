#![doc = include_str!("../README.md")]

mod analysis;
mod checkpoint;
mod document;
mod error;
#[cfg(test)]
#[path = "../tests/contracts/fixtures.rs"]
mod fixtures;
mod index;
mod schema;
mod search;

pub use analysis::{
    DictionaryConfig, DictionaryLanguage, DictionaryTrainingConfig, ScriptDictionary,
    train_dictionary_config, train_dictionary_for_language,
};
pub use checkpoint::{Checkpoint, CheckpointCodec};
pub use document::{Document, Value};
pub use error::{Error, Result};
pub use index::{BatchResult, Mutation, MutationResult, OptimizeResult};
pub use schema::{
    Field, FieldId, FieldOptions, FieldType, PositionEncoding, Schema, SchemaBuilder, TextOptions,
};
pub use search::{
    AggregationResult, Bucket, Highlight, Highlighter, Query, SearchHit, SearchMode, SearchOptions,
    SearchResult, Sort, SortOrder, SortValue, TermsAggregation,
};

use analysis::{Analyzer, DictionaryLimits};
use index::IndexState;

#[derive(Debug)]
pub struct MemoryIndex {
    schema: Schema,
    state: IndexState,
    /// Longest dictionary entries of the schema, computed once.
    dictionary_limits: DictionaryLimits,
}

impl MemoryIndex {
    #[must_use]
    pub fn new(schema: Schema) -> Self {
        let state = IndexState::new(&schema);
        Self::from_parts(schema, state)
    }

    pub(crate) fn from_parts(schema: Schema, state: IndexState) -> Self {
        Self {
            dictionary_limits: DictionaryLimits::new(schema.dictionary()),
            state,
            schema,
        }
    }

    pub(crate) fn analyzer(&self) -> Analyzer<'_> {
        Analyzer::new(self.schema.dictionary(), self.dictionary_limits)
    }

    #[must_use]
    pub const fn schema(&self) -> &Schema {
        &self.schema
    }

    #[must_use]
    pub fn len(&self) -> usize {
        usize::try_from(self.state.live_docs().len()).unwrap_or(usize::MAX)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.state.live_docs().is_empty()
    }
}
