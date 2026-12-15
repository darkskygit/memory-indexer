use serde::{Deserialize, Serialize};

use crate::{FieldId, Value};

/// Search execution strategy for a query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SearchMode {
    /// Only search original terms.
    Exact,
    /// Search derived pinyin domains.
    Pinyin,
    /// Allow fuzzy matching for tolerant recall.
    Fuzzy,
    /// Try exact first, then pinyin and fuzzy fallbacks.
    Auto,
    /// Combine all enabled recall paths for as-you-type search.
    Hybrid,
}

#[derive(Debug, Clone)]
pub enum Query {
    Text {
        field: FieldId,
        query: String,
        mode: SearchMode,
    },
    Term {
        field: FieldId,
        value: Value,
    },
    /// Matches documents with a value in an indexed or sortable field.
    Exists(FieldId),
    All,
    Boolean {
        must: Vec<Query>,
        should: Vec<Query>,
        must_not: Vec<Query>,
        minimum_should_match: Option<u16>,
    },
    Boost {
        query: Box<Query>,
        factor: f32,
    },
}

impl Query {
    #[must_use]
    pub fn text(field: FieldId, query: impl Into<String>, mode: SearchMode) -> Self {
        Self::Text {
            field,
            query: query.into(),
            mode,
        }
    }

    #[must_use]
    pub fn term(field: FieldId, value: impl Into<Value>) -> Self {
        Self::Term {
            field,
            value: value.into(),
        }
    }

    #[must_use]
    pub fn boolean(must: Vec<Query>, should: Vec<Query>, must_not: Vec<Query>) -> Self {
        Self::Boolean {
            must,
            should,
            must_not,
            minimum_should_match: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortOrder {
    Asc,
    Desc,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Sort {
    ScoreDesc,
    Field { field: FieldId, order: SortOrder },
    DocumentId,
}

#[derive(Debug, Clone, PartialEq)]
pub enum SortValue {
    Score(f32),
    String(String),
    I64(i64),
    Bool(bool),
    Missing,
}

#[derive(Debug, Clone)]
pub struct SearchOptions {
    pub limit: usize,
    pub offset: usize,
    /// Sort values from the last hit. Use the same sort and a stable index across pages.
    pub after: Option<Vec<SortValue>>,
    pub sort: Vec<Sort>,
    pub stored_fields: Vec<FieldId>,
    pub highlight_fields: Vec<FieldId>,
}

impl SearchOptions {
    #[must_use]
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            offset: 0,
            after: None,
            sort: Vec::new(),
            stored_fields: Vec::new(),
            highlight_fields: Vec::new(),
        }
    }
}
