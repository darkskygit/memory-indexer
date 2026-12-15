use crate::{FieldId, Value};

use super::SortValue;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Highlight {
    pub field: FieldId,
    pub value_index: u16,
    pub spans: Vec<(u32, u32)>,
}

#[derive(Debug, Clone)]
pub struct SearchHit {
    pub id: String,
    pub score: f32,
    pub fields: Vec<(FieldId, Vec<Value>)>,
    pub sort_values: Vec<SortValue>,
    pub highlights: Vec<Highlight>,
}

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub total: usize,
    pub hits: Vec<SearchHit>,
}
