use std::collections::HashSet;

use smol_str::SmolStr;

use crate::{Document, Error, Field, FieldType, MemoryIndex, Result, Value, analysis::Token};

use super::documents::StoredValues;

/// A validated, tokenized document ready to be applied without failing.
#[derive(Debug)]
pub(crate) struct PreparedDocument {
    pub(crate) external_id: SmolStr,
    pub(crate) stored: Vec<Option<StoredValues>>,
    pub(crate) indexed: Vec<PreparedField>,
}

/// What one field of a document contributes to its field index.
#[derive(Debug)]
pub(crate) enum PreparedField {
    Missing,
    /// Tokens of every value.
    Text(Vec<Vec<Token>>),
    /// Distinct values, sorted.
    Keyword(Vec<SmolStr>),
    I64(i64),
    Bool(bool),
}

/// Most values a text field holds (highlights address them by `u16`).
const MAX_TEXT_VALUES: usize = u16::MAX as usize;

impl MemoryIndex {
    pub(crate) fn prepare_document(&self, document: Document) -> Result<PreparedDocument> {
        if document.id.is_empty() {
            return Err(Error::InvalidDocument("document id cannot be empty".into()));
        }
        let fields = self.schema.fields();
        let mut source: Vec<Option<Vec<Value>>> = vec![None; fields.len()];
        for (id, values) in document.fields {
            let field = self
                .schema
                .field(id)
                .ok_or_else(|| Error::InvalidDocument(format!("unknown field id {}", id.0)))?;
            let slot = &mut source[id.index()];
            if slot.is_some() {
                return Err(invalid(field, "occurs more than once"));
            }
            if values.is_empty() {
                continue;
            }
            check_values(field, &values)?;
            *slot = Some(values);
        }

        let analyzer = self.analyzer();
        let mut stored = Vec::with_capacity(fields.len());
        let mut indexed = Vec::with_capacity(fields.len());
        for (field, values) in fields.iter().zip(source) {
            let Some(values) = values else {
                stored.push(None);
                indexed.push(PreparedField::Missing);
                continue;
            };
            indexed.push(if field.options.indexed || field.options.sortable {
                match field.field_type {
                    FieldType::Text(options) => PreparedField::Text(
                        values
                            .iter()
                            .filter_map(Value::as_str)
                            .map(|text| {
                                analyzer
                                    .document_tokens(text, options)
                                    .ok_or_else(|| invalid(field, "has a value over 4 GiB"))
                            })
                            .collect::<Result<_>>()?,
                    ),
                    FieldType::Keyword => {
                        let mut unique = HashSet::new();
                        let mut values = values
                            .iter()
                            .filter_map(Value::as_str)
                            .filter(|value| unique.insert(*value))
                            .map(SmolStr::new)
                            .collect::<Vec<_>>();
                        values.sort_unstable();
                        PreparedField::Keyword(values)
                    }
                    FieldType::I64 => values
                        .iter()
                        .find_map(Value::as_i64)
                        .map_or(PreparedField::Missing, PreparedField::I64),
                    FieldType::Bool => values
                        .iter()
                        .find_map(Value::as_bool)
                        .map_or(PreparedField::Missing, PreparedField::Bool),
                }
            } else {
                PreparedField::Missing
            });
            stored.push(field.options.stored.then(|| StoredValues::new(values)));
        }
        Ok(PreparedDocument {
            external_id: SmolStr::new(document.id),
            stored,
            indexed,
        })
    }
}

fn invalid(field: &Field, problem: &str) -> Error {
    Error::InvalidDocument(format!("field {} {problem}", field.name))
}

fn check_values(field: &Field, values: &[Value]) -> Result<()> {
    if !field.options.multi_value && values.len() > 1 {
        return Err(invalid(field, "is single-value"));
    }
    if matches!(field.field_type, FieldType::Text(_)) && values.len() > MAX_TEXT_VALUES {
        return Err(invalid(field, "has more than 65535 values"));
    }
    let valid = |value: &Value| {
        matches!(
            (&field.field_type, value),
            (FieldType::Text(_) | FieldType::Keyword, Value::String(_))
                | (FieldType::I64, Value::I64(_))
                | (FieldType::Bool, Value::Bool(_))
        )
    };
    if !values.iter().all(valid) {
        return Err(Error::InvalidDocument(format!(
            "value type does not match field {}",
            field.name
        )));
    }
    Ok(())
}
