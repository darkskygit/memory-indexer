//! Deterministic input shared by the public API tests and Criterion.
use memory_indexer::{Document, FieldOptions, FieldType, Schema, TextOptions};

pub fn schema(width: usize) -> Schema {
    let mut builder = Schema::builder();
    for column in 0..width {
        let name = format!("field_{column}");
        let options = FieldOptions::indexed_stored();
        match column % 4 {
            0 => builder.text(
                name,
                TextOptions::multilingual()
                    .with_positions()
                    .with_prefix()
                    .with_pinyin(),
                options.multi_value(),
            ),
            1 => builder.keyword(name, options.multi_value()),
            2 => builder.i64(name, options.sortable()),
            _ => builder.bool(name, options),
        };
    }
    builder.build().unwrap()
}

pub fn document(schema: &Schema, row: usize, stride: usize) -> Document {
    let mut doc = Document::new(row.to_string());
    for (column, field) in schema.fields().iter().enumerate() {
        // Rotate missing fields independently of the four field types.
        if !(row + column).is_multiple_of(stride) {
            continue;
        }
        let key = row + column;
        match field.field_type {
            FieldType::Text(_) => {
                doc.add(
                    field.id,
                    if key.is_multiple_of(7) {
                        "全文搜索"
                    } else {
                        "离线同步"
                    },
                );
                doc.add(field.id, format!("note{key}"));
            }
            FieldType::Keyword => {
                doc.add(field.id, "shared")
                    .add(field.id, format!("group{}", key % 7));
            }
            FieldType::I64 => {
                doc.add(field.id, (key % 7) as i64);
            }
            FieldType::Bool => {
                doc.add(field.id, key.is_multiple_of(7));
            }
        }
    }
    doc
}
