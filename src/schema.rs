use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{DictionaryConfig, Error, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FieldId(pub u16);

impl FieldId {
    pub(crate) const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Unit of highlight offsets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PositionEncoding {
    /// UTF-8 byte offsets.
    Bytes,
    /// UTF-16 code-unit offsets (JavaScript string indices).
    #[default]
    Utf16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct FieldOptions {
    pub indexed: bool,
    pub stored: bool,
    pub sortable: bool,
    pub multi_value: bool,
}

impl FieldOptions {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            indexed: false,
            stored: false,
            sortable: false,
            multi_value: false,
        }
    }

    #[must_use]
    pub const fn indexed(mut self) -> Self {
        self.indexed = true;
        self
    }

    #[must_use]
    pub const fn stored(mut self) -> Self {
        self.stored = true;
        self
    }

    #[must_use]
    pub const fn sortable(mut self) -> Self {
        self.sortable = true;
        self
    }

    #[must_use]
    pub const fn multi_value(mut self) -> Self {
        self.multi_value = true;
        self
    }

    #[must_use]
    pub const fn indexed_stored() -> Self {
        Self::new().indexed().stored()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct TextOptions {
    pub pinyin: bool,
    pub prefix: bool,
    pub fuzzy: bool,
    pub positions: bool,
}

impl TextOptions {
    #[must_use]
    pub const fn multilingual() -> Self {
        Self {
            pinyin: false,
            prefix: false,
            fuzzy: false,
            positions: false,
        }
    }

    #[must_use]
    pub const fn with_pinyin(mut self) -> Self {
        self.pinyin = true;
        self
    }

    #[must_use]
    pub const fn with_prefix(mut self) -> Self {
        self.prefix = true;
        self
    }

    #[must_use]
    pub const fn with_fuzzy(mut self) -> Self {
        self.fuzzy = true;
        self
    }

    #[must_use]
    pub const fn with_positions(mut self) -> Self {
        self.positions = true;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum FieldType {
    Text(TextOptions),
    Keyword,
    I64,
    Bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Field {
    pub id: FieldId,
    pub name: String,
    pub field_type: FieldType,
    pub options: FieldOptions,
}

#[derive(Debug, Clone, Serialize)]
#[serde(transparent)]
pub struct Schema(SerializedSchema);

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename = "Schema")]
struct SerializedSchema {
    fields: Vec<Field>,
    position_encoding: PositionEncoding,
    dictionary: Option<DictionaryConfig>,
    fingerprint: [u8; 32],
}

impl<'de> Deserialize<'de> for Schema {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        SerializedSchema::deserialize(deserializer)?
            .try_into()
            .map_err(serde::de::Error::custom)
    }
}

impl TryFrom<SerializedSchema> for Schema {
    type Error = Error;

    fn try_from(raw: SerializedSchema) -> Result<Self> {
        let mut builder = SchemaBuilder {
            position_encoding: raw.position_encoding,
            dictionary: raw.dictionary,
            ..Default::default()
        };
        for field in raw.fields {
            if builder.push(field.name, field.field_type, field.options) != field.id {
                return Err(Error::InvalidSchema(
                    "field ID does not match its position".into(),
                ));
            }
        }
        let schema = builder.build()?;
        if schema.fingerprint() != raw.fingerprint {
            return Err(Error::InvalidSchema("schema fingerprint mismatch".into()));
        }
        Ok(schema)
    }
}

impl Field {
    pub(crate) fn indexes_scalar_list(&self) -> bool {
        self.options.indexed
            && self.options.multi_value
            && matches!(self.field_type, FieldType::I64 | FieldType::Bool)
    }

    pub(crate) fn accepts(&self, value: &crate::Value) -> bool {
        matches!(
            (&self.field_type, value),
            (
                FieldType::Text(_) | FieldType::Keyword,
                crate::Value::String(_)
            ) | (FieldType::I64, crate::Value::I64(_))
                | (FieldType::Bool, crate::Value::Bool(_))
        )
    }
}

impl Schema {
    #[must_use]
    pub fn builder() -> SchemaBuilder {
        SchemaBuilder::default()
    }

    pub fn fields(&self) -> &[Field] {
        &self.0.fields
    }

    pub fn field(&self, id: FieldId) -> Option<&Field> {
        self.0.fields.get(id.index())
    }

    pub fn field_by_name(&self, name: &str) -> Option<&Field> {
        self.0.fields.iter().find(|field| field.name == name)
    }

    #[must_use]
    pub const fn position_encoding(&self) -> PositionEncoding {
        self.0.position_encoding
    }

    #[must_use]
    pub const fn fingerprint(&self) -> [u8; 32] {
        self.0.fingerprint
    }

    pub(crate) fn dictionary(&self) -> Option<&DictionaryConfig> {
        self.0.dictionary.as_ref()
    }
}

#[derive(Debug, Default)]
pub struct SchemaBuilder {
    fields: Vec<(String, FieldType, FieldOptions)>,
    position_encoding: PositionEncoding,
    dictionary: Option<DictionaryConfig>,
}

impl SchemaBuilder {
    #[must_use]
    pub fn position_encoding(mut self, encoding: PositionEncoding) -> Self {
        self.position_encoding = encoding;
        self
    }

    #[must_use]
    pub fn dictionary(mut self, dictionary: DictionaryConfig) -> Self {
        self.dictionary = Some(dictionary);
        self
    }

    pub fn text(
        &mut self,
        name: impl Into<String>,
        text: TextOptions,
        options: FieldOptions,
    ) -> FieldId {
        self.push(name.into(), FieldType::Text(text), options)
    }

    pub fn keyword(&mut self, name: impl Into<String>, options: FieldOptions) -> FieldId {
        self.push(name.into(), FieldType::Keyword, options)
    }

    pub fn i64(&mut self, name: impl Into<String>, options: FieldOptions) -> FieldId {
        self.push(name.into(), FieldType::I64, options)
    }

    pub fn bool(&mut self, name: impl Into<String>, options: FieldOptions) -> FieldId {
        self.push(name.into(), FieldType::Bool, options)
    }

    fn push(&mut self, name: String, field_type: FieldType, options: FieldOptions) -> FieldId {
        // Overflow is reported by `build`, which rejects more than u16::MAX fields.
        let id = FieldId(u16::try_from(self.fields.len()).unwrap_or(u16::MAX));
        self.fields.push((name, field_type, options));
        id
    }

    pub fn build(self) -> Result<Schema> {
        if self.fields.len() > usize::from(u16::MAX) {
            return Err(Error::InvalidSchema(format!(
                "schema has {} fields; the limit is {}",
                self.fields.len(),
                u16::MAX
            )));
        }
        let mut names = HashSet::new();
        let mut fields = Vec::with_capacity(self.fields.len());
        for (id, (name, field_type, options)) in (0..=u16::MAX).zip(self.fields) {
            if name.is_empty() || !names.insert(name.clone()) {
                return Err(Error::InvalidSchema(format!(
                    "duplicate or empty field name: {name}"
                )));
            }
            if !options.indexed && !options.stored && !options.sortable {
                return Err(Error::InvalidSchema(format!(
                    "field {name} must be indexed, stored, or sortable"
                )));
            }
            if options.sortable && options.multi_value {
                return Err(Error::InvalidSchema(format!(
                    "sortable field {name} cannot be multi-value"
                )));
            }
            if options.sortable && matches!(field_type, FieldType::Text(_)) {
                return Err(Error::InvalidSchema(format!(
                    "text field {name} cannot be sortable"
                )));
            }
            if let FieldType::Text(text) = field_type
                && text.positions
                && !options.indexed
            {
                return Err(Error::InvalidSchema(format!(
                    "text positions require indexed field {name}"
                )));
            }
            fields.push(Field {
                id: FieldId(id),
                name,
                field_type,
                options,
            });
        }
        let fingerprint =
            schema_fingerprint(&fields, self.position_encoding, self.dictionary.as_ref());
        Ok(Schema(SerializedSchema {
            fields,
            position_encoding: self.position_encoding,
            dictionary: self.dictionary,
            fingerprint,
        }))
    }
}

fn schema_fingerprint(
    fields: &[Field],
    position_encoding: PositionEncoding,
    dictionary: Option<&DictionaryConfig>,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(b"memory-indexer-schema-v1");
    hasher.update([position_encoding as u8]);
    for field in fields {
        hasher.update(field.id.0.to_le_bytes());
        hasher.update((field.name.len() as u64).to_le_bytes());
        hasher.update(field.name.as_bytes());
        match field.field_type {
            FieldType::Text(options) => {
                hasher.update([
                    0,
                    u8::from(options.pinyin),
                    u8::from(options.prefix),
                    u8::from(options.fuzzy),
                    u8::from(options.positions),
                ]);
            }
            FieldType::Keyword => hasher.update([1]),
            FieldType::I64 => hasher.update([2]),
            FieldType::Bool => hasher.update([3]),
        }
        hasher.update([
            u8::from(field.options.indexed),
            u8::from(field.options.stored),
            u8::from(field.options.sortable),
            u8::from(field.options.multi_value),
        ]);
    }
    for dictionary in [
        dictionary.and_then(|d| d.japanese.as_ref()),
        dictionary.and_then(|d| d.hangul.as_ref()),
    ] {
        match dictionary {
            Some(dictionary) => {
                hasher.update([1]);
                if let Some(version) = &dictionary.version {
                    hasher.update(version.as_bytes());
                }
                let mut entries: Vec<_> = dictionary.entries.iter().collect();
                entries.sort();
                for entry in entries {
                    hasher.update((entry.len() as u64).to_le_bytes());
                    hasher.update(entry.as_bytes());
                }
            }
            None => hasher.update([0]),
        }
    }
    hasher.finalize().into()
}
