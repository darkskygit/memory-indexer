//! Top-k selection and hit materialization.

use std::cmp::Ordering;

use roaring::RoaringBitmap;

use crate::{
    MemoryIndex,
    index::{DocId, FieldIndex},
};

use super::{
    SearchHit, SearchOptions, Sort, SortOrder, SortValue, eval::MatchedTerms, scoring::Scores,
};

/// A matching document and its score.
#[derive(Debug, Clone, Copy)]
pub(super) struct Ranked {
    doc: DocId,
    score: f32,
}

/// A document's value for one sort, borrowed from the index.
#[derive(Debug, Clone, Copy)]
enum SortKey<'a> {
    Score(f32),
    Str(&'a str),
    I64(i64),
    Bool(bool),
    Missing,
}

impl<'a> From<&'a SortValue> for SortKey<'a> {
    fn from(value: &'a SortValue) -> Self {
        match value {
            SortValue::Score(score) => Self::Score(*score),
            SortValue::String(value) => Self::Str(value),
            SortValue::I64(value) => Self::I64(*value),
            SortValue::Bool(value) => Self::Bool(*value),
            SortValue::Missing => Self::Missing,
        }
    }
}

impl SortKey<'_> {
    /// Ascending order; missing values last.
    fn cmp(self, other: Self) -> Ordering {
        match (self, other) {
            (Self::Missing, Self::Missing) => Ordering::Equal,
            (Self::Missing, _) => Ordering::Greater,
            (_, Self::Missing) => Ordering::Less,
            (Self::Score(a), Self::Score(b)) => a.total_cmp(&b),
            (Self::Str(a), Self::Str(b)) => a.cmp(b),
            (Self::I64(a), Self::I64(b)) => a.cmp(&b),
            (Self::Bool(a), Self::Bool(b)) => a.cmp(&b),
            _ => Ordering::Equal,
        }
    }

    fn to_value(self) -> SortValue {
        match self {
            Self::Score(score) => SortValue::Score(score),
            Self::Str(value) => SortValue::String(value.to_owned()),
            Self::I64(value) => SortValue::I64(value),
            Self::Bool(value) => SortValue::Bool(value),
            Self::Missing => SortValue::Missing,
        }
    }
}

/// The requested sorts (score by default) with the document id as the final
/// tie-breaker, so the order is total.
pub(super) fn effective_sorts(sorts: &[Sort]) -> Vec<Sort> {
    let mut result = if sorts.is_empty() {
        vec![Sort::ScoreDesc]
    } else {
        sorts.to_vec()
    };
    if !result.iter().any(|sort| matches!(sort, Sort::DocumentId)) {
        result.push(Sort::DocumentId);
    }
    result
}

const fn directed(order: Ordering, sort: &Sort) -> Ordering {
    match sort {
        Sort::ScoreDesc
        | Sort::Field {
            order: SortOrder::Desc,
            ..
        } => order.reverse(),
        Sort::Field {
            order: SortOrder::Asc,
            ..
        }
        | Sort::DocumentId => order,
    }
}

impl MemoryIndex {
    fn sort_key(&self, ranked: Ranked, sort: &Sort) -> SortKey<'_> {
        let Ranked { doc, score } = ranked;
        match sort {
            Sort::ScoreDesc => SortKey::Score(score),
            Sort::DocumentId => SortKey::Str(self.state.external_id(doc).unwrap_or_default()),
            // `validate_search` and the schema guarantee a sortable, non-text
            // field.
            Sort::Field { field, .. } => match self.state.field(*field) {
                Some(FieldIndex::Keyword(index)) => index
                    .sort_value(doc)
                    .map_or(SortKey::Missing, |s| SortKey::Str(s)),
                Some(FieldIndex::I64(index)) => {
                    index.sort_value(doc).map_or(SortKey::Missing, SortKey::I64)
                }
                Some(FieldIndex::Bool(index)) => index
                    .sort_value(doc)
                    .map_or(SortKey::Missing, SortKey::Bool),
                Some(FieldIndex::Text(_) | FieldIndex::MultiScalar(_)) | None => SortKey::Missing,
            },
        }
    }

    fn compare(&self, a: Ranked, b: Ranked, sorts: &[Sort]) -> Ordering {
        sorts
            .iter()
            .map(|sort| directed(self.sort_key(a, sort).cmp(self.sort_key(b, sort)), sort))
            .find(|order| order.is_ne())
            .unwrap_or(Ordering::Equal)
    }

    fn compare_after(&self, ranked: Ranked, after: &[SortValue], sorts: &[Sort]) -> Ordering {
        sorts
            .iter()
            .zip(after)
            .map(|(sort, after)| directed(self.sort_key(ranked, sort).cmp(after.into()), sort))
            .find(|order| order.is_ne())
            .unwrap_or(Ordering::Equal)
    }

    /// The first `offset + limit` of `docs` in sort order (after the
    /// search-after values, when given). Sort keys are read in place: only
    /// returned hits are materialized.
    pub(super) fn top_k(
        &self,
        docs: &RoaringBitmap,
        scores: &Scores,
        options: &SearchOptions,
    ) -> Vec<Ranked> {
        let size = options.offset.saturating_add(options.limit);
        if size == 0 {
            return Vec::new();
        }
        let sorts = effective_sorts(&options.sort);
        let ranked = docs.iter().map(|doc| Ranked {
            doc,
            score: scores.get(doc),
        });
        // `validate_search` checked the search-after value count.
        let mut ranked = match &options.after {
            Some(after) => ranked
                .filter(|&ranked| self.compare_after(ranked, after, &sorts).is_gt())
                .collect::<Vec<_>>(),
            None => ranked.collect::<Vec<_>>(),
        };
        let compare = |a: &Ranked, b: &Ranked| self.compare(*a, *b, &sorts);
        if ranked.len() > size {
            ranked.select_nth_unstable_by(size - 1, compare);
            ranked.truncate(size);
        }
        // The document id makes the order total.
        ranked.sort_unstable_by(compare);
        ranked
    }

    /// Hits of the `ranked` documents past `options.offset`.
    pub(super) fn hits(
        &self,
        ranked: Vec<Ranked>,
        options: &SearchOptions,
        highlight_terms: &MatchedTerms,
    ) -> Vec<SearchHit> {
        let sorts = effective_sorts(&options.sort);
        ranked
            .into_iter()
            .skip(options.offset)
            .map(|ranked| SearchHit {
                id: self
                    .state
                    .external_id(ranked.doc)
                    .unwrap_or_default()
                    .to_owned(),
                score: ranked.score,
                fields: options
                    .stored_fields
                    .iter()
                    .filter_map(|&field| {
                        self.state
                            .stored_values(ranked.doc, field)
                            .map(|values| (field, values.to_vec()))
                    })
                    .collect(),
                sort_values: sorts
                    .iter()
                    .map(|sort| self.sort_key(ranked, sort).to_value())
                    .collect(),
                highlights: highlight_terms
                    .iter()
                    .filter_map(|(field, matched)| {
                        self.highlight(matched, ranked.doc, *field, None)
                    })
                    .flatten()
                    .collect(),
            })
            .collect()
    }
}
