//! Query validation and compilation into a [`Plan`]: every field resolved to
//! its index, every text clause tokenized once.

use roaring::RoaringBitmap;

use crate::{
    Error, FieldId, FieldType, MemoryIndex, Result, SearchMode, analysis::Token, index::TextIndex,
};

use super::{
    Query, SearchOptions, Sort, SortValue, collect::effective_sorts, recall::han_unigram_fallback,
};

/// A validated query bound to the index it was planned against.
pub(super) enum Plan<'a> {
    All,
    /// Term and exists filters: the matching documents (`None`: no document).
    Docs(Option<&'a RoaringBitmap>),
    Text(TextClause<'a>),
    Boolean(BooleanPlan<'a>),
    Boost(Box<Plan<'a>>, f32),
}

pub(super) struct BooleanPlan<'a> {
    pub(super) must_not: Vec<Plan<'a>>,
    /// `must` clauses without scores, evaluated first to narrow the rest.
    pub(super) must_filters: Vec<Plan<'a>>,
    /// `must` clauses with scores, in query order.
    pub(super) must_scored: Vec<Plan<'a>>,
    pub(super) should: Vec<Plan<'a>>,
    /// `should` clauses a document has to match.
    pub(super) required: usize,
}

pub(super) struct TextClause<'a> {
    pub(super) field: FieldId,
    pub(super) index: &'a TextIndex,
    pub(super) mode: SearchMode,
    pub(super) tokens: Vec<Token>,
    /// Single-character fallback tokens of a Han clause.
    pub(super) unigrams: Option<Vec<Token>>,
}

impl<'a> Plan<'a> {
    /// Whether the plan only filters (contributes no scores).
    pub(super) fn is_filter(&self) -> bool {
        match self {
            Self::All | Self::Docs(_) => true,
            Self::Text(_) => false,
            Self::Boost(plan, _) => plan.is_filter(),
            Self::Boolean(plan) => plan
                .must_not
                .iter()
                .chain(&plan.must_filters)
                .chain(&plan.must_scored)
                .chain(&plan.should)
                .all(Plan::is_filter),
        }
    }
}

impl MemoryIndex {
    /// Validates `query` and plans it against this index.
    pub(super) fn plan(&self, query: &Query) -> Result<Plan<'_>> {
        Ok(match query {
            Query::All => Plan::All,
            Query::Text { field, query, mode } => {
                let definition = self
                    .schema
                    .field(*field)
                    .ok_or_else(|| Error::InvalidQuery("unknown text field".into()))?;
                let text_index = self.state.text_index(*field);
                let Some(text_index) = text_index.filter(|_| definition.options.indexed) else {
                    return Err(Error::InvalidQuery(
                        "Text query requires indexed Text field".into(),
                    ));
                };
                let tokens = self
                    .analyzer()
                    .query_tokens(query)
                    .ok_or_else(|| Error::InvalidQuery("query text is over 4 GiB".into()))?;
                let unigrams = match mode {
                    SearchMode::Auto | SearchMode::Hybrid => han_unigram_fallback(&tokens),
                    _ => None,
                };
                Plan::Text(TextClause {
                    field: *field,
                    index: text_index,
                    mode: *mode,
                    tokens,
                    unigrams,
                })
            }
            Query::Term { field, value } => {
                let definition = self
                    .schema
                    .field(*field)
                    .ok_or_else(|| Error::InvalidQuery("unknown term field".into()))?;
                let valid = definition.options.indexed
                    && !matches!(definition.field_type, FieldType::Text(_))
                    && definition.accepts(value);
                if !valid {
                    return Err(Error::InvalidQuery(
                        "Term query requires matching indexed Keyword/I64/Bool field".into(),
                    ));
                }
                Plan::Docs(self.state.field(*field).and_then(|index| index.term(value)))
            }
            Query::Exists(field) => {
                self.schema
                    .field(*field)
                    .filter(|field| field.options.indexed || field.options.sortable)
                    .ok_or_else(|| {
                        Error::InvalidQuery("Exists requires an indexed or sortable field".into())
                    })?;
                Plan::Docs(
                    self.state
                        .field(*field)
                        .map(crate::index::FieldIndex::exists),
                )
            }
            Query::Boolean {
                must,
                should,
                must_not,
                minimum_should_match,
            } => {
                if minimum_should_match.is_some_and(|minimum| usize::from(minimum) > should.len()) {
                    return Err(Error::InvalidQuery(
                        "minimum_should_match exceeds should clauses".into(),
                    ));
                }
                let plan_all = |queries: &[Query]| {
                    queries
                        .iter()
                        .map(|query| self.plan(query))
                        .collect::<Result<Vec<_>>>()
                };
                // Planned in query order (must, should, must_not) so the first
                // invalid clause is the one reported.
                let (must_filters, must_scored) =
                    plan_all(must)?.into_iter().partition(Plan::is_filter);
                let should_plans = plan_all(should)?;
                let must_not = plan_all(must_not)?;
                let default_required = usize::from(must.is_empty());
                Plan::Boolean(BooleanPlan {
                    must_not,
                    must_filters,
                    must_scored,
                    should: should_plans,
                    required: minimum_should_match.map_or(default_required, usize::from),
                })
            }
            Query::Boost { query, factor } => {
                if !factor.is_finite() || *factor < 0.0 {
                    return Err(Error::InvalidQuery(
                        "boost factor must be finite and non-negative".into(),
                    ));
                }
                Plan::Boost(Box::new(self.plan(query)?), *factor)
            }
        })
    }

    /// Plans `query` and validates `options` for it.
    pub(super) fn validate_search(
        &self,
        query: &Query,
        options: &SearchOptions,
    ) -> Result<Plan<'_>> {
        let plan = self.plan(query)?;
        if let Some(after) = &options.after {
            if options.offset != 0 {
                return Err(Error::InvalidQuery(
                    "offset and search-after are mutually exclusive".into(),
                ));
            }
            let sorts = effective_sorts(&options.sort);
            if after.len() != sorts.len() {
                return Err(Error::InvalidQuery(
                    "search-after value count does not match sort".into(),
                ));
            }
            for (sort, value) in sorts.iter().zip(after) {
                let valid = match (sort, value) {
                    (Sort::ScoreDesc, SortValue::Score(score)) => score.is_finite(),
                    (Sort::DocumentId, SortValue::String(_)) => true,
                    (Sort::Field { field, .. }, value) => {
                        self.schema.field(*field).is_some_and(|f| {
                            matches!(
                                (&f.field_type, value),
                                (_, SortValue::Missing)
                                    | (FieldType::Keyword, SortValue::String(_))
                                    | (FieldType::I64, SortValue::I64(_))
                                    | (FieldType::Bool, SortValue::Bool(_))
                            )
                        })
                    }
                    _ => false,
                };
                if !valid {
                    return Err(Error::InvalidQuery(
                        "search-after value does not match sort".into(),
                    ));
                }
            }
        }
        for sort in &options.sort {
            if let Sort::Field { field, .. } = sort {
                let field = self
                    .schema
                    .field(*field)
                    .ok_or_else(|| Error::InvalidQuery("unknown sort field".into()))?;
                if !field.options.sortable {
                    return Err(Error::InvalidQuery(format!(
                        "field {} is not sortable",
                        field.name
                    )));
                }
            }
        }
        for field in &options.stored_fields {
            let field = self
                .schema
                .field(*field)
                .ok_or_else(|| Error::InvalidQuery("unknown stored field".into()))?;
            if !field.options.stored {
                return Err(Error::InvalidQuery(format!(
                    "field {} is not stored",
                    field.name
                )));
            }
        }
        for field in &options.highlight_fields {
            self.validate_highlight_field(*field, true)?;
        }
        Ok(plan)
    }

    pub(super) fn validate_highlight_field(
        &self,
        field: FieldId,
        require_stored: bool,
    ) -> Result<()> {
        let field = self
            .schema
            .field(field)
            .ok_or_else(|| Error::InvalidQuery("unknown highlight field".into()))?;
        if !matches!(field.field_type, FieldType::Text(options) if options.positions)
            || (require_stored && !field.options.stored)
        {
            return Err(Error::InvalidQuery(format!(
                "field {} cannot be highlighted",
                field.name
            )));
        }
        Ok(())
    }
}
