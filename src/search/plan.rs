//! Query validation and compilation into a [`Plan`]: every field resolved to
//! its index, every text clause tokenized once.

use std::cell::Cell;

use roaring::RoaringBitmap;

use crate::{
    Error, FieldId, FieldType, MemoryIndex, Result, SearchMode,
    analysis::{DICTIONARY_FREE_HAN, Token},
    index::TextIndex,
};

use super::{Query, SearchOptions, Sort, collect::effective_sorts, text::han_unigram_fallback};

/// Most tokens a text clause may have.
pub(crate) const MAX_QUERY_TOKENS: usize = 64;

/// A validated query bound to the index it was planned against.
pub(crate) enum Plan<'a> {
    All,
    /// Term and exists filters: the matching documents (`None`: no document).
    Docs(Option<&'a RoaringBitmap>),
    Text(TextClause<'a>),
    Boolean(BooleanPlan<'a>),
    Boost(Box<Plan<'a>>, f32),
}

pub(crate) struct BooleanPlan<'a> {
    pub(crate) must_not: Vec<Plan<'a>>,
    /// `must` clauses without scores, evaluated first to narrow the rest.
    pub(crate) must_filters: Vec<Plan<'a>>,
    /// `must` clauses with scores, in query order.
    pub(crate) must_scored: Vec<Plan<'a>>,
    pub(crate) should: Vec<Plan<'a>>,
    /// `should` clauses a document has to match.
    pub(crate) required: usize,
}

pub(crate) struct TextClause<'a> {
    pub(crate) field: FieldId,
    pub(crate) index: &'a TextIndex,
    pub(crate) mode: SearchMode,
    pub(crate) tokens: Vec<Token>,
    /// Dictionary-free single-character fallback tokens of a Han clause.
    pub(crate) unigrams: Option<Vec<Token>>,
    /// Whether evaluation took the single-character fallback, so highlighting
    /// follows the tokens that actually matched.
    pub(crate) fell_back: Cell<bool>,
}

impl TextClause<'_> {
    /// Whether evaluating this clause can take the single-character fallback.
    pub(crate) fn may_fall_back(&self) -> bool {
        matches!(self.mode, SearchMode::Auto | SearchMode::Hybrid) && self.unigrams.is_some()
    }

    /// Tokens (and the mode) whose matches the clause's hits are built from.
    pub(crate) fn matched_tokens(&self) -> (&[Token], SearchMode) {
        match &self.unigrams {
            Some(unigrams) if self.fell_back.get() => (unigrams, SearchMode::Exact),
            _ => (&self.tokens, self.mode),
        }
    }
}

impl<'a> Plan<'a> {
    /// Whether the plan only filters (contributes no scores).
    pub(crate) fn is_filter(&self) -> bool {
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

    /// Text clauses of `field` that contribute matches, in query order.
    /// `must_not` clauses are excluded: their terms are, by definition, absent
    /// from returned documents.
    pub(crate) fn text_clauses(&self, field: FieldId) -> Vec<&TextClause<'a>> {
        fn collect<'p, 'a>(plan: &'p Plan<'a>, field: FieldId, out: &mut Vec<&'p TextClause<'a>>) {
            match plan {
                Plan::Text(clause) if clause.field == field => out.push(clause),
                // Filters hold no text clauses, so `must_scored` keeps the
                // query order of every text clause of `must`.
                Plan::Boolean(plan) => {
                    for plan in plan.must_scored.iter().chain(&plan.should) {
                        collect(plan, field, out);
                    }
                }
                Plan::Boost(plan, _) => collect(plan, field, out),
                _ => {}
            }
        }
        let mut clauses = Vec::new();
        collect(self, field, &mut clauses);
        clauses
    }
}

impl MemoryIndex {
    /// Validates `query` and plans it against this index.
    pub(crate) fn plan(&self, query: &Query) -> Result<Plan<'_>> {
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
                if tokens.len() > MAX_QUERY_TOKENS {
                    return Err(Error::QueryTooLarge {
                        limit: MAX_QUERY_TOKENS,
                        actual: tokens.len(),
                    });
                }
                let unigrams = if DICTIONARY_FREE_HAN {
                    han_unigram_fallback(&tokens)
                } else {
                    None
                };
                Plan::Text(TextClause {
                    field: *field,
                    index: text_index,
                    mode: *mode,
                    tokens,
                    unigrams,
                    fell_back: Cell::new(false),
                })
            }
            Query::Term { field, value } => {
                let definition = self
                    .schema
                    .field(*field)
                    .ok_or_else(|| Error::InvalidQuery("unknown term field".into()))?;
                let valid = definition.options.indexed
                    && matches!(
                        (&definition.field_type, value),
                        (FieldType::Keyword, crate::Value::String(_))
                            | (FieldType::I64, crate::Value::I64(_))
                            | (FieldType::Bool, crate::Value::Bool(_))
                    );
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
                    .ok_or_else(|| Error::InvalidQuery("unknown exists field".into()))?;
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
    pub(crate) fn validate_search(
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
            if after.len() != effective_sorts(&options.sort).len() {
                return Err(Error::InvalidQuery(
                    "search-after value count does not match sort".into(),
                ));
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

    pub(crate) fn validate_highlight_field(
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
