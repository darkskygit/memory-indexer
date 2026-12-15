//! Evaluation of a [`Plan`] into matching documents and their scores.

use roaring::RoaringBitmap;
use smol_str::SmolStr;

use crate::{
    FieldId, SearchMode,
    analysis::{TermDomain, Token},
    index::{IndexState, TermId},
};

use super::{
    plan::{BooleanPlan, Plan, TextClause},
    recall::{TermCandidate, text_candidates},
    scoring::{DocAccumulator, EvalResult, Scores, score_tokens},
};

/// A recalled term together with the query token that recalled it, used to
/// narrow highlights to the part of the term the user actually typed.
#[derive(Debug, Clone)]
pub(super) struct MatchedTerm {
    pub(super) term: TermId,
    pub(super) domain: TermDomain,
    pub(super) token: SmolStr,
}

/// Matched terms of every highlighted field.
pub(super) type MatchedTerms = Vec<(FieldId, Vec<MatchedTerm>)>;

pub(super) fn requested_fields(fields: &[FieldId]) -> MatchedTerms {
    fields.iter().map(|&field| (field, Vec::new())).collect()
}

impl MatchedTerm {
    fn new(candidate: &TermCandidate, token: &str) -> Self {
        Self {
            term: candidate.term,
            domain: candidate.domain,
            token: SmolStr::new(token),
        }
    }
}

fn evaluate_text(
    clause: &TextClause<'_>,
    allowed: &RoaringBitmap,
    capacity: usize,
    mut highlights: Option<&mut Vec<MatchedTerm>>,
) -> EvalResult {
    let index = clause.index;
    let mut run = |tokens: &[Token], mode| {
        let candidates = tokens
            .iter()
            .map(|token| text_candidates(index, &token.term, mode, allowed))
            .collect::<Vec<_>>();
        let result = score_tokens(index, tokens, &candidates, allowed, capacity);
        if !result.docs.is_empty()
            && let Some(out) = highlights.as_deref_mut()
        {
            for (token, terms) in tokens.iter().zip(candidates) {
                out.extend(terms.iter().map(|term| MatchedTerm::new(term, &token.term)));
            }
        }
        result
    };
    if clause.mode == SearchMode::Auto {
        let exact = run(&clause.tokens, SearchMode::Exact);
        if !exact.docs.is_empty() {
            return exact;
        }
    }
    let result = run(&clause.tokens, clause.mode);
    if result.docs.is_empty()
        && let Some(unigrams) = &clause.unigrams
    {
        return run(unigrams, SearchMode::Exact);
    }
    result
}

impl Plan<'_> {
    pub(super) fn execute(
        &self,
        state: &IndexState,
        highlights: &mut [(FieldId, Vec<MatchedTerm>)],
    ) -> EvalResult {
        self.evaluate(state.live_docs(), state.slot_count(), highlights)
    }

    /// Evaluates the plan over `allowed` (a subset of the live documents).
    /// `capacity` is the number of document slots (dense score size).
    fn evaluate(
        &self,
        allowed: &RoaringBitmap,
        capacity: usize,
        highlights: &mut [(FieldId, Vec<MatchedTerm>)],
    ) -> EvalResult {
        match self {
            Self::All => EvalResult::filter(allowed.clone()),
            Self::Docs(docs) => {
                EvalResult::filter(docs.map_or_else(RoaringBitmap::new, |docs| docs & allowed))
            }
            Self::Text(clause) => evaluate_text(
                clause,
                allowed,
                capacity,
                highlights
                    .iter_mut()
                    .find(|(field, _)| *field == clause.field)
                    .map(|(_, out)| out),
            ),
            Self::Boost(plan, factor) => {
                let mut result = plan.evaluate(allowed, capacity, highlights);
                result.scores.scale(&result.docs, *factor);
                result
            }
            Self::Boolean(plan) => plan.evaluate(allowed, capacity, highlights),
        }
    }
}

impl BooleanPlan<'_> {
    fn evaluate(
        &self,
        allowed: &RoaringBitmap,
        capacity: usize,
        highlights: &mut [(FieldId, Vec<MatchedTerm>)],
    ) -> EvalResult {
        // Siblings choose their recall paths against a stable scope. Only
        // structural filters narrow the input to the exclusion stage.
        let mut scope = self
            .must_filters
            .iter()
            .fold(None, |scope, plan| {
                Some(
                    plan.evaluate(scope.as_ref().unwrap_or(allowed), capacity, &mut [])
                        .docs,
                )
            })
            .unwrap_or_else(|| allowed.clone());
        if !self.must_not.is_empty() {
            let mut excluded = RoaringBitmap::new();
            for plan in &self.must_not {
                excluded |= plan.evaluate(&scope, capacity, &mut []).docs;
            }
            scope -= excluded;
        }
        let EvalResult {
            mut docs,
            mut scores,
        } = match self.must_scored.split_first() {
            None => EvalResult::filter(scope),
            Some((first, rest)) => {
                let mut result = first.evaluate(&scope, capacity, highlights);
                for plan in rest {
                    let next = plan.evaluate(&scope, capacity, highlights);
                    result.docs &= next.docs;
                    result.scores.add_from(&next.scores, &result.docs, capacity);
                }
                result
            }
        };
        if self.should.is_empty() {
            return EvalResult { docs, scores };
        }
        let mut counts = DocAccumulator::<u16>::new(docs.len() as usize, capacity);
        let mut should_scores = Scores::Zero;
        for plan in &self.should {
            let result = plan.evaluate(&docs, capacity, highlights);
            for doc in &result.docs {
                if let Some(count) = counts.entry(doc) {
                    *count = count.saturating_add(1);
                }
            }
            should_scores.add_from(&result.scores, &result.docs, capacity);
        }
        if self.required > 0 {
            let mut matched = RoaringBitmap::new();
            counts.for_each(|doc, count| {
                if usize::from(count) >= self.required {
                    matched.insert(doc);
                }
            });
            docs &= matched;
        }
        scores.add_from(&should_scores, &docs, capacity);
        EvalResult { docs, scores }
    }
}
