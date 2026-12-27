//! Evaluation of a [`Plan`] into matching documents and their scores.

use std::collections::HashMap;

use roaring::RoaringBitmap;

use crate::index::DocId;

use super::{
    plan::{BooleanPlan, Plan},
    text::evaluate_text,
};

/// Per-document scores of an evaluated clause. Filters carry no scores at all,
/// selective text queries a sparse map, broad ones a dense vector.
#[derive(Debug)]
pub(crate) enum Scores {
    Zero,
    Dense(Vec<f32>),
    Sparse(HashMap<DocId, f32>),
}

impl Scores {
    #[inline]
    pub(crate) fn get(&self, doc: DocId) -> f32 {
        match self {
            Self::Zero => 0.0,
            Self::Dense(scores) => scores.get(doc as usize).copied().unwrap_or_default(),
            Self::Sparse(scores) => scores.get(&doc).copied().unwrap_or_default(),
        }
    }

    fn scale(&mut self, docs: &RoaringBitmap, factor: f32) {
        match self {
            Self::Zero => {}
            Self::Dense(scores) => {
                for doc in docs {
                    if let Some(score) = scores.get_mut(doc as usize) {
                        *score *= factor;
                    }
                }
            }
            Self::Sparse(scores) => {
                for score in scores.values_mut() {
                    *score *= factor;
                }
            }
        }
    }

    /// Adds `other`'s scores of `docs` into `self`.
    fn add_from(&mut self, other: &Self, docs: &RoaringBitmap, capacity: usize) {
        if matches!(other, Self::Zero) {
            return;
        }
        if matches!(self, Self::Zero) {
            *self = match other {
                Self::Dense(_) => Self::Dense(vec![0.0; capacity]),
                _ => Self::Sparse(HashMap::new()),
            };
        }
        for doc in docs {
            let value = other.get(doc);
            if value == 0.0 {
                continue;
            }
            match self {
                Self::Zero => {}
                Self::Dense(scores) => {
                    if let Some(score) = scores.get_mut(doc as usize) {
                        *score += value;
                    }
                }
                Self::Sparse(scores) => *scores.entry(doc).or_insert(0.0) += value,
            }
        }
    }
}

/// Per-document accumulator that is dense (indexed by doc id) when many
/// documents are expected and sparse otherwise, so selective queries do not pay
/// for an allocation proportional to the corpus.
pub(crate) enum DocAccumulator<T> {
    Dense { values: Vec<T>, touched: Vec<DocId> },
    Sparse(HashMap<DocId, T>),
}

impl<T: Copy + Default + PartialEq> DocAccumulator<T> {
    pub(crate) fn new(expected: usize, capacity: usize) -> Self {
        if expected.saturating_mul(8) >= capacity {
            Self::Dense {
                values: vec![T::default(); capacity],
                touched: Vec::new(),
            }
        } else {
            Self::Sparse(HashMap::with_capacity(expected))
        }
    }

    #[inline]
    pub(crate) fn entry(&mut self, doc: DocId) -> Option<&mut T> {
        match self {
            Self::Dense { values, touched } => {
                let value = values.get_mut(doc as usize)?;
                if *value == T::default() {
                    touched.push(doc);
                }
                Some(value)
            }
            Self::Sparse(values) => Some(values.entry(doc).or_default()),
        }
    }

    pub(crate) fn for_each(&self, mut visit: impl FnMut(DocId, T)) {
        match self {
            Self::Dense { values, touched } => {
                for &doc in touched {
                    if let Some(&value) = values.get(doc as usize) {
                        visit(doc, value);
                    }
                }
            }
            Self::Sparse(values) => {
                for (&doc, &value) in values {
                    visit(doc, value);
                }
            }
        }
    }
}

pub(crate) struct EvalResult {
    pub(crate) docs: RoaringBitmap,
    pub(crate) scores: Scores,
}

impl EvalResult {
    pub(crate) const fn filter(docs: RoaringBitmap) -> Self {
        Self {
            docs,
            scores: Scores::Zero,
        }
    }
}

impl Plan<'_> {
    /// Evaluates the plan over `allowed` (a subset of the live documents).
    /// `capacity` is the number of document slots (dense score size).
    pub(crate) fn evaluate(&self, allowed: &RoaringBitmap, capacity: usize) -> EvalResult {
        match self {
            Self::All => EvalResult::filter(allowed.clone()),
            Self::Docs(docs) => {
                EvalResult::filter(docs.map_or_else(RoaringBitmap::new, |docs| docs & allowed))
            }
            Self::Text(clause) => evaluate_text(clause, allowed, capacity),
            Self::Boost(plan, factor) => {
                let mut result = plan.evaluate(allowed, capacity);
                result.scores.scale(&result.docs, *factor);
                result
            }
            Self::Boolean(plan) => plan.evaluate(allowed, capacity),
        }
    }
}

impl BooleanPlan<'_> {
    fn evaluate(&self, allowed: &RoaringBitmap, capacity: usize) -> EvalResult {
        let mut docs = allowed.clone();
        for plan in &self.must_not {
            docs -= &plan.evaluate(&docs, capacity).docs;
        }
        for plan in &self.must_filters {
            docs &= plan.evaluate(&docs, capacity).docs;
        }
        let mut scores = Scores::Zero;
        for plan in &self.must_scored {
            let result = plan.evaluate(&docs, capacity);
            docs &= &result.docs;
            scores.add_from(&result.scores, &docs, capacity);
        }
        if self.should.is_empty() {
            return EvalResult { docs, scores };
        }
        let mut counts =
            (self.required > 0).then(|| DocAccumulator::<u16>::new(docs.len() as usize, capacity));
        let mut should_scores = Scores::Zero;
        for plan in &self.should {
            let result = plan.evaluate(&docs, capacity);
            if let Some(counts) = &mut counts {
                for doc in &result.docs {
                    if let Some(count) = counts.entry(doc) {
                        *count = count.saturating_add(1);
                    }
                }
            }
            should_scores.add_from(&result.scores, &result.docs, capacity);
        }
        if let Some(counts) = counts {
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
