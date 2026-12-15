use std::collections::HashMap;

use roaring::RoaringBitmap;

use crate::{
    analysis::Token,
    index::{DocId, TextIndex},
};

use super::{
    proximity::{PHRASE_TIER, Phrase, cluster_tier, ordered_terms},
    recall::TermCandidate,
};

/// Share of a clause's tokens a document has to match.
const MIN_SHOULD_MATCH_RATIO: f64 = 0.6;
/// BM25 term-frequency saturation.
const BM25_K1: f32 = 1.2;
/// BM25 length normalization.
const BM25_B: f32 = 0.75;

fn use_dense_storage(count: usize, capacity: usize) -> bool {
    count.saturating_mul(8) >= capacity
}

/// Per-document scores of an evaluated clause. Filters carry no scores at all,
/// selective text queries a sparse map, broad ones a dense vector.
#[derive(Debug)]
pub(super) enum Scores {
    Zero,
    Dense(Vec<f32>),
    Sparse(HashMap<DocId, f32>),
}

impl Scores {
    #[inline]
    pub(super) fn get(&self, doc: DocId) -> f32 {
        match self {
            Self::Zero => 0.0,
            Self::Dense(scores) => scores.get(doc as usize).copied().unwrap_or_default(),
            Self::Sparse(scores) => scores.get(&doc).copied().unwrap_or_default(),
        }
    }

    pub(super) fn scale(&mut self, docs: &RoaringBitmap, factor: f32) {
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
    pub(super) fn add_from(&mut self, other: &Self, docs: &RoaringBitmap, capacity: usize) {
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
pub(super) enum DocAccumulator<T> {
    Dense { values: Vec<T>, touched: Vec<DocId> },
    Sparse(HashMap<DocId, T>),
}

impl<T: Copy + Default + PartialEq> DocAccumulator<T> {
    pub(super) fn new(expected: usize, capacity: usize) -> Self {
        if use_dense_storage(expected, capacity) {
            Self::Dense {
                values: vec![T::default(); capacity],
                touched: Vec::new(),
            }
        } else {
            Self::Sparse(HashMap::with_capacity(expected))
        }
    }

    #[inline]
    pub(super) fn entry(&mut self, doc: DocId) -> Option<&mut T> {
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

    pub(super) fn for_each(&self, mut visit: impl FnMut(DocId, T)) {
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

pub(super) struct EvalResult {
    pub(super) docs: RoaringBitmap,
    pub(super) scores: Scores,
}

impl EvalResult {
    pub(super) const fn filter(docs: RoaringBitmap) -> Self {
        Self {
            docs,
            scores: Scores::Zero,
        }
    }
}

pub(super) fn score_tokens(
    index: &TextIndex,
    tokens: &[Token],
    token_candidates: &[Vec<TermCandidate>],
    allowed: &RoaringBitmap,
    capacity: usize,
) -> EvalResult {
    if tokens.is_empty() {
        return EvalResult::filter(RoaringBitmap::new());
    }
    let expected = token_candidates
        .iter()
        .flatten()
        .map(|candidate| index.postings(candidate.domain, candidate.term).len())
        .sum::<usize>();
    let mut matches = DocAccumulator::<(f32, usize)>::new(expected, capacity);
    let live_count = index.doc_count().max(1) as f32;
    let mut token_best: HashMap<DocId, f32> = HashMap::new();
    for candidates in token_candidates {
        // Several expansions of one query token (prefix readings, fuzzy
        // neighbours) count once per document: the best one, not the sum, so
        // polyphone-rich text cannot outscore a single true match.
        let expanded = candidates.len() > 1;
        token_best.clear();
        for candidate in candidates {
            let postings = index.postings(candidate.domain, candidate.term);
            if postings.is_empty() {
                continue;
            }
            let documents = postings.len() as f32;
            let idf = ((live_count - documents + 0.5) / (documents + 0.5) + 1.0).ln();
            let avg_len = index.total_length(candidate.domain) as f32 / live_count;
            for posting in postings {
                if !allowed.contains(posting.doc) {
                    continue;
                }
                let doc_len = index.field_length(posting.doc, candidate.domain) as f32;
                let contribution =
                    bm25(posting.freq as f32, doc_len, avg_len, idf) * candidate.weight;
                if expanded {
                    let best = token_best.entry(posting.doc).or_insert(0.0);
                    *best = best.max(contribution);
                } else if let Some(entry) = matches.entry(posting.doc) {
                    entry.1 += 1;
                    entry.0 += contribution;
                }
            }
        }
        for (doc, best) in token_best.drain() {
            if let Some(entry) = matches.entry(doc) {
                entry.1 += 1;
                entry.0 += best;
            }
        }
    }
    // Each token contributes at most once per document, including expansions.
    let required = ((tokens.len() as f64 * MIN_SHOULD_MATCH_RATIO).ceil() as usize).max(1);
    let ordered =
        (index.options.positions && tokens.len() >= 2).then(|| ordered_terms(index, tokens));
    let phrase = ordered.as_deref().and_then(Phrase::new);
    let mut docs = RoaringBitmap::new();
    let mut scored = Vec::new();
    let mut max_score = 0.0f32;
    matches.for_each(|doc, (score, count)| {
        if count < required {
            return;
        }
        docs.insert(doc);
        max_score = max_score.max(score);
        let state = index.doc_state(doc);
        let tier = match (state, ordered.as_deref()) {
            (Some(state), Some(ordered)) => {
                if count == tokens.len()
                    && phrase
                        .as_ref()
                        .is_some_and(|phrase| phrase.occurs_in(state))
                {
                    PHRASE_TIER
                } else {
                    cluster_tier(state, ordered)
                }
            }
            _ => 0.0,
        };
        scored.push((doc, score, tier));
    });
    // Bonuses are relative to the best plain score so tiers dominate BM25:
    // literal phrase (2x) > compact ordered cluster covering the query (up to
    // 1x) > partial cluster (up to 0.25x).
    let unit = max_score.max(f32::MIN_POSITIVE);
    let finish = |(doc, score, tier): (DocId, f32, f32)| (doc, score + tier * unit);
    let scores = if use_dense_storage(scored.len(), capacity) {
        let mut dense = vec![0.0; capacity];
        for (doc, score) in scored.into_iter().map(finish) {
            if let Some(slot) = dense.get_mut(doc as usize) {
                *slot = score;
            }
        }
        Scores::Dense(dense)
    } else {
        Scores::Sparse(scored.into_iter().map(finish).collect())
    };
    EvalResult { docs, scores }
}

fn bm25(freq: f32, doc_len: f32, avg_len: f32, idf: f32) -> f32 {
    let norm = if avg_len > 0.0 {
        doc_len / avg_len
    } else {
        0.0
    };
    idf * (freq * (BM25_K1 + 1.0)) / (freq + BM25_K1 * ((1.0 - BM25_B) + BM25_B * norm))
}

#[cfg(test)]
#[path = "../../tests/unit/search/scoring.rs"]
mod tests;
