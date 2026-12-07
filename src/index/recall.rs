//! Recall tables of a text field: the n-gram table behind fuzzy and in-term
//! substring recall, and per-domain ordered dictionaries behind prefix
//! expansion. Derived from the term table, never persisted.

use std::collections::{BTreeMap, HashMap};

use smol_str::SmolStr;
use strsim::normalized_levenshtein;

use crate::analysis::{PerDomain, TermDomain};

use super::TermId;

/// Upper bound on terms a single prefix expands to.
pub(crate) const MAX_PREFIX_EXPANSIONS: usize = 128;
/// Minimum normalized Levenshtein similarity of a fuzzy candidate (relaxed to
/// 0.5 for terms of at most two characters).
const FUZZY_SIMILARITY: f64 = 0.6;
/// Fuzzy candidates kept per query term.
const FUZZY_MAX_CANDIDATES: usize = 20;
/// Largest length difference (characters) of a fuzzy candidate.
const FUZZY_MAX_LEN_DIFF: usize = 2;

#[derive(Debug, Default)]
pub(crate) struct RecallIndex {
    /// Trigram (bigram for 2-char terms) -> Original-domain terms. Only built
    /// when `TextOptions::fuzzy` is enabled. Every term is registered at most
    /// once.
    pub(crate) ngrams: HashMap<SmolStr, Vec<TermId>>,
    pub(crate) ngram_registered: Vec<bool>,
    /// Per-domain ordered dictionaries of *live* terms (at least one posting in
    /// that domain) for prefix expansion. A term leaves a domain's dictionary
    /// when its last posting there is removed and re-enters when it revives, so
    /// dead terms never consume the expansion budget. Only built when
    /// `TextOptions::prefix` is enabled.
    pub(crate) ordered: PerDomain<BTreeMap<SmolStr, TermId>>,
}

impl RecallIndex {
    /// Registers `term` (`value`) in the n-gram table unless it already is.
    pub(crate) fn register_ngrams(&mut self, term: TermId, value: &str) {
        match self.ngram_registered.get_mut(term as usize) {
            Some(registered) if !*registered => *registered = true,
            _ => return,
        }
        for gram in unique_ngrams(value) {
            self.ngrams
                .entry(SmolStr::new(gram))
                .or_default()
                .push(term);
        }
    }

    /// Live terms of `domain` starting with `prefix`, in lexical order, capped.
    pub(crate) fn prefix_terms(&self, prefix: &str, domain: TermDomain) -> Vec<TermId> {
        if prefix.is_empty() {
            return Vec::new();
        }
        self.ordered[domain]
            .range::<str, _>((
                std::ops::Bound::Included(prefix),
                std::ops::Bound::Unbounded,
            ))
            .take_while(|(term, _)| term.starts_with(prefix))
            .map(|(_, id)| *id)
            .take(MAX_PREFIX_EXPANSIONS)
            .collect()
    }

    /// Terms containing `query` as a literal substring (other than `query`
    /// itself) among `is_live` terms, found via the rarest n-gram of the query
    /// (no term-table scan). Every match is kept: capping here (before
    /// postings, filters and paging) would silently drop documents whose only
    /// match is a later term.
    pub(crate) fn substring_terms(
        &self,
        terms: &[SmolStr],
        query: &str,
        is_live: impl Fn(TermId) -> bool,
    ) -> Vec<TermId> {
        // Every n-gram of the query must be indexed; scan the rarest bucket.
        let mut rarest: Option<&Vec<TermId>> = None;
        for gram in unique_ngrams(query) {
            let Some(bucket) = self.ngrams.get(gram) else {
                return Vec::new();
            };
            if rarest.is_none_or(|rarest| bucket.len() < rarest.len()) {
                rarest = Some(bucket);
            }
        }
        rarest
            .into_iter()
            .flatten()
            .copied()
            .filter(|&term| {
                is_live(term)
                    && terms
                        .get(term as usize)
                        .is_some_and(|value| value.as_str() != query && value.contains(query))
            })
            .collect()
    }

    /// Fuzzy recall over Original-domain terms with their similarity. Uses the
    /// n-gram table; only queries too short to have n-grams fall back to
    /// scanning the term table. `is_live` filters terms no live document
    /// references any more so they cannot crowd out real candidates.
    pub(crate) fn fuzzy_terms(
        &self,
        terms: &[SmolStr],
        query: &str,
        exact: Option<TermId>,
        is_live: impl Fn(TermId) -> bool,
    ) -> Vec<(TermId, f64)> {
        let grams = unique_ngrams(query);
        if grams.is_empty() {
            // Short-circuit only on a term that is still live; a deleted exact
            // term must not hide live near-misses.
            if let Some(term) = exact.filter(|term| is_live(*term)) {
                return vec![(term, 1.0)];
            }
            return scan_term_table(terms, query, is_live);
        }
        let query_len = query.chars().count();
        let threshold = similarity_threshold(query_len);
        let mut shared: HashMap<TermId, usize> = HashMap::new();
        for gram in &grams {
            for &candidate in self.ngrams.get(*gram).into_iter().flatten() {
                *shared.entry(candidate).or_insert(0) += 1;
            }
        }
        // Length-infeasible candidates are dropped before ranking so long terms
        // that merely share n-grams cannot crowd real near-misses out.
        let mut ranked = shared
            .into_iter()
            .filter_map(|(candidate, shared)| {
                let value = terms.get(candidate as usize)?.as_str();
                (length_feasible(query_len, value) && is_live(candidate))
                    .then_some((candidate, shared, value))
            })
            .collect::<Vec<_>>();
        // Deterministic order (shared n-gram count, then term text) so equal
        // corpora recall equal candidates regardless of term id assignment.
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.2.cmp(b.2)));
        ranked
            .into_iter()
            .take(FUZZY_MAX_CANDIDATES.saturating_mul(2))
            .filter_map(|(candidate, _, value)| {
                let similarity = normalized_levenshtein(value, query);
                (similarity >= threshold).then_some((candidate, similarity))
            })
            .take(FUZZY_MAX_CANDIDATES)
            .collect()
    }

    pub(crate) fn sizes(&self) -> (usize, usize) {
        (
            self.ngrams.values().map(Vec::len).sum(),
            self.ordered.values().map(BTreeMap::len).sum(),
        )
    }
}

fn scan_term_table(
    terms: &[SmolStr],
    query: &str,
    is_live: impl Fn(TermId) -> bool,
) -> Vec<(TermId, f64)> {
    let query_len = query.chars().count();
    let threshold = similarity_threshold(query_len);
    let mut candidates = (0..)
        .zip(terms)
        .filter_map(|(candidate, value): (TermId, &SmolStr)| {
            if !length_feasible(query_len, value) || !is_live(candidate) {
                return None;
            }
            let similarity = normalized_levenshtein(value, query);
            (similarity >= threshold).then_some((candidate, similarity, value.as_str()))
        })
        .collect::<Vec<_>>();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.2.cmp(b.2)));
    candidates
        .into_iter()
        .take(FUZZY_MAX_CANDIDATES)
        .map(|(candidate, similarity, _)| (candidate, similarity))
        .collect()
}

/// Distinct n-grams of `term`: its trigrams, or the whole term when it has
/// exactly two characters (so 2-character CJK words take part in lookups).
pub(crate) fn unique_ngrams(term: &str) -> Vec<&str> {
    let bounds = crate::analysis::char_bounds(term);
    let mut grams = match bounds.len() - 1 {
        0 | 1 => Vec::new(),
        2 => vec![term],
        _ => bounds
            .windows(4)
            .map(|window| &term[window[0]..window[3]])
            .collect(),
    };
    grams.sort_unstable();
    grams.dedup();
    grams
}

fn length_feasible(query_len: usize, candidate: &str) -> bool {
    query_len.abs_diff(candidate.chars().count()) <= FUZZY_MAX_LEN_DIFF
}

fn similarity_threshold(query_len: usize) -> f64 {
    if query_len <= 2 {
        FUZZY_SIMILARITY.min(0.5)
    } else {
        FUZZY_SIMILARITY
    }
}
