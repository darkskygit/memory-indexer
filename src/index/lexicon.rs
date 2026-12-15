//! Recall tables of a text field: the n-gram table behind fuzzy and in-term
//! substring recall, and per-domain ordered dictionaries behind prefix
//! expansion. Derived from the term table, never persisted.

use std::collections::{BTreeMap, HashMap};

use smol_str::SmolStr;

use crate::analysis::{PerDomain, TermDomain};

use super::{TermId, maintenance::hash_map_bytes};

#[derive(Debug, Default)]
pub(crate) struct Lexicon {
    /// Trigram (bigram for 2-char terms) -> Original-domain terms. Only built
    /// when `TextOptions::fuzzy` is enabled. Every term is registered at most
    /// once.
    pub(super) ngrams: HashMap<SmolStr, Vec<TermId>>,
    pub(super) ngram_registered: Vec<bool>,
    /// Live terms in lexical order for prefix expansion.
    pub(super) ordered: PerDomain<BTreeMap<SmolStr, TermId>>,
}

impl Lexicon {
    /// Registers `term` (`value`) in the n-gram table unless it already is.
    pub(super) fn register_ngrams(&mut self, term: TermId, value: &str) {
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

    pub(crate) fn prefix_terms<'a>(
        &'a self,
        prefix: &'a str,
        domain: TermDomain,
    ) -> impl Iterator<Item = TermId> + 'a {
        self.ordered[domain]
            .range::<str, _>((
                std::ops::Bound::Included(prefix),
                std::ops::Bound::Unbounded,
            ))
            .take_while(move |(term, _)| !prefix.is_empty() && term.starts_with(prefix))
            .map(|(_, id)| *id)
    }

    pub(crate) fn ngram_buckets<'a>(
        &'a self,
        query: &'a str,
    ) -> impl Iterator<Item = &'a [TermId]> {
        unique_ngrams(query)
            .into_iter()
            .map(|gram| self.ngrams.get(gram).map_or(&[][..], Vec::as_slice))
    }

    pub(super) fn sizes(&self) -> (usize, usize) {
        (
            self.ngrams.values().map(Vec::len).sum(),
            self.ordered.values().map(BTreeMap::len).sum(),
        )
    }

    pub(super) fn memory_usage_bytes(&self) -> usize {
        let mut bytes = hash_map_bytes::<SmolStr, Vec<TermId>>(self.ngrams.capacity());
        bytes += self
            .ngrams
            .values()
            .map(|terms| terms.capacity() * size_of::<TermId>())
            .sum::<usize>();
        bytes += self.ngram_registered.capacity();
        // BTreeMap nodes hold up to 11 entries; assume ~2/3 occupancy.
        bytes += self.sizes().1 * (size_of::<SmolStr>() + size_of::<TermId>()) * 3 / 2;
        bytes
    }
}

/// Distinct n-grams of `term`: its trigrams, or the whole term when it has
/// exactly two characters (so 2-character CJK words take part in lookups).
fn unique_ngrams(term: &str) -> Vec<&str> {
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
