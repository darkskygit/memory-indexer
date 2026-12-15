use std::collections::{HashMap, HashSet};

use roaring::RoaringBitmap;
use strsim::normalized_levenshtein;

use crate::{
    SearchMode,
    analysis::{Span, TermDomain, Token, is_cjk_char},
    index::{TermId, TextIndex},
};

/// Minimum normalized Levenshtein similarity of a fuzzy candidate (relaxed to
/// 0.5 for terms of at most two characters).
const FUZZY_SIMILARITY: f64 = 0.6;
/// Fuzzy candidates kept per query term.
const FUZZY_MAX_CANDIDATES: usize = 20;
/// Largest length difference (characters) of a fuzzy candidate.
const FUZZY_MAX_LEN_DIFF: usize = 2;

/// Shortest query token (in chars) expanded as an Original-domain prefix.
const MIN_ORIGINAL_PREFIX_CHARS: usize = 2;
/// Shortest query token (in chars) matched as an in-term substring.
const MIN_SUBSTRING_CHARS: usize = 3;

const WEIGHT_EXACT: f32 = 1.0;
const WEIGHT_PINYIN_FULL: f32 = 0.9;
const WEIGHT_PINYIN_INITIALS: f32 = 0.8;
const WEIGHT_PINYIN_FULL_PREFIX: f32 = 0.85;
const WEIGHT_PINYIN_INITIALS_PREFIX: f32 = 0.75;
const WEIGHT_PREFIX: f32 = 0.8;
const WEIGHT_SUBSTRING: f32 = 0.75;
const WEIGHT_FUZZY: f32 = 0.7;

/// One recall candidate of a query token.
#[derive(Debug, Clone, Copy)]
pub(super) struct TermCandidate {
    pub(super) term: TermId,
    pub(super) domain: TermDomain,
    pub(super) weight: f32,
}

/// Recall candidates of one query token in `index` for `mode`, strongest
/// path per `(term, domain)`.
pub(super) fn text_candidates(
    index: &TextIndex,
    query: &str,
    mode: SearchMode,
    allowed: &RoaringBitmap,
) -> Vec<TermCandidate> {
    let mut candidates = Vec::new();
    let exact = index.exact_term(query);
    let eligible = |domain, term| {
        index
            .postings(domain, term)
            .iter()
            .any(|posting| allowed.contains(posting.doc))
    };
    let original = |term: TermId, weight: f32| TermCandidate {
        term,
        domain: TermDomain::Original,
        weight,
    };
    if matches!(
        mode,
        SearchMode::Exact | SearchMode::Auto | SearchMode::Hybrid
    ) && let Some(term) = exact
    {
        candidates.push(original(term, WEIGHT_EXACT));
    }
    if index.options.pinyin
        && matches!(
            mode,
            SearchMode::Pinyin | SearchMode::Auto | SearchMode::Hybrid
        )
    {
        if let Some(term) = exact {
            candidates.push(TermCandidate {
                term,
                domain: TermDomain::PinyinFull,
                weight: WEIGHT_PINYIN_FULL,
            });
            candidates.push(TermCandidate {
                term,
                domain: TermDomain::PinyinInitials,
                weight: WEIGHT_PINYIN_INITIALS,
            });
        }
        for (domain, weight) in [
            (TermDomain::PinyinFull, WEIGHT_PINYIN_FULL_PREFIX),
            (TermDomain::PinyinInitials, WEIGHT_PINYIN_INITIALS_PREFIX),
        ] {
            candidates.extend(
                index
                    .lexicon()
                    .prefix_terms(query, domain)
                    .filter(|&term| eligible(domain, term))
                    .map(|term| TermCandidate {
                        term,
                        domain,
                        weight,
                    }),
            );
        }
    }
    if matches!(
        mode,
        SearchMode::Fuzzy | SearchMode::Auto | SearchMode::Hybrid
    ) {
        let original_allowed = |term| eligible(TermDomain::Original, term);
        let chars = query.chars().count();
        if chars >= MIN_ORIGINAL_PREFIX_CHARS {
            candidates.extend(
                index
                    .lexicon()
                    .prefix_terms(query, TermDomain::Original)
                    .filter(|&term| original_allowed(term))
                    .map(|term| original(term, WEIGHT_PREFIX)),
            );
        }
        if index.options.fuzzy {
            if chars >= MIN_SUBSTRING_CHARS {
                candidates.extend(
                    substring_terms(index, query, original_allowed)
                        .into_iter()
                        .map(|term| original(term, WEIGHT_SUBSTRING)),
                );
            }
            candidates.extend(
                fuzzy_terms(index, query, exact, original_allowed)
                    .into_iter()
                    .map(|(term, similarity)| original(term, WEIGHT_FUZZY * similarity as f32)),
            );
        }
    }
    // Keep the strongest recall path per (term, domain).
    candidates.sort_unstable_by(|a, b| {
        (a.term, a.domain.index())
            .cmp(&(b.term, b.domain.index()))
            .then_with(|| b.weight.total_cmp(&a.weight))
    });
    candidates.dedup_by(|a, b| a.term == b.term && a.domain == b.domain);
    candidates
}

/// Search the rarest n-gram bucket for literal substrings.
fn substring_terms(
    index: &TextIndex,
    query: &str,
    eligible: impl Fn(TermId) -> bool,
) -> Vec<TermId> {
    index
        .lexicon()
        .ngram_buckets(query)
        .min_by_key(|bucket| bucket.len())
        .into_iter()
        .flatten()
        .copied()
        .filter(|&term| {
            eligible(term)
                && index
                    .term_text(term)
                    .is_some_and(|value| value != query && value.contains(query))
        })
        .collect()
}

/// Rank eligible original terms by shared n-grams and edit similarity.
fn fuzzy_terms(
    index: &TextIndex,
    query: &str,
    exact: Option<TermId>,
    eligible: impl Fn(TermId) -> bool,
) -> Vec<(TermId, f64)> {
    let mut buckets = index.lexicon().ngram_buckets(query).peekable();
    if buckets.peek().is_none() {
        // Short-circuit only on a term that is still live; a deleted exact
        // term must not hide live near-misses.
        if let Some(term) = exact.filter(|term| eligible(*term)) {
            return vec![(term, 1.0)];
        }
        return scan_term_table(index, query, eligible);
    }
    let query_len = query.chars().count();
    let threshold = similarity_threshold(query_len);
    let mut shared: HashMap<TermId, usize> = HashMap::new();
    for bucket in buckets {
        for &candidate in bucket {
            *shared.entry(candidate).or_insert(0) += 1;
        }
    }
    // Length-infeasible candidates are dropped before ranking so long terms
    // that merely share n-grams cannot crowd real near-misses out.
    let mut ranked = shared
        .into_iter()
        .filter_map(|(candidate, shared)| {
            let value = index.term_text(candidate)?;
            (length_feasible(query_len, value) && eligible(candidate))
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

fn scan_term_table(
    index: &TextIndex,
    query: &str,
    eligible: impl Fn(TermId) -> bool,
) -> Vec<(TermId, f64)> {
    let query_len = query.chars().count();
    let threshold = similarity_threshold(query_len);
    let mut candidates = index
        .terms()
        .filter_map(|(candidate, value)| {
            if !length_feasible(query_len, value) || !eligible(candidate) {
                return None;
            }
            let similarity = normalized_levenshtein(value, query);
            (similarity >= threshold).then_some((candidate, similarity, value))
        })
        .collect::<Vec<_>>();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.2.cmp(b.2)));
    candidates
        .into_iter()
        .take(FUZZY_MAX_CANDIDATES)
        .map(|(candidate, similarity, _)| (candidate, similarity))
        .collect()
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

/// Split overlapping Han bigrams once per character position.
pub(super) fn han_unigram_fallback(tokens: &[Token]) -> Option<Vec<Token>> {
    let mut out: Vec<Token> = Vec::new();
    if !tokens
        .iter()
        .any(|t| t.term.chars().nth(1).is_some() && t.term.chars().any(is_cjk_char))
    {
        return None;
    }
    let mut seen = HashSet::new();
    for token in tokens {
        if !token.term.chars().any(is_cjk_char) {
            out.push(token.clone());
            continue;
        }
        let mut offset = token.span.start as usize;
        for c in token.term.chars() {
            let span = Span::new(offset, offset + c.len_utf8());
            if seen.insert(span) {
                out.push(Token {
                    term: c.to_string(),
                    span,
                    domain: TermDomain::Original,
                });
            }
            offset += c.len_utf8();
        }
    }
    Some(out)
}

#[cfg(test)]
#[path = "../../tests/unit/search/recall.rs"]
mod tests;
