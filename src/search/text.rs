//! Text clauses: recall candidates of each query token and BM25 scoring with
//! phrase/cluster bonuses.

use std::collections::HashMap;

use roaring::RoaringBitmap;

use crate::{
    SearchMode,
    analysis::{Span, TermDomain, Token, is_cjk_char},
    index::{DocId, TermId, TextIndex},
};

use super::{
    doc_count,
    eval::{DocAccumulator, EvalResult, Scores},
    plan::{MAX_QUERY_TOKENS, TextClause},
    proximity::{PHRASE_TIER, Phrase, cluster_tier, ordered_terms},
};

/// Share of a clause's tokens a document has to match.
const MIN_SHOULD_MATCH_RATIO: f32 = 0.6;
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

/// BM25 term-frequency saturation.
const BM25_K1: f32 = 1.2;
/// BM25 length normalization.
const BM25_B: f32 = 0.75;

/// One recall candidate of a query token.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TermCandidate {
    pub(crate) term: TermId,
    pub(crate) domain: TermDomain,
    pub(crate) weight: f32,
}

pub(super) fn evaluate_text(
    clause: &TextClause<'_>,
    allowed: &RoaringBitmap,
    capacity: usize,
) -> EvalResult {
    let index = clause.index;
    let result = if clause.mode == SearchMode::Auto {
        let exact = score_tokens(index, &clause.tokens, SearchMode::Exact, allowed, capacity);
        if exact.docs.is_empty() {
            score_tokens(index, &clause.tokens, clause.mode, allowed, capacity)
        } else {
            exact
        }
    } else {
        score_tokens(index, &clause.tokens, clause.mode, allowed, capacity)
    };
    if result.docs.is_empty()
        && clause.may_fall_back()
        && let Some(unigrams) = &clause.unigrams
    {
        // Dictionary-free last resort: the Han bigrams of the query did not
        // co-occur, so retry on the single-character postings the index
        // already holds (e.g. 块锚点 -> 块级评论锚点), ranked by clustering.
        let fallback = score_tokens(index, unigrams, SearchMode::Exact, allowed, capacity);
        if !fallback.docs.is_empty() {
            clause.fell_back.set(true);
        }
        return fallback;
    }
    result
}

fn score_tokens(
    index: &TextIndex,
    tokens: &[Token],
    mode: SearchMode,
    allowed: &RoaringBitmap,
    capacity: usize,
) -> EvalResult {
    if tokens.is_empty() {
        return EvalResult::filter(RoaringBitmap::new());
    }
    let token_candidates = tokens
        .iter()
        .map(|token| text_candidates(index, &token.term, mode))
        .collect::<Vec<_>>();
    let estimated_postings = token_candidates
        .iter()
        .flatten()
        .map(|candidate| index.postings(candidate.domain, candidate.term).len())
        .fold(0usize, usize::saturating_add);
    let expected = estimated_postings.min(doc_count(allowed));
    let mut matches = DocAccumulator::<(f32, u64)>::new(expected, capacity);
    let live_count = index.exists.len().max(1) as f32;
    let mut token_best: HashMap<DocId, f32> = HashMap::new();
    for (bit, candidates) in token_bits().zip(&token_candidates) {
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
            let avg_len = index.total_lengths[candidate.domain] as f32 / live_count;
            for posting in postings {
                if !allowed.contains(posting.doc) {
                    continue;
                }
                let doc_len = index
                    .field_lengths
                    .get(posting.doc as usize)
                    .map_or(0.0, |lengths| lengths[candidate.domain] as f32);
                let contribution =
                    bm25(posting.freq as f32, doc_len, avg_len, idf) * candidate.weight;
                if expanded {
                    let best = token_best.entry(posting.doc).or_insert(0.0);
                    *best = best.max(contribution);
                } else if let Some(entry) = matches.entry(posting.doc) {
                    entry.1 |= bit;
                    entry.0 += contribution;
                }
            }
        }
        for (doc, best) in token_best.drain() {
            if let Some(entry) = matches.entry(doc) {
                entry.1 |= bit;
                entry.0 += best;
            }
        }
    }
    let required = ((tokens.len() as f32 * MIN_SHOULD_MATCH_RATIO).ceil() as u32).max(1);
    let all_tokens = token_bits()
        .take(tokens.len())
        .fold(0, |mask, bit| mask | bit);
    let ordered =
        (index.options.positions && tokens.len() >= 2).then(|| ordered_terms(index, tokens));
    let phrase = ordered.as_deref().and_then(Phrase::new);
    let mut docs = RoaringBitmap::new();
    let mut scored = Vec::new();
    let mut max_score = 0.0f32;
    matches.for_each(|doc, (score, mask)| {
        if mask.count_ones() < required {
            return;
        }
        docs.insert(doc);
        max_score = max_score.max(score);
        let state = index.doc_states.get(doc as usize).and_then(Option::as_ref);
        let tier = match (state, ordered.as_deref()) {
            (Some(state), Some(ordered)) => {
                if mask == all_tokens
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
    let scores = if scored.len().saturating_mul(8) >= capacity {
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

/// The match-mask bit of each query token (tokens past the 64th share none).
fn token_bits() -> impl Iterator<Item = u64> {
    (0..u32::MAX).map(|index| 1u64.checked_shl(index).unwrap_or(0))
}

fn bm25(freq: f32, doc_len: f32, avg_len: f32, idf: f32) -> f32 {
    let norm = if avg_len > 0.0 {
        doc_len / avg_len
    } else {
        0.0
    };
    idf * (freq * (BM25_K1 + 1.0)) / (freq + BM25_K1 * ((1.0 - BM25_B) + BM25_B * norm))
}

/// Recall candidates of one query token in `index` for `mode`, strongest
/// path per `(term, domain)`.
pub(crate) fn text_candidates(
    index: &TextIndex,
    query: &str,
    mode: SearchMode,
) -> Vec<TermCandidate> {
    let mut candidates = Vec::new();
    let exact = index.exact_term(query);
    let original = |term: TermId, weight: f32| TermCandidate {
        term,
        domain: TermDomain::Original,
        weight,
    };
    if mode == SearchMode::Auto
        && let Some(term) = exact
        && index.is_live_in(TermDomain::Original, term)
    {
        return vec![original(term, WEIGHT_EXACT)];
    }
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
                    .recall
                    .prefix_terms(query, domain)
                    .into_iter()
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
        let is_live = |term| index.is_live_in(TermDomain::Original, term);
        let chars = query.chars().count();
        if chars >= MIN_ORIGINAL_PREFIX_CHARS {
            candidates.extend(
                index
                    .recall
                    .prefix_terms(query, TermDomain::Original)
                    .into_iter()
                    .map(|term| original(term, WEIGHT_PREFIX)),
            );
        }
        if index.options.fuzzy {
            if chars >= MIN_SUBSTRING_CHARS {
                candidates.extend(
                    index
                        .recall
                        .substring_terms(&index.terms, query, is_live)
                        .into_iter()
                        .map(|term| original(term, WEIGHT_SUBSTRING)),
                );
            }
            candidates.extend(
                index
                    .recall
                    .fuzzy_terms(&index.terms, query, exact, is_live)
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

/// Splits the Han bigram tokens of a dictionary-free query into single
/// characters (kept once per position); other tokens are kept as is. `None`
/// when no Han token has more than one character: the fallback would then
/// repeat the same tokens.
pub(super) fn han_unigram_fallback(tokens: &[Token]) -> Option<Vec<Token>> {
    let mut out: Vec<Token> = Vec::new();
    let mut split = false;
    for token in tokens {
        if !token.term.chars().any(is_cjk_char) {
            out.push(token.clone());
            continue;
        }
        split |= token.term.chars().nth(1).is_some();
        let mut offset = token.span.start as usize;
        for c in token.term.chars() {
            let span = Span::new(offset, offset + c.len_utf8());
            if !out.iter().any(|seen| seen.span == span) {
                out.push(Token {
                    term: c.to_string(),
                    span,
                    domain: TermDomain::Original,
                });
            }
            offset += c.len_utf8();
        }
    }
    (split && out.len() <= MAX_QUERY_TOKENS).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokens(terms: &[(&str, usize)]) -> Vec<Token> {
        terms
            .iter()
            .map(|&(term, start)| Token {
                term: term.into(),
                span: Span::new(start, start + term.len()),
                domain: TermDomain::Original,
            })
            .collect()
    }

    #[test]
    fn unigram_fallback_needs_a_multi_character_han_token() {
        // Single characters (alone or beside other words) have nothing to split.
        assert!(han_unigram_fallback(&tokens(&[("云", 0)])).is_none());
        assert!(han_unigram_fallback(&tokens(&[("quasar", 0), ("云", 7)])).is_none());
        assert!(han_unigram_fallback(&tokens(&[("quasar", 0)])).is_none());
        let split = han_unigram_fallback(&tokens(&[("块锚", 0), ("锚点", 3)]))
            .unwrap_or_default()
            .into_iter()
            .map(|token| token.term)
            .collect::<Vec<_>>();
        assert_eq!(split, ["块", "锚", "点"]);
    }

    #[test]
    fn bm25_constants_match_the_tuned_formula() {
        // The named constants reproduce the original literal formula exactly.
        for (freq, doc_len, avg_len, idf) in [(1.0, 3.0, 4.5, 1.7), (3.0, 10.0, 2.0, 0.3)] {
            let norm = doc_len / avg_len;
            let literal = idf * (freq * 2.2) / (freq + 1.2 * (0.25 + 0.75 * norm));
            assert_eq!(
                bm25(freq, doc_len, avg_len, idf).to_bits(),
                literal.to_bits()
            );
        }
    }
}
