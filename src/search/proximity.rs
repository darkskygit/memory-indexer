//! Ranking bonuses from where query tokens occur in a document: a literal
//! phrase, or a compact ordered cluster of them.

use crate::{
    analysis::{TermDomain, Token},
    index::{TermId, TextDocState, TextIndex},
};

/// Bonus tier of a literal phrase match, in units of the best plain score.
pub(super) const PHRASE_TIER: f32 = 2.0;
/// Upper bonus of a compact ordered cluster covering the whole query.
const FULL_CLUSTER_TIER: f32 = 1.0;
/// Upper bonus of a partial cluster.
const PARTIAL_CLUSTER_TIER: f32 = 0.25;
/// Bytes that may be inserted between consecutive query tokens of a cluster
/// (three CJK characters).
const CLUSTER_MAX_EXTRA_BYTES: i64 = 9;
/// Query tokens a cluster may skip between two of its members.
const CLUSTER_MAX_SKIPPED: usize = 3;
/// Longest token (bytes) considered when bounding the cluster search window.
const CLUSTER_MAX_TOKEN_BYTES: i64 = 64;
/// Extra separator bytes tolerated between consecutive phrase tokens.
const PHRASE_GAP_SLACK: i64 = 3;

/// A query token resolved to its exact Original-domain term, in query order.
pub(super) struct OrderedToken {
    term: Option<TermId>,
    start: i64,
    end: i64,
}

pub(super) fn ordered_terms(index: &TextIndex, tokens: &[Token]) -> Vec<OrderedToken> {
    let mut ordered = tokens
        .iter()
        .map(|token| OrderedToken {
            term: index.exact_term(&token.term),
            start: i64::from(token.span.start),
            end: i64::from(token.span.end),
        })
        .collect::<Vec<_>>();
    ordered.sort_by_key(|token| (token.start, token.end));
    ordered
}

/// The query as phrase steps: each token's term and the byte gap expected
/// before it.
pub(super) struct Phrase {
    steps: Vec<(TermId, i64)>,
}

impl Phrase {
    /// `None` when a token has no exact term (no document holds the phrase).
    pub(super) fn new(ordered: &[OrderedToken]) -> Option<Self> {
        let mut steps = Vec::with_capacity(ordered.len());
        let mut previous_end: Option<i64> = None;
        for token in ordered {
            let gap = previous_end.map_or(0, |end| token.start - end);
            steps.push((token.term?, gap));
            previous_end = Some(token.end);
        }
        Some(Self { steps })
    }

    /// Whether one value of the document contains the query tokens in query
    /// order with the query's spacing: overlapping/adjacent tokens (CJK
    /// n-grams, `c`/`c#`) must keep their exact relative offsets, separated
    /// tokens may be apart by up to the query gap plus a small slack.
    pub(super) fn occurs_in(&self, state: &TextDocState) -> bool {
        let Some(&(first, _)) = self.steps.first() else {
            return false;
        };
        state.values.iter().any(|value| {
            value
                .occurrences(TermDomain::Original, first)
                .iter()
                .any(|anchor| {
                    let mut previous_end = i64::from(anchor.span.end);
                    for &(term, gap) in self.steps.iter().skip(1) {
                        let (low, high) = if gap <= 0 {
                            (previous_end + gap, previous_end + gap)
                        } else {
                            (previous_end + 1, previous_end + gap + PHRASE_GAP_SLACK)
                        };
                        let candidates = value.occurrences(TermDomain::Original, term);
                        let from =
                            candidates.partition_point(|entry| i64::from(entry.span.start) < low);
                        match candidates.get(from) {
                            Some(next) if i64::from(next.span.start) <= high => {
                                previous_end = i64::from(next.span.end);
                            }
                            _ => return false,
                        }
                    }
                    true
                })
        })
    }
}

/// Bonus tier from the best ordered cluster of query tokens in one value: a
/// chain of tokens in query order whose document positions follow the query's
/// relative layout with at most `CLUSTER_MAX_EXTRA_BYTES` inserted between
/// neighbours. Its coverage is the share of the query span the chain covers;
/// full coverage earns up to `FULL_CLUSTER_TIER` (less with more insertions),
/// partial coverage at most `PARTIAL_CLUSTER_TIER`. This separates
/// 移动端同步 from a block that merely contains the bigrams 动同/同步 elsewhere.
pub(super) fn cluster_tier(state: &TextDocState, ordered: &[OrderedToken]) -> f32 {
    let (Some(first), Some(last)) = (ordered.first(), ordered.iter().map(|t| t.end).max()) else {
        return 0.0;
    };
    let span = (last - first.start).max(1) as f32;
    let links = (ordered.len() as f32 - 1.0).max(1.0);
    let mut best = 0.0f32;
    for value in &state.values {
        let occurrences = ordered
            .iter()
            .map(|token| {
                token.term.map_or(&[][..], |term| {
                    value.occurrences(TermDomain::Original, term)
                })
            })
            .collect::<Vec<_>>();
        // chains[i][o]: best (covered bytes, inserted bytes) of a chain ending
        // at occurrence `o` of token `i`.
        let mut chains: Vec<Vec<(i64, i64)>> = Vec::with_capacity(ordered.len());
        for (i, token) in ordered.iter().enumerate() {
            let mut row = Vec::with_capacity(occurrences[i].len());
            for occurrence in occurrences[i] {
                let occurrence_start = i64::from(occurrence.span.start);
                let mut entry = (token.end - token.start, 0i64);
                for (j, previous) in ordered
                    .iter()
                    .enumerate()
                    .take(i)
                    .skip(i.saturating_sub(CLUSTER_MAX_SKIPPED + 1))
                {
                    let query_gap = token.start - previous.end;
                    // Only earlier occurrences that can end within the allowed
                    // window before this one are inspected.
                    let latest_end = occurrence_start - query_gap;
                    let earliest_start =
                        latest_end - CLUSTER_MAX_EXTRA_BYTES - CLUSTER_MAX_TOKEN_BYTES;
                    let earlier_all = occurrences[j];
                    let from = earlier_all
                        .partition_point(|entry| i64::from(entry.span.start) < earliest_start);
                    for (k, earlier) in earlier_all
                        .iter()
                        .enumerate()
                        .skip(from)
                        .take_while(|(_, entry)| i64::from(entry.span.start) <= latest_end)
                    {
                        let extra = occurrence_start - i64::from(earlier.span.end) - query_gap;
                        let allowed = if query_gap < 0 {
                            extra == 0
                        } else {
                            (0..=CLUSTER_MAX_EXTRA_BYTES).contains(&extra)
                        };
                        if !allowed {
                            continue;
                        }
                        let (covered, inserted) = chains[j][k];
                        let added = token.end - token.start.max(previous.end);
                        let candidate = (covered + added.max(0), inserted + extra);
                        if candidate.0 > entry.0
                            || (candidate.0 == entry.0 && candidate.1 < entry.1)
                        {
                            entry = candidate;
                        }
                    }
                }
                let coverage = entry.0 as f32 / span;
                let tier = if coverage >= 0.99 {
                    let gap_factor = 1.0
                        - 0.5
                            * (entry.1 as f32 / (CLUSTER_MAX_EXTRA_BYTES as f32 * links)).min(1.0);
                    FULL_CLUSTER_TIER * coverage.min(1.0) * gap_factor
                } else {
                    PARTIAL_CLUSTER_TIER * coverage
                };
                best = best.max(tier);
                row.push(entry);
            }
            chains.push(row);
        }
    }
    best
}
