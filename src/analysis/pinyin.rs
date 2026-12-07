use std::collections::HashSet;

#[cfg(feature = "pinyin")]
use pinyin::{ToPinyin, ToPinyinMulti};

use super::{
    DICTIONARY_FREE_HAN, Span, TermDomain, Token,
    script::{SegmentScript, char_bounds, is_cjk_char, is_kana, next_char, prev_char},
};

/// Longest Han run (characters) whose whole-run pinyin is derived.
const MAX_CJK_SPAN_DERIVATION_CHARS: usize = 32;
/// Window length (characters) for dictionary-free pinyin derivation.
const PINYIN_WINDOW_CHARS: usize = 4;
#[cfg(feature = "pinyin")]
const MAX_PINYIN_VARIANTS: usize = 4;
#[cfg(feature = "pinyin")]
const MAX_PINYIN_VARIANT_LEN: usize = 48;
#[cfg(feature = "pinyin")]
const MAX_POLYPHONIC_CHARS: usize = 4;
#[cfg(feature = "pinyin")]
const MAX_TOKEN_CHARS_FOR_PINYIN: usize = 16;

/// Adds the pinyin readings of the Han parts of `text` after the Original
/// `drafts` they belong to.
///
/// Dictionary-free with `windows` (the field has prefix expansion), readings
/// come from sliding windows over each Han run; otherwise from the tokens
/// themselves plus each whole run.
pub(super) fn with_variants(
    text: &str,
    drafts: Vec<Token>,
    runs: &[(SegmentScript, usize, usize)],
    windows: bool,
) -> Vec<Token> {
    let han_runs = runs
        .iter()
        .filter(|(script, ..)| *script == SegmentScript::Han)
        .map(|&(_, start, end)| (start, end))
        .collect::<Vec<_>>();
    let windows = DICTIONARY_FREE_HAN && windows;
    let mut covered_runs = HashSet::new();
    let mut tokens = Vec::with_capacity(drafts.len() * 2);
    for draft in drafts {
        let span = draft.span;
        let all_han = draft.term.chars().all(is_cjk_char);
        if all_han {
            covered_runs.insert(span);
        }
        let derive = draft.term.chars().any(is_cjk_char)
            && !(windows && all_han)
            && !(DICTIONARY_FREE_HAN && !windows && is_inner_unigram(&draft.term, span, &han_runs))
            && should_derive_for_span(text, span.range());
        let readings = if derive {
            variants(&draft.term)
        } else {
            Vec::new()
        };
        tokens.push(draft);
        push_variants(readings, span, &mut tokens);
    }
    for &(start, end) in &han_runs {
        let span = Span::new(start, end);
        let covered_by_windows = windows && push_window_variants(text, start..end, &mut tokens);
        if covered_runs.contains(&span)
            || covered_by_windows
            || text[start..end].chars().count() > MAX_CJK_SPAN_DERIVATION_CHARS
            || !should_derive_for_span(text, start..end)
        {
            continue;
        }
        push_variants(variants(&text[start..end]), span, &mut tokens);
    }
    tokens
}

fn push_variants(readings: Vec<(String, String)>, span: Span, tokens: &mut Vec<Token>) {
    for (full, initials) in readings {
        let distinct_initials = !initials.is_empty() && initials != full;
        if !full.is_empty() {
            tokens.push(Token {
                term: full,
                span,
                domain: TermDomain::PinyinFull,
            });
        }
        if distinct_initials {
            tokens.push(Token {
                term: initials,
                span,
                domain: TermDomain::PinyinInitials,
            });
        }
    }
}

/// Dictionary-free mode: derives pinyin for a window of up to
/// `PINYIN_WINDOW_CHARS` characters starting at every character of the Han
/// run. Every word of up to that many characters is then a pinyin prefix of
/// some derived term, wherever it sits in a long sentence (`kehuduan` finds
/// 客户端 in a 20+ character run), while each derived term stays short enough
/// for polyphone expansion. Returns whether the windows cover the whole run.
fn push_window_variants(text: &str, run: std::ops::Range<usize>, tokens: &mut Vec<Token>) -> bool {
    let Some(slice) = text.get(run.clone()) else {
        return false;
    };
    let bounds = char_bounds(slice);
    let chars = bounds.len() - 1;
    // A Han run holds no kana, so only the windows at its edges can touch
    // kana (see `should_derive_for_span`).
    let kana_before = prev_char(text, run.start).is_some_and(is_kana);
    let kana_after = next_char(text, run.end).is_some_and(is_kana);
    for start in 0..chars {
        let end = (start + PINYIN_WINDOW_CHARS).min(chars);
        if (start == 0 && kana_before) || (end == chars && kana_after) {
            continue;
        }
        let window = &slice[bounds[start]..bounds[end]];
        let span = Span::new(run.start + bounds[start], run.start + bounds[end]);
        push_variants(variants(window), span, tokens);
    }
    chars <= PINYIN_WINDOW_CHARS
}

/// Dictionary-free mode without windows: pinyin comes from the bigram tokens
/// (plus the whole run). A single character that starts a bigram only adds
/// very common one-syllable postings, so it is skipped; the last character of
/// a run and lone characters keep their pinyin.
fn is_inner_unigram(term: &str, span: Span, runs: &[(usize, usize)]) -> bool {
    let mut chars = term.chars();
    if chars.next().is_none() || chars.next().is_some() {
        return false;
    }
    let range = span.range();
    let index = runs.partition_point(|run| run.1 <= range.start);
    runs.get(index)
        .is_some_and(|run| run.0 <= range.start && range.end < run.1)
}

/// Han text in or next to kana is Japanese: no pinyin.
fn should_derive_for_span(text: &str, span: std::ops::Range<usize>) -> bool {
    let Some(slice) = text.get(span.clone()).filter(|slice| !slice.is_empty()) else {
        return false;
    };
    !slice.chars().any(is_kana)
        && !prev_char(text, span.start).is_some_and(is_kana)
        && !next_char(text, span.end).is_some_and(is_kana)
}

/// `(full, initials)` pinyin readings of a Han term. Empty without the
/// `pinyin` feature.
#[cfg(not(feature = "pinyin"))]
fn variants(_term: &str) -> Vec<(String, String)> {
    Vec::new()
}

/// Number of leading characters of `base` whose pinyin readings spell `query`
/// (full syllables, or first letters when `initials`). The last syllable may be
/// partial, so `yidon` on 移动端 covers two characters. `None` when no reading
/// combination matches.
#[cfg(not(feature = "pinyin"))]
pub(crate) fn pinyin_prefix_char_count(
    _base: &str,
    _query: &str,
    _initials: bool,
) -> Option<usize> {
    None
}

#[cfg(feature = "pinyin")]
pub(crate) fn pinyin_prefix_char_count(base: &str, query: &str, initials: bool) -> Option<usize> {
    const MAX_CHARS: usize = 32;
    const MAX_STEPS: usize = 256;

    /// Depth-first match over per-character readings. `budget` caps the number
    /// of visited states so dense polyphonic runs cannot backtrack
    /// exponentially; running out yields `None` (caller keeps the whole span).
    fn walk(readings: &[Vec<&str>], index: usize, rest: &str, budget: &mut usize) -> Option<usize> {
        if rest.is_empty() {
            return Some(index);
        }
        *budget = budget.checked_sub(1)?;
        for reading in readings.get(index)? {
            if let Some(next) = rest.strip_prefix(reading) {
                if let Some(count) = walk(readings, index + 1, next, budget) {
                    return Some(count);
                }
                if *budget == 0 {
                    return None;
                }
            } else if reading.starts_with(rest) {
                return Some(index + 1);
            }
        }
        None
    }

    if query.is_empty() {
        return None;
    }
    let reading = |pinyin: pinyin::Pinyin| {
        if initials {
            pinyin.first_letter()
        } else {
            pinyin.plain()
        }
    };
    // Every reading consumes at least one byte of `query`, so no walk looks
    // past its first `query.len()` characters.
    let readings = base
        .chars()
        .take(MAX_CHARS.min(query.len()))
        .map(|c| {
            let mut out: Vec<&'static str> = Vec::new();
            for value in c.to_pinyin_multi().into_iter().flatten().map(reading) {
                if !out.contains(&value) {
                    out.push(value);
                }
            }
            if out.is_empty()
                && let Some(pinyin) = c.to_pinyin()
            {
                out.push(reading(pinyin));
            }
            out
        })
        .collect::<Vec<_>>();
    let mut budget = MAX_STEPS;
    walk(&readings, 0, query, &mut budget)
}

#[cfg(feature = "pinyin")]
fn variants(term: &str) -> Vec<(String, String)> {
    fn expand(
        per_char: &[Vec<pinyin::Pinyin>],
        full: &mut String,
        initials: &mut String,
        out: &mut Vec<(String, String)>,
    ) {
        let Some((options, rest)) = per_char.split_first() else {
            // Every step keeps `full` within MAX_PINYIN_VARIANT_LEN.
            if !out.iter().any(|(f, i)| f == full && i == initials) {
                out.push((full.clone(), initials.clone()));
            }
            return;
        };
        let (full_len, initials_len) = (full.len(), initials.len());
        for pinyin in options {
            full.push_str(pinyin.plain());
            initials.push_str(pinyin.first_letter());
            if full.len() <= MAX_PINYIN_VARIANT_LEN {
                expand(rest, full, initials, out);
            }
            full.truncate(full_len);
            initials.truncate(initials_len);
            if out.len() >= MAX_PINYIN_VARIANTS {
                break;
            }
        }
    }

    let chars = term.chars().collect::<Vec<_>>();
    if chars.is_empty() || chars.len() > MAX_TOKEN_CHARS_FOR_PINYIN {
        return Vec::new();
    }
    // Avoid combinatorial explosion: only expand polyphones of short tokens.
    if chars.len() > MAX_POLYPHONIC_CHARS {
        return single_variant(&chars).into_iter().collect();
    }
    let mut per_char = Vec::with_capacity(chars.len());
    for c in &chars {
        let mut options = c
            .to_pinyin_multi()
            .map(|multi| multi.into_iter().collect::<Vec<_>>())
            .unwrap_or_default();
        if options.is_empty() {
            let Some(pinyin) = c.to_pinyin() else {
                return Vec::new();
            };
            options.push(pinyin);
        }
        per_char.push(options);
    }
    let mut variants = Vec::new();
    expand(
        &per_char,
        &mut String::new(),
        &mut String::new(),
        &mut variants,
    );
    if variants.is_empty() {
        single_variant(&chars).into_iter().collect()
    } else {
        variants
    }
}

#[cfg(feature = "pinyin")]
fn single_variant(chars: &[char]) -> Option<(String, String)> {
    let mut full = String::new();
    let mut initials = String::new();
    for c in chars {
        let pinyin = c.to_pinyin()?;
        full.push_str(pinyin.plain());
        initials.push_str(pinyin.first_letter());
    }
    Some((full, initials))
}

#[cfg(all(test, feature = "pinyin"))]
mod tests {
    use super::*;

    #[test]
    fn prefix_char_count_handles_polyphones_and_budget() {
        assert_eq!(
            pinyin_prefix_char_count("移动端同步", "yidong", false),
            Some(2)
        );
        assert_eq!(pinyin_prefix_char_count("移动端同步", "ydd", true), Some(3));
        // 重 is zhong/chong, 行 is xing/hang: the matching readings are found.
        assert_eq!(
            pinyin_prefix_char_count("重庆银行", "chongqingyinhang", false),
            Some(4)
        );
        assert_eq!(pinyin_prefix_char_count("重庆银行", "chongxx", false), None);
        // A long run of polyphonic characters whose readings never reach the
        // query's tail terminates within the step budget.
        let dense = "行".repeat(32);
        let query = "hang".repeat(31) + "zzz";
        assert_eq!(pinyin_prefix_char_count(&dense, &query, false), None);
    }

    #[test]
    fn variants_expand_polyphones_once() {
        let readings = variants("重庆");
        assert!(readings.iter().any(|(full, _)| full == "chongqing"));
        assert!(readings.len() <= MAX_PINYIN_VARIANTS);
        let mut unique = readings.clone();
        unique.dedup();
        assert_eq!(unique, readings);
    }
}
