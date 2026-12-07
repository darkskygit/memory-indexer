#[cfg(feature = "chinese-jieba")]
use std::sync::LazyLock;

#[cfg(feature = "chinese-jieba")]
use jieba_rs::Jieba;

use super::{
    Span, TokenSink,
    dictionary::ScriptDictionary,
    normalize::normalize_into,
    script::{SegmentScript, char_bounds},
};

#[cfg(feature = "chinese-jieba")]
static JIEBA: LazyLock<Jieba> = LazyLock::new(Jieba::new);

/// Tokenizes one script run starting at byte `base` of the analyzed text.
/// `dictionary` is the run's script dictionary with its longest entry (chars).
pub(super) fn tokenize_run(
    run: &str,
    base: usize,
    script: SegmentScript,
    query: bool,
    dictionary: Option<(&ScriptDictionary, usize)>,
    sink: &mut TokenSink,
) {
    match script {
        SegmentScript::Han => tokenize_han(run, base, query, sink),
        SegmentScript::Hiragana | SegmentScript::Katakana | SegmentScript::Hangul => {
            match dictionary {
                Some((dictionary, max_chars)) if !dictionary.is_empty() => {
                    tokenize_with_dictionary(run, base, script, dictionary, max_chars, sink);
                }
                _ => char_ngrams(run, base, script, sink),
            }
        }
        SegmentScript::LatinDigit | SegmentScript::Other => normalize_into(run, base, script, sink),
    }
}

/// Splits a Han run with the jieba dictionary (search mode).
#[cfg(feature = "chinese-jieba")]
fn tokenize_han(run: &str, base: usize, _query: bool, sink: &mut TokenSink) {
    let bounds = char_bounds(run);
    for token in JIEBA.tokenize(run, jieba_rs::TokenizeMode::Search, false) {
        if let (Some(&start), Some(&end)) = (bounds.get(token.start), bounds.get(token.end))
            && let Some(raw) = run.get(start..end)
        {
            normalize_into(raw, base + start, SegmentScript::Han, sink);
        }
    }
}

/// Indexes a Han run dictionary-free as unigrams plus overlapping bigrams. A
/// query run longer than one character emits only its bigrams, which keeps
/// query token counts low while still matching every document bigram.
#[cfg(not(feature = "chinese-jieba"))]
fn tokenize_han(run: &str, base: usize, query: bool, sink: &mut TokenSink) {
    if query && run.chars().nth(1).is_some() {
        for window in char_bounds(run).windows(3) {
            normalize_into(
                &run[window[0]..window[2]],
                base + window[0],
                SegmentScript::Han,
                sink,
            );
        }
    } else {
        char_ngrams(run, base, SegmentScript::Han, sink);
    }
}

/// Every character, and every pair of adjacent characters, of `run`.
fn char_ngrams(run: &str, base: usize, script: SegmentScript, sink: &mut TokenSink) {
    let bounds = char_bounds(run);
    let chars = bounds.len() - 1;
    for i in 0..chars {
        normalize_into(
            &run[bounds[i]..bounds[i + 1]],
            base + bounds[i],
            script,
            sink,
        );
        if i + 1 < chars {
            normalize_into(
                &run[bounds[i]..bounds[i + 2]],
                base + bounds[i],
                script,
                sink,
            );
        }
    }
}

/// Greedy longest-match segmentation with `dictionary`; characters no entry
/// covers fall back to [`char_ngrams`], as does a run without any match.
fn tokenize_with_dictionary(
    run: &str,
    base: usize,
    script: SegmentScript,
    dictionary: &ScriptDictionary,
    max_chars: usize,
    sink: &mut TokenSink,
) {
    let bounds = char_bounds(run);
    let chars = bounds.len() - 1;
    let mut covered = vec![false; chars];
    let mut matched_any = false;
    let mut start = 0;
    while start < chars {
        let longest = chars.min(start + max_chars);
        let matched = (start + 1..=longest).rev().find(|&end| {
            dictionary
                .entries
                .contains(&run[bounds[start]..bounds[end]])
        });
        match matched {
            Some(end) => {
                matched_any = true;
                normalize_into(
                    &run[bounds[start]..bounds[end]],
                    base + bounds[start],
                    script,
                    sink,
                );
                covered[start..end].fill(true);
                start = end;
            }
            None => start += 1,
        }
    }
    if !matched_any {
        char_ngrams(run, base, script, sink);
        return;
    }
    let mut start = 0;
    while start < chars {
        if covered[start] {
            start += 1;
            continue;
        }
        let end = covered[start..]
            .iter()
            .position(|&covered| covered)
            .map_or(chars, |offset| start + offset);
        char_ngrams(
            &run[bounds[start]..bounds[end]],
            base + bounds[start],
            script,
            sink,
        );
        start = end;
    }
}

/// Language-style names such as `C#`, `F#` or `C++` lose their symbol during
/// normalization and would collapse into the bare letter. For an ASCII
/// alphanumeric token directly followed by one or two `#`/`+` characters (and
/// then a boundary) this adds the symbol-bearing token as well, so `C#` ranks
/// above plain `C` while `c` keeps matching both.
pub(super) fn append_symbol_suffix_tokens(text: &str, sink: &mut TokenSink) {
    const MAX_SUFFIX: usize = 2;
    let is_symbol = |byte: &u8| matches!(byte, b'#' | b'+');
    let bytes = text.as_bytes();
    let mut extra = Vec::new();
    for token in &sink.tokens {
        let Span { start, end } = token.span;
        let end = end as usize;
        if token.term.is_empty()
            || !token.term.bytes().all(|byte| byte.is_ascii_alphanumeric())
            || !bytes.get(end).is_some_and(is_symbol)
        {
            continue;
        }
        let suffix_len = bytes[end..]
            .iter()
            .take(MAX_SUFFIX)
            .take_while(|byte| is_symbol(byte))
            .count();
        let suffix_end = end + suffix_len;
        let boundary = text
            .get(suffix_end..)
            .and_then(|rest| rest.chars().next())
            .is_none_or(|next| !next.is_alphanumeric() && !matches!(next, '#' | '+'));
        if let Some(suffix) = text.get(end..suffix_end)
            && boundary
        {
            extra.push((
                format!("{}{suffix}", token.term),
                Span::new(start as usize, suffix_end),
            ));
        }
    }
    for (term, span) in extra {
        sink.push(term, span);
    }
}
