use std::str::CharIndices;

use unicode_script::{Script as UniScript, UnicodeScript};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SegmentScript {
    Han,
    Hiragana,
    Katakana,
    Hangul,
    LatinDigit,
    Other,
}

impl SegmentScript {
    fn of(c: char) -> Self {
        if is_cjk_char(c) {
            return Self::Han;
        }
        match c.script() {
            UniScript::Hiragana => Self::Hiragana,
            UniScript::Katakana => Self::Katakana,
            UniScript::Hangul => Self::Hangul,
            UniScript::Latin => Self::LatinDigit,
            _ if c.is_ascii_alphanumeric() => Self::LatinDigit,
            _ => Self::Other,
        }
    }
}

/// Maximal runs of characters of the same [`SegmentScript`], as
/// `(script, start, end)` byte ranges covering the whole text.
pub(crate) fn script_runs(text: &str) -> ScriptRuns<'_> {
    ScriptRuns {
        len: text.len(),
        chars: text.char_indices(),
        pending: None,
    }
}

pub(crate) struct ScriptRuns<'a> {
    len: usize,
    chars: CharIndices<'a>,
    /// First character of the next run, already consumed from `chars`.
    pending: Option<(usize, SegmentScript)>,
}

impl Iterator for ScriptRuns<'_> {
    type Item = (SegmentScript, usize, usize);

    fn next(&mut self) -> Option<Self::Item> {
        let (start, script) = self.pending.take().or_else(|| {
            self.chars
                .next()
                .map(|(index, c)| (index, SegmentScript::of(c)))
        })?;
        for (index, c) in self.chars.by_ref() {
            let next = SegmentScript::of(c);
            if next != script {
                self.pending = Some((index, next));
                return Some((script, start, index));
            }
        }
        Some((script, start, self.len))
    }
}

pub(crate) fn is_kana(c: char) -> bool {
    matches!(c.script(), UniScript::Hiragana | UniScript::Katakana)
}

pub(crate) fn is_cjk_char(c: char) -> bool {
    matches!(
      c,
      '\u{3400}'..='\u{4DBF}'
        | '\u{4E00}'..='\u{9FFF}'
        | '\u{F900}'..='\u{FAFF}'
        | '\u{20000}'..='\u{2A6DF}'
        | '\u{2A700}'..='\u{2B73F}'
        | '\u{2B740}'..='\u{2B81F}'
        | '\u{2B820}'..='\u{2CEAF}'
    )
}

/// Character ending at byte offset `start` (a character boundary).
pub(crate) fn prev_char(text: &str, start: usize) -> Option<char> {
    text.get(..start)?.chars().next_back()
}

/// Character starting at byte offset `end` (a character boundary).
pub(crate) fn next_char(text: &str, end: usize) -> Option<char> {
    text.get(end..)?.chars().next()
}

/// Byte offset of every character of `text` plus `text.len()`, so character
/// `i` spans `bounds[i]..bounds[i + 1]`.
pub(crate) fn char_bounds(text: &str) -> Vec<usize> {
    text.char_indices()
        .map(|(index, _)| index)
        .chain(std::iter::once(text.len()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn script_runs_cover_the_text() {
        let text = "ab漢字かなカナ한글 x";
        let runs = script_runs(text).collect::<Vec<_>>();
        assert_eq!(
            runs,
            [
                (SegmentScript::LatinDigit, 0, 2),
                (SegmentScript::Han, 2, 8),
                (SegmentScript::Hiragana, 8, 14),
                (SegmentScript::Katakana, 14, 20),
                (SegmentScript::Hangul, 20, 26),
                (SegmentScript::Other, 26, 27),
                (SegmentScript::LatinDigit, 27, 28),
            ]
        );
        assert_eq!(script_runs("").count(), 0);
    }
}
