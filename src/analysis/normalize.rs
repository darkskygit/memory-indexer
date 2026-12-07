use unicode_normalization::{UnicodeNormalization, char::is_combining_mark};

use super::{Span, TokenSink, script::SegmentScript};

/// Shortest word run tested for being an identifier (kept whole).
const ID_LIKE_MIN_LEN: usize = 8;
/// From this length a low-vowel run is an identifier regardless of its classes.
const ID_LIKE_LEN_RELAXED: usize = 16;

const CLASS_UPPER: u8 = 1 << 0;
const CLASS_LOWER: u8 = 1 << 1;
const CLASS_DIGIT: u8 = 1 << 2;

/// Statistics of one ASCII word run deciding whether it is an identifier
/// (hash, uuid, generated id) that must not be split at `_`/`-`.
#[derive(Default)]
struct IdLikeDetector {
    len: usize,
    alpha: u32,
    vowels: u32,
    classes: u8,
}

impl IdLikeDetector {
    /// Counts one byte of a word run (alphanumeric, `_` or `-`).
    fn push(&mut self, byte: u8) {
        self.len += 1;
        match byte {
            b'a'..=b'z' | b'A'..=b'Z' => {
                self.alpha += 1;
                self.classes |= if byte.is_ascii_lowercase() {
                    CLASS_LOWER
                } else {
                    CLASS_UPPER
                };
                self.vowels += u32::from(matches!(
                    byte.to_ascii_lowercase(),
                    b'a' | b'e' | b'i' | b'o' | b'u' | b'y'
                ));
            }
            b'0'..=b'9' => self.classes |= CLASS_DIGIT,
            _ => {}
        }
    }

    fn is_id_like(&self) -> bool {
        if self.len < ID_LIKE_MIN_LEN {
            return false;
        }
        // relaxed: vowels/alpha <= 0.30  <=> 10*vowels <= 3*alpha
        // strict : vowels/alpha <= 0.25  <=> 4*vowels <= alpha
        let low_vowel_relaxed = self.alpha == 0 || self.vowels * 10 <= self.alpha * 3;
        let low_vowel_strict = self.alpha == 0 || self.vowels * 4 <= self.alpha;
        (self.len >= ID_LIKE_LEN_RELAXED && low_vowel_relaxed)
            || (self.classes.count_ones() >= 2 && low_vowel_strict)
    }
}

/// Normalizes `raw` (starting at byte `base` of the analyzed text) into
/// tokens: ASCII text splits into words (identifiers kept whole, other words
/// split at `_`/`-`), other-script text into alphanumeric runs, and a run of a
/// single script stays one token.
pub(super) fn normalize_into(raw: &str, base: usize, script: SegmentScript, sink: &mut TokenSink) {
    if raw.is_ascii() {
        ascii_words(raw, base, sink);
    } else if script == SegmentScript::Other {
        unicode_words(raw, base, sink);
    } else if raw.chars().any(char::is_alphanumeric) {
        push_normalized(raw, base, sink);
    }
}

fn ascii_words(raw: &str, base: usize, sink: &mut TokenSink) {
    let bytes = raw.as_bytes();
    let is_word = |byte: u8| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-');
    let mut parts: Vec<(usize, usize)> = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        while i < bytes.len() && !is_word(bytes[i]) {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        // One pass finds the run end, gathers the id-like statistics and
        // records the alphanumeric parts used when the run is split at `_`/`-`.
        let start = i;
        parts.clear();
        let mut stats = IdLikeDetector::default();
        let mut part_start: Option<usize> = None;
        while i < bytes.len() && is_word(bytes[i]) {
            let byte = bytes[i];
            stats.push(byte);
            if matches!(byte, b'_' | b'-') {
                if let Some(part) = part_start.take() {
                    parts.push((part, i));
                }
            } else if part_start.is_none() {
                part_start = Some(i);
            }
            i += 1;
        }
        if let Some(part) = part_start {
            parts.push((part, i));
        }
        if stats.is_id_like() {
            push_normalized(&raw[start..i], base + start, sink);
        } else {
            for &(part_start, part_end) in &parts {
                push_normalized(&raw[part_start..part_end], base + part_start, sink);
            }
        }
    }
}

fn unicode_words(raw: &str, base: usize, sink: &mut TokenSink) {
    let is_word = |c: char| c.is_alphanumeric() || is_combining_mark(c);
    let mut start: Option<usize> = None;
    for (index, c) in raw.char_indices() {
        match (is_word(c), start) {
            (true, None) => start = Some(index),
            (false, Some(word)) => {
                push_normalized(&raw[word..index], base + word, sink);
                start = None;
            }
            _ => {}
        }
    }
    if let Some(word) = start {
        push_normalized(&raw[word..], base + word, sink);
    }
}

fn push_normalized(raw: &str, start: usize, sink: &mut TokenSink) {
    let mut term = String::with_capacity(raw.len());
    normalize_chars(raw, |c, _| term.push(c));
    if !term.is_empty() {
        sink.push(term, Span::new(start, start + raw.len()));
    }
}

/// Emits the normalized characters of `raw` (diacritics stripped, NFKC,
/// lowercase), each with the byte offset of the raw character it came from.
fn normalize_chars(raw: &str, mut emit: impl FnMut(char, usize)) {
    let mut decomposed = String::new();
    for (offset, c) in raw.char_indices() {
        decomposed.clear();
        decomposed.extend(std::iter::once(c).nfkd().filter(|d| !is_combining_mark(*d)));
        for lower in decomposed.nfkc().flat_map(char::to_lowercase) {
            emit(lower, offset);
        }
    }
}

/// Byte range in `raw` whose normalized form (case-folded, diacritics stripped,
/// NFKC) contains `needle` (already normalized). Used to highlight the literal
/// part of a token a prefix/substring query matched.
pub(crate) fn locate_normalized(raw: &str, needle: &str) -> Option<(usize, usize)> {
    if needle.is_empty() {
        return None;
    }
    let mut normalized = String::new();
    let mut offsets = Vec::new();
    normalize_chars(raw, |c, offset| {
        normalized.push(c);
        offsets.push(offset);
    });
    let byte = normalized.find(needle)?;
    let first = normalized.get(..byte)?.chars().count();
    let last = *offsets.get(first + needle.chars().count().checked_sub(1)?)?;
    let start = *offsets.get(first)?;
    let end = last + raw.get(last..)?.chars().next()?.len_utf8();
    Some((start, end))
}
