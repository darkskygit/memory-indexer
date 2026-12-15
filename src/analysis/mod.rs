//! Text analysis: script segmentation, normalization, CJK n-grams, optional
//! dictionaries and pinyin derivation, producing the tokens documents are
//! indexed with and queries are matched by.

mod dictionary;
mod normalize;
mod pinyin;
mod script;
mod segment;

use std::{
    collections::HashSet,
    ops::{Index, IndexMut, Range},
};

use serde::{Deserialize, Serialize};

pub(crate) use dictionary::DictionaryLimits;
pub use dictionary::{
    DictionaryConfig, DictionaryLanguage, DictionaryTrainingConfig, ScriptDictionary,
    train_dictionary_config, train_dictionary_for_language,
};
pub(crate) use normalize::locate_normalized;
pub(crate) use pinyin::pinyin_prefix_char_count;
pub(crate) use script::{char_bounds, is_cjk_char};

use crate::TextOptions;

/// Byte range of a token in the analyzed text. Analyzed text is at most
/// [`MAX_TEXT_BYTES`] long, so offsets fit in `u32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) struct Span {
    pub(crate) start: u32,
    pub(crate) end: u32,
}

/// Longest text the analyzer accepts (offsets are stored as `u32`).
pub(crate) const MAX_TEXT_BYTES: usize = u32::MAX as usize;

impl Span {
    /// `start`/`end` are byte offsets of text no longer than `MAX_TEXT_BYTES`
    /// (checked by `Analyzer`'s entry points), so the casts are lossless.
    #[allow(clippy::cast_possible_truncation)]
    #[inline]
    pub(crate) const fn new(start: usize, end: usize) -> Self {
        Self {
            start: start as u32,
            end: end as u32,
        }
    }

    #[inline]
    pub(crate) const fn range(self) -> Range<usize> {
        self.start as usize..self.end as usize
    }
}

/// Posting domain of a term: the original text or a pinyin reading of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum TermDomain {
    Original,
    PinyinFull,
    PinyinInitials,
}

impl TermDomain {
    pub(crate) const ALL: [Self; 3] = [Self::Original, Self::PinyinFull, Self::PinyinInitials];

    #[inline]
    pub(crate) const fn index(self) -> usize {
        match self {
            Self::Original => 0,
            Self::PinyinFull => 1,
            Self::PinyinInitials => 2,
        }
    }

    #[inline]
    pub(crate) const fn bit(self) -> u8 {
        1 << self.index()
    }
}

/// One value per [`TermDomain`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct PerDomain<T>(pub(crate) [T; 3]);

impl<T> PerDomain<T> {
    pub(crate) fn iter(&self) -> impl Iterator<Item = (TermDomain, &T)> {
        TermDomain::ALL.into_iter().zip(&self.0)
    }

    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = (TermDomain, &mut T)> {
        TermDomain::ALL.into_iter().zip(&mut self.0)
    }

    pub(crate) fn values(&self) -> impl Iterator<Item = &T> {
        self.0.iter()
    }
}

impl<T> Index<TermDomain> for PerDomain<T> {
    type Output = T;

    #[inline]
    fn index(&self, domain: TermDomain) -> &T {
        &self.0[domain.index()]
    }
}

impl<T> IndexMut<TermDomain> for PerDomain<T> {
    #[inline]
    fn index_mut(&mut self, domain: TermDomain) -> &mut T {
        &mut self.0[domain.index()]
    }
}

/// A normalized term with its byte span in the analyzed text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Token {
    pub(crate) term: String,
    pub(crate) span: Span,
    pub(crate) domain: TermDomain,
}

/// Collects Original-domain tokens, each `(term, span)` once.
#[derive(Default)]
pub(crate) struct TokenSink {
    tokens: Vec<Token>,
    spans: HashSet<Span>,
}

impl TokenSink {
    pub(crate) fn push(&mut self, term: String, span: Span) {
        // A span is almost always new; only a repeated span needs the scan.
        if !self.spans.insert(span)
            && self
                .tokens
                .iter()
                .any(|token| token.span == span && token.term == term)
        {
            return;
        }
        self.tokens.push(Token {
            term,
            span,
            domain: TermDomain::Original,
        });
    }
}

/// Tokenizes documents and queries with the schema's dictionaries.
#[derive(Clone, Copy)]
pub(crate) struct Analyzer<'a> {
    dictionary: Option<&'a DictionaryConfig>,
    limits: DictionaryLimits,
}

impl<'a> Analyzer<'a> {
    pub(crate) const fn new(
        dictionary: Option<&'a DictionaryConfig>,
        limits: DictionaryLimits,
    ) -> Self {
        Self { dictionary, limits }
    }

    /// Tokens indexed for one value of a text field: Original terms plus, when
    /// the field has `pinyin`, their pinyin readings. `None` when the text is
    /// longer than [`MAX_TEXT_BYTES`].
    pub(crate) fn document_tokens(&self, text: &str, options: TextOptions) -> Option<Vec<Token>> {
        (text.len() <= MAX_TEXT_BYTES).then(|| {
            // With prefix expansion available, pinyin is
            // derived from sliding windows; without it, from the
            // bigram/unigram tokens so pinyin stays exact.
            self.tokenize(text, false, options.pinyin.then_some(options.prefix))
        })
    }

    /// Original-domain tokens of a query. `None` when the text is longer than
    /// [`MAX_TEXT_BYTES`].
    pub(crate) fn query_tokens(&self, text: &str) -> Option<Vec<Token>> {
        (text.len() <= MAX_TEXT_BYTES).then(|| self.tokenize(text, true, None))
    }

    /// `pinyin_windows`: derive pinyin variants (`Some`), from sliding windows
    /// when `Some(true)`.
    fn tokenize(&self, text: &str, query: bool, pinyin_windows: Option<bool>) -> Vec<Token> {
        let runs = script::script_runs(text).collect::<Vec<_>>();
        let mut sink = TokenSink::default();
        for &(script, start, end) in &runs {
            let dictionary = self
                .dictionary
                .and_then(|dictionary| dictionary.for_script(script))
                .map(|dictionary| (dictionary, self.limits.for_script(script)));
            segment::tokenize_run(
                &text[start..end],
                start,
                script,
                query,
                dictionary,
                &mut sink,
            );
        }
        segment::append_symbol_suffix_tokens(text, &mut sink);
        match pinyin_windows {
            Some(windows) => pinyin::with_variants(text, sink.tokens, &runs, windows),
            None => sink.tokens,
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/analysis/tokenization.rs"]
mod tests;
