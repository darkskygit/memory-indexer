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

/// Without the jieba dictionary Han runs are tokenized as unigrams + bigrams
/// and pinyin is derived from sliding windows instead of from those tokens.
pub(crate) const DICTIONARY_FREE_HAN: bool = !cfg!(feature = "chinese-jieba");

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
            // With prefix expansion available, dictionary-free pinyin is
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
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn terms(tokens: &[Token]) -> Vec<(&str, u32, u32)> {
        tokens
            .iter()
            .map(|token| (token.term.as_str(), token.span.start, token.span.end))
            .collect()
    }

    #[test]
    fn dictionary_words_and_char_ngram_fallback() {
        let config = DictionaryConfig {
            japanese: Some(ScriptDictionary {
                version: Some("v1".into()),
                entries: HashSet::from(["こん".to_string()]),
            }),
            hangul: None,
        };
        let analyzer = Analyzer::new(Some(&config), DictionaryLimits::new(Some(&config)));
        let tokens = analyzer.query_tokens("こんにちは").unwrap_or_default();
        // The dictionary word, then n-grams of the uncovered characters.
        assert_eq!(
            terms(&tokens),
            [
                ("こん", 0, 6),
                ("に", 6, 9),
                ("にち", 6, 12),
                ("ち", 9, 12),
                ("ちは", 9, 15),
                ("は", 12, 15),
            ]
        );
        // Without a match the whole run falls back to n-grams.
        let tokens = analyzer.query_tokens("さよなら").unwrap_or_default();
        assert_eq!(tokens.len(), 7);
    }

    #[test]
    fn symbols_and_identifiers() {
        let analyzer = Analyzer::new(None, DictionaryLimits::default());
        let tokens = analyzer
            .query_tokens("C# and C++ use snake_case, not a1b2c3d4e5")
            .unwrap_or_default();
        let terms = tokens
            .iter()
            .map(|token| token.term.as_str())
            .collect::<Vec<_>>();
        assert_eq!(
            terms,
            [
                "c",
                "and",
                "c",
                "use",
                "snake",
                "case",
                "not",
                "a1b2c3d4e5",
                "c#",
                "c++"
            ]
        );
    }

    #[test]
    fn pinyin_variants_only_for_pinyin_fields() {
        let analyzer = Analyzer::new(None, DictionaryLimits::default());
        let options = TextOptions::multilingual();
        let plain = analyzer
            .document_tokens("你好", options)
            .unwrap_or_default();
        assert!(
            plain
                .iter()
                .all(|token| token.domain == TermDomain::Original)
        );
        let with_pinyin = analyzer
            .document_tokens("你好", options.with_pinyin())
            .unwrap_or_default();
        assert_eq!(
            with_pinyin
                .iter()
                .any(|token| token.domain != TermDomain::Original),
            cfg!(feature = "pinyin")
        );
    }
}
