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
