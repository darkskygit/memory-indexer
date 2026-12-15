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
