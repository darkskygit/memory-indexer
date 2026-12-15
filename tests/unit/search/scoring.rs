use super::*;

#[test]
fn bm25_constants_match_the_tuned_formula() {
    for (freq, doc_len, avg_len, idf) in [(1.0, 3.0, 4.5, 1.7), (3.0, 10.0, 2.0, 0.3)] {
        let norm = doc_len / avg_len;
        let literal = idf * (freq * 2.2) / (freq + 1.2 * (0.25 + 0.75 * norm));
        assert_eq!(
            bm25(freq, doc_len, avg_len, idf).to_bits(),
            literal.to_bits()
        );
    }
}
