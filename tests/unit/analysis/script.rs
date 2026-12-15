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
