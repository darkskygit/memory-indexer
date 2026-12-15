use super::*;

#[test]
fn utf16_spans_handle_surrogates_and_cjk() {
    let text = "😀 Quasar 移动端同步 C#";
    let quasar = text.find("Quasar").unwrap_or_default() as u32;
    let han = text.find("移动").unwrap_or_default() as u32;
    assert_eq!(
        utf16_spans(text, &[(quasar, quasar + 6), (han, han + 6)]),
        vec![(3, 9), (10, 12)]
    );
}
