use super::*;

#[test]
fn prefix_char_count_handles_polyphones_and_budget() {
    assert_eq!(
        pinyin_prefix_char_count("移动端同步", "yidong", false),
        Some(2)
    );
    assert_eq!(pinyin_prefix_char_count("移动端同步", "ydd", true), Some(3));
    assert_eq!(
        pinyin_prefix_char_count("校长", "xiaozhang", false),
        Some(2)
    );
    assert_eq!(pinyin_prefix_char_count("校长", "jiao", false), Some(1));
    assert_eq!(pinyin_prefix_char_count("校长", "xiaoxx", false), None);
    // A long run of polyphonic characters whose readings never reach the
    // query's tail terminates within the step budget.
    let dense = "长".repeat(32);
    let query = "zhang".repeat(31) + "zzz";
    assert_eq!(pinyin_prefix_char_count(&dense, &query, false), None);
}

#[test]
fn whole_run_readings_share_the_highlight_limit() {
    let run = "云".repeat(MAX_TOKEN_CHARS_FOR_PINYIN);
    let full = "yun".repeat(MAX_TOKEN_CHARS_FOR_PINYIN);
    assert!(variants(&run).iter().any(|(reading, _)| reading == &full));
    assert_eq!(
        pinyin_prefix_char_count(&run, &full, false),
        Some(MAX_TOKEN_CHARS_FOR_PINYIN)
    );
    assert!(variants(&(run + "云")).is_empty());
}

#[test]
fn variants_expand_polyphones_once() {
    let readings = variants("校长");
    assert!(readings.iter().any(|(full, _)| full == "xiaozhang"));
    assert!(readings.len() <= MAX_PINYIN_VARIANTS);
    let mut unique = readings.clone();
    unique.dedup();
    assert_eq!(unique, readings);
}
