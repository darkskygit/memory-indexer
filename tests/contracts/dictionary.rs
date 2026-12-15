use std::collections::HashSet;

use memory_indexer::*;

#[test]
fn trains_deterministic_dictionaries() {
    let corpus = vec![
        "こんにちは世界".to_string(),
        "こんにちは友達".to_string(),
        "안녕하세요 세계".to_string(),
    ];
    let config = DictionaryTrainingConfig {
        min_freq: 1,
        min_token_len: 2,
        max_token_len: 3,
        max_entries: 4,
        version: None,
    };
    let dictionaries = train_dictionary_config(&corpus, config.clone());
    let japanese = dictionaries.japanese.expect("japanese dictionary");
    assert!(dictionaries.hangul.is_some(), "expected hangul dictionary");
    assert_eq!(japanese.entries.len(), 4);
    let version = japanese.version.clone().unwrap_or_default();
    assert!(version.starts_with("ja-"), "{version}");
    // The default version only depends on the entries.
    let again = train_dictionary_for_language(&corpus, DictionaryLanguage::Japanese, &config);
    assert_eq!(again.version, japanese.version);

    let named = DictionaryTrainingConfig {
        version: Some("v1".into()),
        ..config
    };
    let japanese = train_dictionary_for_language(&corpus, DictionaryLanguage::Japanese, &named);
    assert_eq!(japanese.version.as_deref(), Some("v1"));
}

#[test]
fn dictionary_config_round_trips_through_json() {
    let config = DictionaryConfig {
        japanese: Some(ScriptDictionary {
            version: Some("v1".to_string()),
            entries: HashSet::from(["こん".to_string()]),
        }),
        hangul: None,
    };
    let json = serde_json::to_vec(&config).unwrap();
    let loaded: DictionaryConfig = serde_json::from_slice(&json).unwrap();
    assert_eq!(loaded.japanese.unwrap().entries.len(), 1);
}
