use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use super::script::{SegmentScript, char_bounds, script_runs};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DictionaryLanguage {
    Japanese,
    Hangul,
}

impl DictionaryLanguage {
    const fn prefix(self) -> &'static str {
        match self {
            Self::Japanese => "ja",
            Self::Hangul => "ko",
        }
    }

    const fn matches(self, script: SegmentScript) -> bool {
        matches!(
            (self, script),
            (
                Self::Japanese,
                SegmentScript::Hiragana | SegmentScript::Katakana
            ) | (Self::Hangul, SegmentScript::Hangul)
        )
    }
}

/// Words a Japanese (kana) or Hangul run is segmented into, longest first.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ScriptDictionary {
    pub version: Option<String>,
    pub entries: HashSet<String>,
}

impl ScriptDictionary {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn max_entry_chars(&self) -> usize {
        self.entries
            .iter()
            .map(|entry| entry.chars().count())
            .max()
            .unwrap_or_default()
    }
}

/// Optional per-script dictionaries of a schema (see
/// [`SchemaBuilder::dictionary`](crate::SchemaBuilder::dictionary)).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DictionaryConfig {
    pub japanese: Option<ScriptDictionary>,
    pub hangul: Option<ScriptDictionary>,
}

impl DictionaryConfig {
    pub(crate) fn for_script(&self, script: SegmentScript) -> Option<&ScriptDictionary> {
        match script {
            SegmentScript::Hiragana | SegmentScript::Katakana => self.japanese.as_ref(),
            SegmentScript::Hangul => self.hangul.as_ref(),
            _ => None,
        }
    }
}

/// Longest entry (in characters) of each dictionary, bounding the
/// longest-match search. Computed once per index.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct DictionaryLimits {
    japanese: usize,
    hangul: usize,
}

impl DictionaryLimits {
    pub(crate) fn new(config: Option<&DictionaryConfig>) -> Self {
        let max = |dictionary: Option<&ScriptDictionary>| {
            dictionary.map_or(0, ScriptDictionary::max_entry_chars)
        };
        Self {
            japanese: max(config.and_then(|config| config.japanese.as_ref())),
            hangul: max(config.and_then(|config| config.hangul.as_ref())),
        }
    }

    pub(crate) const fn for_script(self, script: SegmentScript) -> usize {
        match script {
            SegmentScript::Hiragana | SegmentScript::Katakana => self.japanese,
            SegmentScript::Hangul => self.hangul,
            _ => 0,
        }
    }
}

/// Parameters of [`train_dictionary_config`] and
/// [`train_dictionary_for_language`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DictionaryTrainingConfig {
    /// Minimum occurrences of a candidate word.
    pub min_freq: usize,
    /// Shortest candidate (characters).
    pub min_token_len: usize,
    /// Longest candidate (characters).
    pub max_token_len: usize,
    /// Most entries kept (most frequent first); `0` keeps all.
    pub max_entries: usize,
    /// Dictionary version; defaults to a hash of the entries.
    pub version: Option<String>,
}

impl Default for DictionaryTrainingConfig {
    fn default() -> Self {
        Self {
            min_freq: 2,
            min_token_len: 2,
            max_token_len: 8,
            max_entries: 8_000,
            version: None,
        }
    }
}

/// Learns a dictionary of frequent character sequences of `language` from
/// `corpus`.
#[must_use]
pub fn train_dictionary_for_language(
    corpus: &[String],
    language: DictionaryLanguage,
    config: &DictionaryTrainingConfig,
) -> ScriptDictionary {
    let min_token_len = config.min_token_len.max(1);
    let max_token_len = config.max_token_len.max(min_token_len);
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for text in corpus {
        for (script, start, end) in script_runs(text) {
            if !language.matches(script) {
                continue;
            }
            // Runs of one script hold no whitespace.
            let run = &text[start..end];
            let bounds = char_bounds(run);
            let chars = bounds.len() - 1;
            for first in 0..chars {
                for len in min_token_len..=max_token_len.min(chars - first) {
                    *counts
                        .entry(&run[bounds[first]..bounds[first + len]])
                        .or_insert(0) += 1;
                }
            }
        }
    }
    let mut entries = counts
        .into_iter()
        .filter(|(_, freq)| *freq >= config.min_freq)
        .collect::<Vec<_>>();
    entries.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.0.len().cmp(&a.0.len()))
            .then_with(|| a.0.cmp(b.0))
    });
    if config.max_entries > 0 {
        entries.truncate(config.max_entries);
    }
    let entries = entries
        .into_iter()
        .map(|(entry, _)| entry.to_owned())
        .collect::<HashSet<_>>();
    let version = config
        .version
        .clone()
        .unwrap_or_else(|| content_version(language, &entries));
    ScriptDictionary {
        version: Some(version),
        entries,
    }
}

/// Learns Japanese and Hangul dictionaries from `corpus`; a language without
/// any frequent word gets none.
///
/// ```
/// use memory_indexer::{DictionaryTrainingConfig, Schema, train_dictionary_config};
///
/// let corpus = ["こんにちは世界", "こんにちは友達", "안녕하세요 세계"].map(String::from);
/// let config = DictionaryTrainingConfig {
///     min_freq: 2,
///     ..DictionaryTrainingConfig::default()
/// };
/// let dictionaries = train_dictionary_config(&corpus, config);
/// let japanese = dictionaries.japanese.as_ref().expect("a frequent kana word");
/// assert!(japanese.entries.contains("こんにちは"));
/// // Retraining the same corpus yields the same version (and fingerprint).
/// assert!(japanese.version.as_deref().is_some_and(|v| v.starts_with("ja-")));
/// assert!(dictionaries.hangul.is_none());
///
/// let _builder = Schema::builder().dictionary(dictionaries);
/// ```
#[must_use]
pub fn train_dictionary_config(
    corpus: &[String],
    config: DictionaryTrainingConfig,
) -> DictionaryConfig {
    let train = |language| {
        Some(train_dictionary_for_language(corpus, language, &config))
            .filter(|dictionary| !dictionary.is_empty())
    };
    DictionaryConfig {
        japanese: train(DictionaryLanguage::Japanese),
        hangul: train(DictionaryLanguage::Hangul),
    }
}

/// Default version: a hash of the sorted entries, so the same corpus always
/// yields the same dictionary (and schema fingerprint).
fn content_version(language: DictionaryLanguage, entries: &HashSet<String>) -> String {
    let mut sorted = entries.iter().collect::<Vec<_>>();
    sorted.sort_unstable();
    let mut hasher = crc32fast::Hasher::new();
    for entry in sorted {
        hasher.update(&(entry.len() as u64).to_le_bytes());
        hasher.update(entry.as_bytes());
    }
    format!("{}-{:08x}", language.prefix(), hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
