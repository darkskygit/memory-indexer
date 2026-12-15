use std::collections::HashMap;

use roaring::RoaringBitmap;
use serde::{Deserialize, Serialize};
use smol_str::SmolStr;

use crate::{
    TextOptions,
    analysis::{PerDomain, Span, TermDomain, Token},
};

use super::{DocId, TermId, lexicon::Lexicon, maintenance::hash_map_bytes};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(crate) struct Posting {
    pub(crate) doc: DocId,
    pub(crate) freq: u32,
}

/// One occurrence of a term in a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) struct TermSpan {
    pub(crate) term: TermId,
    pub(crate) span: Span,
}

/// Occurrences in one value, each sorted by `(term, span)`: Original terms in
/// `positions`, pinyin readings in `derived`. Only kept with
/// `TextOptions::positions`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct TextValueState {
    pub(super) positions: Vec<TermSpan>,
    pub(super) derived: Vec<TermSpan>,
}

impl TextValueState {
    #[inline]
    pub(crate) fn occurrences(&self, domain: TermDomain, term: TermId) -> &[TermSpan] {
        let entries = match domain {
            TermDomain::Original => &self.positions,
            TermDomain::PinyinFull | TermDomain::PinyinInitials => &self.derived,
        };
        occurrences_of(entries, term)
    }
}

/// The entries of `term` in `entries` sorted by term.
#[inline]
fn occurrences_of(entries: &[TermSpan], term: TermId) -> &[TermSpan] {
    let rest = &entries[entries.partition_point(|entry| entry.term < term)..];
    // Runs of one term are short: scanning beats a second binary search.
    let len = rest.iter().take_while(|entry| entry.term == term).count();
    &rest[..len]
}

/// What a document holds in a text field: the terms to unlink on removal (with
/// the domains they have postings in) and, with positions, its occurrences.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub(crate) struct TextDocState {
    pub(crate) values: Vec<TextValueState>,
    pub(super) terms: Vec<TextTermState>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub(super) struct TextTermState {
    pub(crate) term: TermId,
    /// Bit `TermDomain::bit` set for every domain with a posting.
    pub(crate) domains: u8,
}

#[derive(Debug, Serialize, Deserialize)]
pub(crate) struct TextIndex {
    pub(crate) options: TextOptions,
    pub(super) terms: Vec<SmolStr>,
    #[serde(skip, default)]
    pub(super) term_ids: HashMap<SmolStr, TermId>,
    /// Postings per domain and term, sorted by document.
    pub(super) postings: PerDomain<Vec<Vec<Posting>>>,
    pub(super) exists: RoaringBitmap,
    /// Token count per document and domain (BM25 length normalization).
    pub(super) field_lengths: Vec<PerDomain<u32>>,
    pub(super) total_lengths: PerDomain<u64>,
    pub(super) doc_states: Vec<Option<TextDocState>>,
    #[serde(skip, default)]
    pub(super) lexicon: Lexicon,
}

impl TextIndex {
    pub(crate) fn lexicon(&self) -> &Lexicon {
        &self.lexicon
    }

    pub(crate) fn term_text(&self, term: TermId) -> Option<&str> {
        self.terms.get(term as usize).map(SmolStr::as_str)
    }

    pub(crate) fn terms(&self) -> impl Iterator<Item = (TermId, &str)> {
        (0..).zip(self.terms.iter().map(SmolStr::as_str))
    }

    pub(crate) fn doc_state(&self, doc: DocId) -> Option<&TextDocState> {
        self.doc_states.get(doc as usize)?.as_ref()
    }

    pub(crate) fn doc_count(&self) -> u64 {
        self.exists.len()
    }

    pub(crate) fn total_length(&self, domain: TermDomain) -> u64 {
        self.total_lengths[domain]
    }

    pub(crate) fn field_length(&self, doc: DocId, domain: TermDomain) -> u32 {
        self.field_lengths
            .get(doc as usize)
            .map_or(0, |lengths| lengths[domain])
    }

    pub(super) fn new(options: TextOptions) -> Self {
        Self {
            options,
            terms: Vec::new(),
            term_ids: HashMap::new(),
            postings: PerDomain::default(),
            exists: RoaringBitmap::new(),
            field_lengths: Vec::new(),
            total_lengths: PerDomain::default(),
            doc_states: Vec::new(),
            lexicon: Lexicon::default(),
        }
    }

    /// Check postings, reverse references, positions and BM25 lengths.
    pub(super) fn validate(&self, slots: usize) -> Result<(), String> {
        let terms = self.terms.len();
        if self.postings.values().any(|domain| domain.len() != terms) {
            return Err("text postings do not match the term table".into());
        }
        if self.doc_states.len() != slots || self.field_lengths.len() != slots {
            return Err("text document capacity mismatch".into());
        }
        // Walk the reverse index in document order. Each (term, domain)
        // must consume exactly one posting for this document.
        let mut cursors = vec![PerDomain::<usize>::default(); terms];
        let mut totals = PerDomain::<u64>::default();
        let domains = TermDomain::ALL.iter().fold(0, |mask, d| mask | d.bit());
        for (doc, state) in (0u32..).zip(&self.doc_states) {
            if state.is_some() != self.exists.contains(doc) {
                return Err("text presence mismatch".into());
            }
            let mut lengths = PerDomain::<u32>::default();
            if let Some(state) = state {
                if !state.terms.windows(2).all(|p| p[0].term < p[1].term) {
                    return Err("unordered document terms".into());
                }
                for entry in &state.terms {
                    let term = entry.term as usize;
                    if term >= terms || entry.domains == 0 || entry.domains & !domains != 0 {
                        return Err("invalid text term or domain".into());
                    }
                    for (domain, cursor) in cursors[term].iter_mut() {
                        if entry.domains & domain.bit() == 0 {
                            continue;
                        }
                        let posting = self.postings[domain][term]
                            .get(*cursor)
                            .filter(|p| p.doc == doc && p.freq > 0)
                            .ok_or("text posting does not match document")?;
                        *cursor += 1;
                        lengths[domain] = lengths[domain]
                            .checked_add(posting.freq)
                            .ok_or("text length overflow")?;
                        totals[domain] += u64::from(posting.freq);
                    }
                }
                for value in &state.values {
                    for entries in [&value.positions, &value.derived] {
                        if !entries.is_sorted()
                            || entries
                                .iter()
                                .any(|e| e.term as usize >= terms || e.span.start >= e.span.end)
                        {
                            return Err("invalid text positions".into());
                        }
                    }
                }
            }
            if lengths != self.field_lengths[doc as usize] {
                return Err("text field length mismatch".into());
            }
        }
        if totals != self.total_lengths
            || cursors.iter().enumerate().any(|(term, c)| {
                c.iter()
                    .any(|(domain, &n)| n != self.postings[domain][term].len())
            })
        {
            return Err("inconsistent text posting totals".into());
        }
        Ok(())
    }

    pub(super) fn rebuild_lookup_map(&mut self) {
        self.term_ids = (0..)
            .zip(&self.terms)
            .map(|(id, term)| (term.clone(), id))
            .collect();
        self.rebuild_lexicon();
    }

    pub(super) fn ensure_doc_capacity(&mut self, capacity: usize) {
        if self.field_lengths.len() < capacity {
            self.field_lengths.resize(capacity, PerDomain::default());
        }
        if self.doc_states.len() < capacity {
            self.doc_states.resize_with(capacity, || None);
        }
    }

    fn intern(&mut self, term: String) -> TermId {
        if let Some(id) = self.term_ids.get(term.as_str()) {
            return *id;
        }
        // Term ids are bounded by the u32 document/term space of the index.
        #[allow(clippy::cast_possible_truncation)]
        let id = self.terms.len() as TermId;
        let term = SmolStr::from(term);
        self.terms.push(term.clone());
        self.term_ids.insert(term, id);
        for postings in &mut self.postings.0 {
            postings.push(Vec::new());
        }
        if self.options.fuzzy {
            self.lexicon.ngram_registered.push(false);
        }
        id
    }

    fn register_ngrams(&mut self, term: TermId) {
        if let (true, Some(value)) = (self.options.fuzzy, self.terms.get(term as usize)) {
            self.lexicon.register_ngrams(term, value);
        }
    }

    fn rebuild_lexicon(&mut self) {
        self.lexicon = Lexicon::default();
        if self.options.fuzzy {
            self.lexicon.ngram_registered = vec![false; self.terms.len()];
            let live = (0..)
                .zip(&self.postings[TermDomain::Original])
                .zip(&self.terms)
                .filter(|((_, postings), _)| !postings.is_empty());
            for ((term, _), value) in live {
                self.lexicon.register_ngrams(term, value);
            }
        }
        if self.options.prefix {
            for (domain, ordered) in self.lexicon.ordered.iter_mut() {
                *ordered = (0..)
                    .zip(&self.terms)
                    .zip(&self.postings[domain])
                    .filter(|(_, postings)| !postings.is_empty())
                    .map(|((id, term), _)| (term.clone(), id))
                    .collect();
            }
        }
    }

    /// Keeps the live prefix dictionary of `domain` in step with a term's
    /// postings becoming non-empty (`live`) or empty.
    fn set_prefix_liveness(&mut self, domain: TermDomain, term: TermId, live: bool) {
        if !self.options.prefix {
            return;
        }
        let Some(value) = self.terms.get(term as usize) else {
            return;
        };
        let ordered = &mut self.lexicon.ordered[domain];
        if live {
            ordered.insert(value.clone(), term);
        } else {
            ordered.remove(value.as_str());
        }
    }

    pub(super) fn insert(&mut self, doc: DocId, values: Vec<Vec<Token>>) {
        let keep_positions = self.options.positions;
        let mut frequencies: HashMap<TermId, PerDomain<u32>> = HashMap::new();
        let mut states = Vec::with_capacity(if keep_positions { values.len() } else { 0 });
        let mut lengths = PerDomain::<u32>::default();
        for tokens in values {
            let mut value = TextValueState::default();
            for token in tokens {
                let domain = token.domain;
                let span = token.span;
                let term = self.intern(token.term);
                if domain == TermDomain::Original {
                    self.register_ngrams(term);
                }
                frequencies.entry(term).or_default()[domain] += 1;
                lengths[domain] += 1;
                if keep_positions {
                    let entry = TermSpan { term, span };
                    match domain {
                        TermDomain::Original => value.positions.push(entry),
                        TermDomain::PinyinFull | TermDomain::PinyinInitials => {
                            value.derived.push(entry);
                        }
                    }
                }
            }
            if keep_positions {
                for entries in [&mut value.positions, &mut value.derived] {
                    entries.sort_unstable();
                    entries.dedup();
                    entries.shrink_to_fit();
                }
                states.push(value);
            }
        }
        let mut term_freqs = frequencies.into_iter().collect::<Vec<_>>();
        term_freqs.sort_unstable_by_key(|entry| entry.0);
        for (term, counts) in &term_freqs {
            for (domain, &count) in counts.iter() {
                if count == 0 {
                    continue;
                }
                let postings = &mut self.postings[domain][*term as usize];
                let revived = postings.is_empty();
                match postings.binary_search_by_key(&doc, |posting| posting.doc) {
                    Ok(index) => postings[index].freq = count,
                    Err(index) => postings.insert(index, Posting { doc, freq: count }),
                }
                if revived {
                    self.set_prefix_liveness(domain, *term, true);
                }
            }
        }
        self.field_lengths[doc as usize] = lengths;
        for (total, length) in self.total_lengths.0.iter_mut().zip(lengths.0) {
            *total = total.saturating_add(u64::from(length));
        }
        self.exists.insert(doc);
        let terms = term_freqs
            .iter()
            .map(|(term, counts)| TextTermState {
                term: *term,
                domains: counts
                    .iter()
                    .filter(|(_, count)| **count > 0)
                    .fold(0, |mask, (domain, _)| mask | domain.bit()),
            })
            .collect();
        self.doc_states[doc as usize] = Some(TextDocState {
            values: states,
            terms,
        });
    }

    pub(super) fn remove(&mut self, doc: DocId) {
        let Some(state) = self.doc_states.get_mut(doc as usize).and_then(Option::take) else {
            return;
        };
        let mut died = Vec::new();
        for term in &state.terms {
            for (domain, domain_postings) in self.postings.iter_mut() {
                if term.domains & domain.bit() == 0 {
                    continue;
                }
                let Some(postings) = domain_postings.get_mut(term.term as usize) else {
                    continue;
                };
                if let Ok(index) = postings.binary_search_by_key(&doc, |posting| posting.doc) {
                    postings.remove(index);
                    if postings.is_empty() {
                        died.push((domain, term.term));
                    }
                }
            }
        }
        for (domain, term) in died {
            self.set_prefix_liveness(domain, term, false);
        }
        if let Some(lengths) = self.field_lengths.get_mut(doc as usize) {
            for (total, length) in self.total_lengths.0.iter_mut().zip(lengths.0) {
                *total = total.saturating_sub(u64::from(length));
            }
            *lengths = PerDomain::default();
        }
        self.exists.remove(doc);
    }

    #[inline]
    pub(crate) fn exact_term(&self, term: &str) -> Option<TermId> {
        self.term_ids.get(term).copied()
    }

    #[inline]
    pub(crate) fn postings(&self, domain: TermDomain, term: TermId) -> &[Posting] {
        self.postings[domain]
            .get(term as usize)
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    fn is_dead(&self, term: usize) -> bool {
        self.postings.values().all(|domain| domain[term].is_empty())
    }

    pub(super) fn dead_term_count(&self) -> usize {
        (0..self.terms.len())
            .filter(|&term| self.is_dead(term))
            .count()
    }

    /// Drops terms without postings, renumbering the rest, and rebuilds the
    /// lexicon tables. Returns the number of removed terms.
    pub(super) fn optimize(&mut self) -> usize {
        let mut mapping = vec![None; self.terms.len()];
        let mut next: TermId = 0;
        for (old, mapped) in mapping.iter_mut().enumerate() {
            if !self.is_dead(old) {
                *mapped = Some(next);
                next += 1;
            }
        }
        let removed = mapping.len() - next as usize;
        if removed == 0 {
            return 0;
        }
        let keep = |old: &usize| mapping[*old].is_some();
        self.terms = std::mem::take(&mut self.terms)
            .into_iter()
            .enumerate()
            .filter(|(old, _)| keep(old))
            .map(|(_, term)| term)
            .collect();
        self.terms.shrink_to_fit();
        for domain in &mut self.postings.0 {
            *domain = std::mem::take(domain)
                .into_iter()
                .enumerate()
                .filter(|(old, _)| keep(old))
                .map(|(_, postings)| postings)
                .collect();
        }
        let remap = |entry: &mut TermId| match mapping.get(*entry as usize).copied().flatten() {
            Some(new) => {
                *entry = new;
                true
            }
            None => false,
        };
        for state in self.doc_states.iter_mut().flatten() {
            state.terms.retain_mut(|entry| remap(&mut entry.term));
            for value in &mut state.values {
                value.positions.retain_mut(|entry| remap(&mut entry.term));
                value.derived.retain_mut(|entry| remap(&mut entry.term));
            }
        }
        self.rebuild_lookup_map();
        removed
    }

    /// Approximate heap bytes held by this field index.
    pub(super) fn memory_usage_bytes(&self) -> usize {
        use std::mem::size_of;
        let mut bytes = self.terms.capacity() * size_of::<SmolStr>()
            + self
                .terms
                .iter()
                .map(super::maintenance::smol_heap)
                .sum::<usize>();
        bytes += hash_map_bytes::<SmolStr, TermId>(self.term_ids.capacity());
        for domain in self.postings.values() {
            bytes += domain.capacity() * size_of::<Vec<Posting>>();
            bytes += domain
                .iter()
                .map(|postings| postings.capacity() * size_of::<Posting>())
                .sum::<usize>();
        }
        bytes += self.exists.serialized_size();
        bytes += self.field_lengths.capacity() * size_of::<PerDomain<u32>>();
        bytes += self.doc_states.capacity() * size_of::<Option<TextDocState>>();
        for state in self.doc_states.iter().flatten() {
            bytes += state.terms.capacity() * size_of::<TextTermState>();
            bytes += state.values.capacity() * size_of::<TextValueState>();
            for value in &state.values {
                bytes +=
                    (value.positions.capacity() + value.derived.capacity()) * size_of::<TermSpan>();
            }
        }
        bytes + self.lexicon.memory_usage_bytes()
    }
}
