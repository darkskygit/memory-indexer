use smol_str::SmolStr;

use crate::{
    Error, FieldId, MemoryIndex, PositionEncoding, Result, Value,
    analysis::{Span, TermDomain, locate_normalized, pinyin_prefix_char_count},
    index::{DocId, TermId, TextIndex},
};

use super::{
    Highlight, Query, SearchOptions,
    plan::{Plan, TextClause},
    text::text_candidates,
};

/// A recalled term together with the query token that recalled it, used to
/// narrow highlights to the part of the term the user actually typed.
#[derive(Debug, Clone)]
pub(super) struct MatchedTerm {
    term: TermId,
    domain: TermDomain,
    token: SmolStr,
}

/// Matched terms of every highlighted field.
pub(super) type MatchedTerms = Vec<(FieldId, Vec<MatchedTerm>)>;

/// Highlights of one query over many documents. It resolves the terms the
/// query recalls once, so highlighting each document only reads its postings.
#[derive(Debug)]
pub struct Highlighter<'a> {
    index: &'a MemoryIndex,
    fields: MatchedTerms,
}

impl Highlighter<'_> {
    /// Highlights `values` (the field's original text) of document `id`, the
    /// same as `MemoryIndex::highlight_values` with the query of this
    /// highlighter. `field` must be one of the fields it was built for.
    pub fn highlight_values(
        &self,
        id: &str,
        field: FieldId,
        values: &[&str],
    ) -> Result<Vec<Highlight>> {
        let matched = self
            .fields
            .iter()
            .find(|(compiled, _)| *compiled == field)
            .map(|(_, matched)| matched)
            .ok_or_else(|| {
                Error::InvalidQuery("field is not compiled into this highlighter".into())
            })?;
        let Some(doc) = self.index.checked_highlight_doc(id, field, values)? else {
            return Ok(Vec::new());
        };
        Ok(self
            .index
            .highlight(matched, doc, field, Some(values))
            .unwrap_or_default())
    }
}

impl MemoryIndex {
    /// Highlights `values` (the field's original text, e.g. kept by the caller in
    /// its own store) of document `id` for `query`, without requiring the field
    /// to be `stored`. The field must be an indexed text field with positions.
    /// Spans follow the schema's position encoding; for UTF-16 they are computed
    /// from the given text.
    pub fn highlight_values(
        &self,
        query: &Query,
        id: &str,
        field: FieldId,
        values: &[&str],
    ) -> Result<Vec<Highlight>> {
        self.validate_highlight_field(field, false)?;
        let plan = self.plan(query)?;
        let Some(doc) = self.checked_highlight_doc(id, field, values)? else {
            return Ok(Vec::new());
        };
        let matched = self.resolve_highlight_terms(&plan, &[field]);
        let matched = matched.first().map_or(&[][..], |(_, matched)| matched);
        Ok(self
            .highlight(matched, doc, field, Some(values))
            .unwrap_or_default())
    }

    /// Builds a highlighter for `query` over `fields`, each an indexed text
    /// field with positions. Use it to highlight many documents of one query.
    pub fn highlighter(&self, query: &Query, fields: &[FieldId]) -> Result<Highlighter<'_>> {
        for &field in fields {
            self.validate_highlight_field(field, false)?;
        }
        let plan = self.plan(query)?;
        Ok(Highlighter {
            index: self,
            fields: self.resolve_highlight_terms(&plan, fields),
        })
    }

    /// The live document `id` after checking that `values` holds every value
    /// of its `field`. `None` when no live document has that id.
    fn checked_highlight_doc(
        &self,
        id: &str,
        field: FieldId,
        values: &[&str],
    ) -> Result<Option<DocId>> {
        // External ids only map live documents.
        let Some(doc) = self.state.documents.external_ids.get(id).copied() else {
            return Ok(None);
        };
        let expected = self
            .state
            .text_index(field)
            .and_then(|index| index.doc_states.get(doc as usize)?.as_ref())
            .map_or(0, |state| state.values.len());
        if values.len() != expected {
            return Err(Error::InvalidQuery(format!(
                "highlight_values needs all {expected} values of the field, got {}",
                values.len()
            )));
        }
        Ok(Some(doc))
    }

    /// Terms `plan` recalls in each of `fields`. Only queries with a clause
    /// that can take the dictionary-free single-character fallback need it
    /// decided; they are evaluated over the whole index once, exactly like
    /// `search` does, so highlights match a search hit's. Everything else
    /// (Exact, non-Han, jieba builds) skips it.
    fn resolve_highlight_terms(&self, plan: &Plan<'_>, fields: &[FieldId]) -> MatchedTerms {
        let clauses: Vec<_> = fields
            .iter()
            .map(|&field| (field, plan.text_clauses(field)))
            .collect();
        if clauses
            .iter()
            .flat_map(|(_, clauses)| clauses)
            .any(|clause| clause.may_fall_back())
        {
            plan.evaluate(&self.state.live_docs, self.state.documents.slots.len());
        }
        clauses
            .into_iter()
            .map(|(field, clauses)| (field, matched_terms(&clauses)))
            .collect()
    }

    pub(super) fn highlight(
        &self,
        matched: &[MatchedTerm],
        doc: DocId,
        field: FieldId,
        external: Option<&[&str]>,
    ) -> Option<Vec<Highlight>> {
        let index = self.state.text_index(field)?;
        let state = index.doc_states.get(doc as usize)?.as_ref()?;
        if matched.is_empty() {
            return Some(Vec::new());
        }
        let stored = self.state.stored_values(doc, field);
        let mut highlights = Vec::new();
        for (value_index, value) in (0..=u16::MAX).zip(&state.values) {
            let raw = match external {
                Some(values) => values.get(usize::from(value_index)).copied(),
                None => stored
                    .and_then(|values| values.get(usize::from(value_index)))
                    .and_then(Value::as_str),
            };
            let mut spans = Vec::new();
            for matched in matched {
                for entry in value.occurrences(matched.domain, matched.term) {
                    spans.push(match matched.domain {
                        TermDomain::Original => narrow_original(index, matched, raw, entry.span),
                        TermDomain::PinyinFull | TermDomain::PinyinInitials => {
                            narrow_pinyin(matched, raw, entry.span)
                        }
                    });
                }
            }
            spans.sort_unstable();
            let mut spans = merge_spans(spans);
            if self.schema.position_encoding() == PositionEncoding::Utf16 {
                // Without the text, byte offsets cannot be converted; emitting
                // them as UTF-16 would be wrong, so the value is skipped.
                let Some(text) = raw else {
                    continue;
                };
                spans = utf16_spans(text, &spans);
            }
            if !spans.is_empty() {
                highlights.push(Highlight {
                    field,
                    value_index,
                    spans,
                });
            }
        }
        Some(highlights)
    }
}

/// Terms of every highlighted field the query recalls, resolved once per
/// search and shared by every hit's highlighting.
pub(super) fn highlight_plan(plan: &Plan<'_>, options: &SearchOptions) -> MatchedTerms {
    options
        .highlight_fields
        .iter()
        .map(|&field| (field, matched_terms(&plan.text_clauses(field))))
        .collect()
}

fn matched_terms(clauses: &[&TextClause<'_>]) -> Vec<MatchedTerm> {
    let mut matched = Vec::new();
    for clause in clauses {
        let (tokens, mode) = clause.matched_tokens();
        for token in tokens {
            matched.extend(
                text_candidates(clause.index, &token.term, mode)
                    .into_iter()
                    .map(|candidate| MatchedTerm {
                        term: candidate.term,
                        domain: candidate.domain,
                        token: SmolStr::new(&token.term),
                    }),
            );
        }
    }
    matched
}

/// Narrows an Original-domain position to the literal occurrence of the query
/// token (prefix or in-term substring matches); exact and fuzzy matches keep
/// the whole token.
fn narrow_original(
    index: &TextIndex,
    matched: &MatchedTerm,
    raw: Option<&str>,
    span: Span,
) -> (u32, u32) {
    let whole = (span.start, span.end);
    if index
        .terms
        .get(matched.term as usize)
        .is_some_and(|term| term.as_str() == matched.token.as_str())
    {
        return whole;
    }
    let Some(slice) = raw.and_then(|raw| raw.get(span.range())) else {
        return whole;
    };
    locate_normalized(slice, &matched.token).map_or(whole, |(start, end)| {
        let base = span.range().start;
        let narrowed = Span::new(base + start, base + end);
        (narrowed.start, narrowed.end)
    })
}

/// Narrows a pinyin-derived span to the leading Han characters whose readings
/// spell the query token (`yidong` on 移动端同步 -> 移动).
fn narrow_pinyin(matched: &MatchedTerm, raw: Option<&str>, span: Span) -> (u32, u32) {
    let whole = (span.start, span.end);
    let Some(slice) = raw.and_then(|raw| raw.get(span.range())) else {
        return whole;
    };
    let initials = matched.domain == TermDomain::PinyinInitials;
    let Some(count) = pinyin_prefix_char_count(slice, &matched.token, initials) else {
        return whole;
    };
    let end = slice
        .char_indices()
        .nth(count)
        .map_or(slice.len(), |(offset, _)| offset);
    let narrowed = Span::new(span.range().start, span.range().start + end);
    (narrowed.start, narrowed.end)
}

fn merge_spans(spans: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    let mut merged: Vec<(u32, u32)> = Vec::new();
    for span in spans {
        if let Some(last) = merged.last_mut()
            && span.0 <= last.1
        {
            last.1 = last.1.max(span.1);
        } else {
            merged.push(span);
        }
    }
    merged
}

/// Converts sorted, non-overlapping byte spans to UTF-16 code-unit spans in a
/// single pass over `text`. Offsets inside a character round up to the next
/// character boundary.
fn utf16_spans(text: &str, spans: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut chars = text.char_indices().peekable();
    let mut units = 0u32;
    let mut convert = |byte: u32| {
        while let Some(&(offset, c)) = chars.peek() {
            if offset >= byte as usize {
                break;
            }
            // A char is at most two UTF-16 units.
            units += c.len_utf16() as u32;
            chars.next();
        }
        units
    };
    spans
        .iter()
        .map(|&(start, end)| {
            let start = convert(start);
            (start, convert(end))
        })
        .collect()
}

#[cfg(test)]
mod tests {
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
}
