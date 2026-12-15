mod aggregation;
mod collect;
mod eval;
mod highlight;
mod plan;
mod proximity;
mod query;
mod recall;
mod result;
mod scoring;

use roaring::RoaringBitmap;

use crate::{MemoryIndex, Result};

pub use aggregation::{AggregationResult, Bucket, TermsAggregation};
pub use highlight::Highlighter;
pub use query::{Query, SearchMode, SearchOptions, Sort, SortOrder, SortValue};
pub use result::{Highlight, SearchHit, SearchResult};

impl MemoryIndex {
    pub fn search(&self, query: &Query, options: SearchOptions) -> Result<SearchResult> {
        let plan = self.validate_search(query, &options)?;
        let mut highlight_terms = eval::requested_fields(&options.highlight_fields);
        let evaluated = plan.execute(&self.state, &mut highlight_terms);
        let total = doc_count(&evaluated.docs);
        if options.limit == 0 {
            return Ok(SearchResult {
                total,
                hits: Vec::new(),
            });
        }
        let ranked = self.top_k(&evaluated.docs, &evaluated.scores, &options);
        Ok(SearchResult {
            total,
            hits: self.hits(ranked, &options, &highlight_terms),
        })
    }

    /// Live documents matching `query`.
    pub(crate) fn matching_docs(&self, query: &Query) -> Result<RoaringBitmap> {
        Ok(self.plan(query)?.execute(&self.state, &mut []).docs)
    }
}

/// Document ids are `u32`, so a document count always fits `usize` on the
/// 32- and 64-bit targets this crate supports.
fn doc_count(docs: &RoaringBitmap) -> usize {
    usize::try_from(docs.len()).unwrap_or(usize::MAX)
}
