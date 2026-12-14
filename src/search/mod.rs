mod collect;
mod eval;
mod highlight;
mod plan;
mod proximity;
mod query;
mod text;

use std::collections::HashMap;

use roaring::RoaringBitmap;

use crate::{Error, MemoryIndex, Result, Value, index::DocId, index::FieldIndex};

pub use highlight::Highlighter;
pub use query::{
    AggregationResult, Bucket, Highlight, Query, SearchHit, SearchMode, SearchOptions,
    SearchResult, Sort, SortOrder, SortValue, TermsAggregation,
};

impl MemoryIndex {
    pub fn search(&self, query: &Query, options: SearchOptions) -> Result<SearchResult> {
        let plan = self.validate_search(query, &options)?;
        let evaluated = plan.evaluate(&self.state.live_docs, self.state.documents.slots.len());
        let total = doc_count(&evaluated.docs);
        if options.limit == 0 {
            return Ok(SearchResult {
                total,
                hits: Vec::new(),
            });
        }
        let ranked = self.top_k(&evaluated.docs, &evaluated.scores, &options);
        let highlight_terms = if ranked.len() > options.offset {
            highlight::highlight_plan(&plan, &options)
        } else {
            Vec::new()
        };
        Ok(SearchResult {
            total,
            hits: self.hits(ranked, &options, &highlight_terms),
        })
    }

    pub fn aggregate(
        &self,
        query: &Query,
        aggregation: TermsAggregation,
    ) -> Result<AggregationResult> {
        let index = match (
            self.schema.field(aggregation.field),
            self.state.field(aggregation.field),
        ) {
            (Some(field), Some(FieldIndex::Keyword(index))) if field.options.indexed => index,
            _ => {
                return Err(Error::InvalidQuery(
                    "terms aggregation requires indexed Keyword field".into(),
                ));
            }
        };
        let top_hits = aggregation.top_hits.as_ref();
        let plan = match top_hits {
            Some(options) => self.validate_search(query, options)?,
            None => self.plan(query)?,
        };
        let evaluated = plan.evaluate(&self.state.live_docs, self.state.documents.slots.len());
        let mut buckets: HashMap<u32, BucketState> = HashMap::new();
        for doc in &evaluated.docs {
            let Some(values) = index.doc_values.get(doc as usize) else {
                continue;
            };
            let score = evaluated.scores.get(doc);
            for &value in values {
                let bucket = buckets.entry(value).or_insert_with(|| BucketState {
                    docs: top_hits.map(|_| RoaringBitmap::new()),
                    count: 0,
                    max_score: 0.0,
                });
                bucket.add(doc, score);
            }
        }
        let highlight_terms = top_hits
            .map(|options| highlight::highlight_plan(&plan, options))
            .unwrap_or_default();
        let key = |id: u32| index.values.get(id as usize);
        let mut buckets = buckets.into_iter().collect::<Vec<_>>();
        buckets.sort_by(|(a_id, a), (b_id, b)| {
            b.max_score
                .total_cmp(&a.max_score)
                .then_with(|| key(*a_id).cmp(&key(*b_id)))
        });
        let buckets = buckets
            .into_iter()
            .skip(aggregation.offset)
            .take(aggregation.limit)
            .map(|(value, bucket)| {
                let hits = match (top_hits, &bucket.docs) {
                    (Some(options), Some(docs)) => {
                        let ranked = self.top_k(docs, &evaluated.scores, options);
                        self.hits(ranked, options, &highlight_terms)
                    }
                    _ => Vec::new(),
                };
                Bucket {
                    key: Value::String(key(value).map(ToString::to_string).unwrap_or_default()),
                    count: bucket.count,
                    max_score: bucket.max_score,
                    hits,
                }
            })
            .collect();
        Ok(AggregationResult {
            total: doc_count(&evaluated.docs),
            buckets,
        })
    }

    /// Live documents matching `query`.
    pub(crate) fn matching_docs(&self, query: &Query) -> Result<Vec<DocId>> {
        let plan = self.plan(query)?;
        Ok(plan
            .evaluate(&self.state.live_docs, self.state.documents.slots.len())
            .docs
            .iter()
            .collect())
    }
}

/// Document ids are `u32`, so a document count always fits `usize` on the
/// 32- and 64-bit targets this crate supports.
fn doc_count(docs: &RoaringBitmap) -> usize {
    usize::try_from(docs.len()).unwrap_or(usize::MAX)
}

struct BucketState {
    /// Documents of the bucket; only collected for top hits.
    docs: Option<RoaringBitmap>,
    count: u64,
    max_score: f32,
}

impl BucketState {
    fn add(&mut self, doc: DocId, score: f32) {
        if let Some(docs) = &mut self.docs {
            docs.insert(doc);
        }
        self.count += 1;
        self.max_score = self.max_score.max(score);
    }
}
