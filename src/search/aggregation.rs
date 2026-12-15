use std::collections::HashMap;

use roaring::RoaringBitmap;

use crate::{
    Error, FieldId, MemoryIndex, Result, Value,
    index::{DocId, FieldIndex},
};

use super::{Query, SearchHit, SearchOptions, doc_count, eval};

#[derive(Debug, Clone)]
pub struct TermsAggregation {
    pub field: FieldId,
    pub limit: usize,
    pub offset: usize,
    pub top_hits: Option<SearchOptions>,
}

#[derive(Debug, Clone)]
pub struct Bucket {
    pub key: Value,
    pub count: u64,
    pub max_score: f32,
    pub hits: Vec<SearchHit>,
}

#[derive(Debug, Clone)]
pub struct AggregationResult {
    pub total: usize,
    pub buckets: Vec<Bucket>,
}

impl MemoryIndex {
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
        let mut highlight_terms = top_hits
            .map(|o| eval::requested_fields(&o.highlight_fields))
            .unwrap_or_default();
        let plan = match top_hits {
            Some(options) => self.validate_search(query, options)?,
            None => self.plan(query)?,
        };
        let evaluated = plan.execute(&self.state, &mut highlight_terms);
        let mut buckets: HashMap<u32, BucketState> = HashMap::new();
        for doc in &evaluated.docs {
            let score = evaluated.scores.get(doc);
            for &value in index.value_ids(doc) {
                let bucket = buckets.entry(value).or_insert_with(|| BucketState {
                    docs: top_hits.map(|_| RoaringBitmap::new()),
                    count: 0,
                    max_score: 0.0,
                });
                bucket.add(doc, score);
            }
        }
        let key = |id: u32| index.value(id);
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
