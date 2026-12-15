mod api;
mod checkpoint;
mod dictionary;
mod fixtures;
mod highlight;
mod mutation;
mod recall;
mod schema;

use fixtures::*;
use memory_indexer::*;

fn spans(highlights: &[Highlight]) -> Vec<(u32, u32)> {
    highlights
        .iter()
        .flat_map(|highlight| highlight.spans.iter().copied())
        .collect()
}

fn corpus() -> (MemoryIndex, FieldId, FieldId) {
    let mut b = Schema::builder();
    let text = b.text(
        "text",
        TextOptions::multilingual().with_prefix().with_positions(),
        FieldOptions::indexed_stored(),
    );
    let group = b.keyword("group", FieldOptions::indexed_stored());
    let mut index = MemoryIndex::new(b.build().unwrap());
    for (id, content) in [("A", "块锚点 doc"), ("B", "块级评论锚点 target document")] {
        let mut d = Document::new(id);
        d.add(text, content).add(group, id);
        index.upsert(d).unwrap();
    }
    (index, text, group)
}
