//! Checkpoint format, codecs and rejection of foreign or inconsistent payloads.

use super::*;
use crate::{CheckpointCodec, analysis::TermDomain, checkpoint::AnalyzerSignature};

#[test]
fn checkpoint_codecs_round_trip() {
    let (fixture, index) = semantic_index();
    let mut codecs = vec![CheckpointCodec::Auto, CheckpointCodec::Raw];
    if cfg!(feature = "checkpoint-zstd") {
        codecs.push(CheckpointCodec::Zstd);
    }
    for codec in codecs {
        let checkpoint = index.checkpoint_with(codec).unwrap();
        let version = u32::from_le_bytes(checkpoint.bytes[8..12].try_into().unwrap());
        let expected = match codec {
            CheckpointCodec::Raw => 5,
            CheckpointCodec::Zstd => 4,
            CheckpointCodec::Auto => {
                if cfg!(feature = "checkpoint-zstd") {
                    4
                } else {
                    5
                }
            }
        };
        assert_eq!(version, expected, "{codec:?}");
        let restored =
            MemoryIndex::from_checkpoint(fixture.schema.clone(), &checkpoint.bytes).unwrap();
        assert_eq!(restored.len(), index.len());
        for query in [
            "qua",
            "quasr",
            "移动端同步",
            "C#",
            "red blue green",
            "yidong",
        ] {
            let left = search(&restored, &fixture, query);
            let right = search(&index, &fixture, query);
            assert_eq!(ids(&left), ids(&right), "{codec:?} {query}");
            for (a, b) in left.hits.iter().zip(&right.hits) {
                assert_eq!(a.score.to_bits(), b.score.to_bits(), "{codec:?} {query}");
                assert_eq!(a.highlights, b.highlights, "{codec:?} {query}");
            }
        }
    }
    #[cfg(not(feature = "checkpoint-zstd"))]
    assert!(index.checkpoint_with(CheckpointCodec::Zstd).is_err());
}

/// A real 0.4.1 (format 1) checkpoint of a `body` text field holding `C`,
/// `C#` and `C++`. It predates symbol tokens and analyzer signatures, so
/// every build must refuse it and ask for a rebuild.
const CHECKPOINT_V1_0_4_1: &[u8] = include_bytes!("testdata/checkpoint-v1-0.4.1.bin");

fn v1_fixture_schema() -> Schema {
    let mut builder = Schema::builder().position_encoding(PositionEncoding::Utf16);
    builder.text(
        "body",
        TextOptions::multilingual()
            .with_prefix()
            .with_fuzzy()
            .with_positions(),
        FieldOptions::indexed_stored(),
    );
    builder.build().unwrap()
}

#[test]
fn unsigned_checkpoints_require_a_rebuild() {
    let schema = v1_fixture_schema();
    assert_eq!(&CHECKPOINT_V1_0_4_1[..8], b"MEMIDX01");
    assert_eq!(CHECKPOINT_V1_0_4_1[8..12], 1u32.to_le_bytes());
    let error = MemoryIndex::from_checkpoint(schema.clone(), CHECKPOINT_V1_0_4_1)
        .err()
        .map(|error| error.to_string())
        .unwrap_or_default();
    assert!(error.contains("format 1 (rebuild required)"), "{error}");
    // A signed checkpoint of the same index restores and matches a cold build.
    let mut cold = MemoryIndex::new(schema.clone());
    let body = crate::FieldId(0);
    for (id, text) in [("plain", "C"), ("sharp", "C#"), ("plus", "C++")] {
        let mut document = Document::new(id);
        document.add(body, text);
        cold.upsert(document).unwrap();
    }
    let signed = cold.checkpoint().unwrap();
    let restored = MemoryIndex::from_checkpoint(schema, &signed.bytes).unwrap();
    for query in ["C#", "C++", "C"] {
        let run = |index: &MemoryIndex| {
            let mut options = SearchOptions::new(10);
            options.highlight_fields = vec![body];
            let result = index
                .search(&Query::text(body, query, SearchMode::Auto), options)
                .unwrap();
            result
                .hits
                .into_iter()
                .map(|hit| (hit.id, hit.highlights))
                .collect::<Vec<_>>()
        };
        assert_eq!(run(&restored), run(&cold), "{query}");
        assert!(!run(&cold).is_empty(), "{query}");
    }
}

#[test]
fn checkpoint_rejects_a_different_analyzer() {
    let (fixture, index) = semantic_index();
    let current = AnalyzerSignature::current().0;
    // Same signature: accepted.
    let own = index
        .encode_checkpoint(CheckpointCodec::Raw, AnalyzerSignature(current))
        .unwrap();
    assert!(MemoryIndex::from_checkpoint(fixture.schema.clone(), &own.bytes).is_ok());
    // Written by a build with the pinyin feature toggled, or by an older
    // analyzer revision: rejected with a rebuild hint.
    // `(current & 0xff) | 1 << 8` is a revision-1 (pre-MI-2) signature, e.g.
    // 0x102 for a pinyin-only build.
    for signature in [
        current ^ 0b10,
        current ^ 0b01,
        current & 0xff,
        (current & 0xff) | (1 << 8),
        (current & 0xff) | (2 << 8),
    ] {
        let other = index
            .encode_checkpoint(CheckpointCodec::Raw, AnalyzerSignature(signature))
            .unwrap();
        let error = MemoryIndex::from_checkpoint(fixture.schema.clone(), &other.bytes)
            .err()
            .map(|error| error.to_string())
            .unwrap_or_default();
        assert!(
            error.contains("analyzer mismatch"),
            "{signature:#x}: {error}"
        );
        assert!(error.contains("rebuild"), "{error}");
    }
}

#[test]
fn checkpoint_payload_length_high_bits_are_rejected() {
    let (fixture, index) = semantic_index();
    let mut bytes = index.checkpoint_with(CheckpointCodec::Raw).unwrap().bytes;
    let payload_len = u64::from_le_bytes(bytes[52..60].try_into().unwrap());
    bytes[52..60].copy_from_slice(&(payload_len | (1 << 32)).to_le_bytes());
    assert!(MemoryIndex::from_checkpoint(fixture.schema.clone(), &bytes).is_err());
}

/// A checkpoint whose occupied slot is missing from the live set is refused:
/// search would skip the document while `highlight_values` (through its
/// external id) would still read it.
#[test]
fn checkpoint_rejects_occupied_slot_outside_live_docs() {
    let (fixture, mut index) = semantic_index();
    let doc = index.state.live_docs.min().unwrap();
    index.state.live_docs.remove(doc);
    for codec in [CheckpointCodec::Raw, CheckpointCodec::Auto] {
        let bytes = index.checkpoint_with(codec).unwrap().bytes;
        let error = MemoryIndex::from_checkpoint(fixture.schema.clone(), &bytes)
            .err()
            .map(|error| error.to_string())
            .unwrap_or_default();
        assert!(
            error.contains("occupied document slots do not match live documents"),
            "{codec:?}: {error}"
        );
    }
}

#[test]
fn analyzer_revision_is_three() {
    // 3: pinyin postings only for `pinyin` fields, no per-document lengths
    // or empty value states in the payload.
    assert_eq!(AnalyzerSignature::current().revision(), 3);
}

#[cfg(feature = "checkpoint-zstd")]
#[test]
fn zstd_checkpoint_is_a_standard_frame() {
    let (_, index) = semantic_index();
    let bytes = index.checkpoint_with(CheckpointCodec::Zstd).unwrap().bytes;
    // RFC 8878 frame magic right after the 68-byte signed header.
    assert_eq!(bytes[68..72], [0x28, 0xb5, 0x2f, 0xfd]);
    let schema = index.schema().clone();
    // Corrupted frames (bad magic, truncated, flipped body byte) are errors,
    // never panics; the outer CRC is recomputed so only the frame is wrong.
    let corrupt = |mutate: &dyn Fn(&mut Vec<u8>)| {
        let mut payload = bytes[68..].to_vec();
        mutate(&mut payload);
        with_zstd_payload(&bytes, &payload)
    };
    let bad_magic = corrupt(&|payload| payload[0] ^= 0xff);
    assert!(MemoryIndex::from_checkpoint(schema.clone(), &bad_magic).is_err());
    let truncated = corrupt(&|payload| payload.truncate(payload.len() / 2));
    assert!(MemoryIndex::from_checkpoint(schema.clone(), &truncated).is_err());
    let flipped = corrupt(&|payload| {
        let middle = payload.len() / 2;
        payload[middle] ^= 0xff;
    });
    let _ = MemoryIndex::from_checkpoint(schema, &flipped);
}

/// Replaces the payload of a signed checkpoint, fixing its length and CRC.
#[cfg(feature = "checkpoint-zstd")]
fn with_zstd_payload(checkpoint: &[u8], payload: &[u8]) -> Vec<u8> {
    let mut out = checkpoint[..68].to_vec();
    out[52..60].copy_from_slice(&(payload.len() as u64).to_le_bytes());
    out[60..64].copy_from_slice(&crc32fast::hash(payload).to_le_bytes());
    out.extend_from_slice(payload);
    out
}

/// Frames declaring a content size (which zstd-rs would preallocate) are
/// refused, whatever the size: huge, plausible, or exact.
#[cfg(feature = "checkpoint-zstd")]
#[test]
fn zstd_frames_with_content_size_are_rejected() {
    let (_, index) = semantic_index();
    let bytes = index.checkpoint_with(CheckpointCodec::Zstd).unwrap().bytes;
    for declared in [
        100u64 << 30,
        u64::MAX >> 2,
        u64::MAX,
        512 << 20,
        64 << 20,
        4 << 20,
        1,
    ] {
        // magic, FHD (8-byte content size, window descriptor present),
        // window descriptor, content size, then a raw last block of 1 byte.
        let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, 0xc0, 0x00];
        frame.extend_from_slice(&declared.to_le_bytes());
        frame.extend_from_slice(&[0x09, 0x00, 0x00, 0x00]);
        let crafted = with_zstd_payload(&bytes, &frame);
        match MemoryIndex::from_checkpoint(index.schema().clone(), &crafted) {
            Err(crate::Error::InvalidCheckpoint(_)) => {}
            other => panic!("declared {declared}: {:?}", other.map(|index| index.len())),
        }
    }
    // A valid frame of the real payload that carries its content size.
    let raw = index.checkpoint_with(CheckpointCodec::Raw).unwrap().bytes;
    let mut compressor = zstd_rs::Compressor::new(zstd_rs::CompressionConfig::FAST).unwrap();
    let mut frame = Vec::new();
    compressor.compress(&raw[68..], None, &mut frame).unwrap();
    assert!(
        zstd_rs::FrameHeader::parse(&frame)
            .unwrap()
            .content_size
            .is_some()
    );
    let crafted = with_zstd_payload(&bytes, &frame);
    assert!(matches!(
        MemoryIndex::from_checkpoint(index.schema().clone(), &crafted),
        Err(crate::Error::InvalidCheckpoint(_))
    ));
}

#[cfg(feature = "checkpoint-zstd")]
mod zstd_allocation {
    use std::{
        alloc::{GlobalAlloc, Layout, System},
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    /// Records the largest single allocation request while tracking is on.
    struct Tracking;

    static TRACKING: AtomicBool = AtomicBool::new(false);
    static LARGEST: AtomicUsize = AtomicUsize::new(0);

    fn record(size: usize) {
        if TRACKING.load(Ordering::Relaxed) {
            LARGEST.fetch_max(size, Ordering::Relaxed);
        }
    }

    unsafe impl GlobalAlloc for Tracking {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            record(layout.size());
            unsafe { System.alloc(layout) }
        }

        unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
            record(layout.size());
            unsafe { System.alloc_zeroed(layout) }
        }

        unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
            unsafe { System.dealloc(ptr, layout) }
        }

        unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
            record(new_size);
            unsafe { System.realloc(ptr, layout, new_size) }
        }
    }

    #[global_allocator]
    static GLOBAL: Tracking = Tracking;

    /// Largest allocation made while running `body`.
    pub(super) fn largest_allocation(body: impl FnOnce()) -> usize {
        LARGEST.store(0, Ordering::Relaxed);
        TRACKING.store(true, Ordering::Relaxed);
        body();
        TRACKING.store(false, Ordering::Relaxed);
        LARGEST.load(Ordering::Relaxed)
    }
}

/// A 32 KiB frame declaring 512 MiB with a broken first block fails without
/// the decoder ever reserving the declared size, in both the windowed and the
/// single-segment header layout, as does one without a declared size.
#[cfg(feature = "checkpoint-zstd")]
#[test]
fn zstd_declared_size_is_not_preallocated() {
    const DECLARED: u64 = 512 << 20;
    for descriptor in [0xc0u8, 0xe0, 0x00] {
        let mut frame = vec![0x28, 0xb5, 0x2f, 0xfd, descriptor];
        if descriptor & 0x20 == 0 {
            frame.push(13 << 3); // 8 MiB window
        }
        if descriptor & 0xc0 != 0 {
            frame.extend_from_slice(&DECLARED.to_le_bytes());
        }
        // Last block with the reserved block type 3.
        frame.extend_from_slice(&[0b111, 0, 0]);
        frame.resize(32 << 10, 0);
        let mut result = None;
        let largest = zstd_allocation::largest_allocation(|| {
            result = Some(crate::checkpoint::decode_zstd_bytes(&frame));
        });
        assert!(
            matches!(result, Some(Err(crate::Error::InvalidCheckpoint(_)))),
            "{result:?}"
        );
        assert!(
            largest <= 1 << 20,
            "descriptor {descriptor:#x}: largest allocation {largest}"
        );
    }
    // A valid empty frame (no content size) followed by the hostile one:
    // decoding must stop at the first frame instead of sizing output for the
    // second, and the trailing frame is refused.
    let mut frames = vec![0x28, 0xb5, 0x2f, 0xfd, 0x00, 0x00, 0x01, 0x00, 0x00];
    frames.extend_from_slice(&[0x28, 0xb5, 0x2f, 0xfd, 0xc0, 13 << 3]);
    frames.extend_from_slice(&DECLARED.to_le_bytes());
    frames.extend_from_slice(&[0b111, 0, 0]);
    frames.resize(32 << 10, 0);
    let mut result = None;
    let largest = zstd_allocation::largest_allocation(|| {
        result = Some(crate::checkpoint::decode_zstd_bytes(&frames));
    });
    assert!(
        matches!(result, Some(Err(crate::Error::InvalidCheckpoint(_)))),
        "{result:?}"
    );
    assert!(
        largest <= 1 << 20,
        "concatenated frames: largest allocation {largest}"
    );
}

/// Checkpoint frames carry no content size and decode to the same bytes: a
/// hand-made raw frame with a content checksum (corruption detected) and the
/// zstd-rs frames of a small and a large real checkpoint.
#[cfg(feature = "checkpoint-zstd")]
#[test]
fn zstd_checkpoints_round_trip_without_content_size() {
    use crate::checkpoint::decode_zstd_bytes;
    let data = b"memory-indexer zstd frame round trip ".repeat(40);
    // Windowed (1 KiB) raw frame with Content_Checksum and no content size.
    let mut raw = vec![0x28, 0xb5, 0x2f, 0xfd, 0x04, 0x00];
    let block = &data[..200];
    let header = 1u32 | (200 << 3);
    raw.extend_from_slice(&header.to_le_bytes()[..3]);
    raw.extend_from_slice(block);
    raw.extend_from_slice(&(zstd_rs::xxh64(block, 0) as u32).to_le_bytes());
    assert_eq!(decode_zstd_bytes(&raw).unwrap(), block);
    let mut bad = raw.clone();
    let last = bad.len() - 1;
    bad[last] ^= 0xff;
    assert!(decode_zstd_bytes(&bad).is_err());
    let (_, small) = semantic_index();
    let mut large = MemoryIndex::new(small.schema().clone());
    for n in 0..3_000 {
        large
            .upsert(doc(
                &client_fixture(),
                &format!("b{n}"),
                "w1",
                &format!("block {n} 移动端同步 quasar {}", n * 7919 % 1000),
            ))
            .unwrap();
    }
    for index in [&small, &large] {
        let raw = index.checkpoint_with(CheckpointCodec::Raw).unwrap().bytes;
        let zstd = index.checkpoint_with(CheckpointCodec::Zstd).unwrap().bytes;
        let header = zstd_rs::FrameHeader::parse(&zstd[68..]).unwrap();
        assert_eq!(header.content_size, None);
        assert_eq!(decode_zstd_bytes(&zstd[68..]).unwrap(), raw[68..]);
        let restored = MemoryIndex::from_checkpoint(index.schema().clone(), &zstd).unwrap();
        assert_eq!(restored.len(), index.len());
    }
}

type Corrupt = fn(&mut MemoryIndex, &Fixture);

fn text_mut<'a>(index: &'a mut MemoryIndex, fixture: &Fixture) -> &'a mut TextIndex {
    match &mut index.state.fields[fixture.content.index()] {
        FieldIndex::Text(index) => index,
        _ => unreachable!("content is a text field"),
    }
}

/// Restores `semantic_index` after `corrupt`ed its state (a crafted
/// checkpoint with a valid checksum).
fn restore_corrupted(corrupt: Corrupt) -> (Fixture, crate::Result<MemoryIndex>) {
    let (fixture, mut index) = semantic_index();
    corrupt(&mut index, &fixture);
    let checkpoint = index
        .encode_checkpoint(CheckpointCodec::Raw, AnalyzerSignature::current())
        .unwrap();
    let restored = MemoryIndex::from_checkpoint(fixture.schema.clone(), &checkpoint.bytes);
    (fixture, restored)
}

/// Tables later code indexes by (posting lists per term or value, free
/// slots) are validated before any lookup map or recall table is rebuilt:
/// an inconsistent checkpoint is refused with `InvalidCheckpoint`, never a
/// panic.
#[test]
fn structurally_inconsistent_checkpoints_are_rejected() {
    let cases: [(&str, Corrupt); 3] = [
        ("text term without postings", |index, fixture| {
            text_mut(index, fixture).terms.push("ghost".into());
        }),
        (
            "keyword value without postings",
            |index, fixture| match &mut index.state.fields[fixture.workspace.index()] {
                FieldIndex::Keyword(keyword) => keyword.values.push("ghost".into()),
                _ => unreachable!("workspace is a keyword field"),
            },
        ),
        ("free slot in use", |index, _| {
            let live = index.state.live_docs.min().unwrap_or_default();
            index.state.documents.free.push(live);
        }),
    ];
    for (name, corrupt) in cases {
        let (_, result) = restore_corrupted(corrupt);
        assert!(
            matches!(result, Err(crate::Error::InvalidCheckpoint(_))),
            "{name}: {:?}",
            result.err()
        );
    }
}

/// References that are only ever read with bounds checks (posting documents,
/// term ids of document states) are not scanned on restore; a checkpoint
/// with dangling ones still searches, mutates and optimizes without panicking.
#[test]
fn dangling_references_in_checkpoints_never_panic() {
    let cases: [(&str, Corrupt); 2] = [
        ("text posting out of range", |index, fixture| {
            let postings = &mut text_mut(index, fixture).postings[TermDomain::Original];
            for posting in postings.iter_mut().flatten() {
                posting.doc = u32::MAX;
            }
        }),
        ("text state with unknown term", |index, fixture| {
            for state in text_mut(index, fixture).doc_states.iter_mut().flatten() {
                for entry in &mut state.terms {
                    entry.term = u32::MAX;
                }
                for value in &mut state.values {
                    for entry in &mut value.positions {
                        entry.term = u32::MAX;
                    }
                }
            }
        }),
    ];
    for (name, corrupt) in cases {
        let (fixture, result) = restore_corrupted(corrupt);
        let Ok(mut index) = result else {
            continue;
        };
        for query in ["quasar", "移动端同步", "red blue green", "qua"] {
            assert!(
                search(&index, &fixture, query).total <= index.len(),
                "{name}"
            );
        }
        index
            .upsert(doc(&fixture, "sample", "w1", "replaced text"))
            .unwrap();
        index
            .delete_by_query(&Query::term(fixture.workspace, "w1"))
            .unwrap();
        index.optimize();
        assert!(index.checkpoint().is_ok(), "{name}");
    }
}
