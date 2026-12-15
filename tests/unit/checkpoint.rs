use super::{AnalyzerSignature, CheckpointCodec};
use crate::{MemoryIndex, fixtures::*};
#[test]
fn checkpoint_rejects_a_different_analyzer() {
    let (fixture, index) = semantic_index();
    let current = AnalyzerSignature::current().0;
    let own = index
        .encode_checkpoint(CheckpointCodec::Raw, AnalyzerSignature(current))
        .unwrap();
    assert!(MemoryIndex::from_checkpoint(fixture.schema.clone(), &own.bytes).is_ok());
    for signature in [current ^ 1, current ^ 2, current ^ (1 << 8)] {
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
            result = Some(super::decode_zstd_bytes(&frame));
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
        result = Some(super::decode_zstd_bytes(&frames));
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
    use super::{Header, decode_zstd_bytes};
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
    let (fixture, small) = semantic_index();
    let mut large = MemoryIndex::new(small.schema().clone());
    for n in 0..3_000 {
        large
            .upsert(doc(
                &fixture,
                &format!("b{n}"),
                "w1",
                &format!("block {n} 移动端同步 quasar {}", n * 7919 % 1000),
            ))
            .unwrap();
    }
    for index in [&small, &large] {
        let raw = index.checkpoint_with(CheckpointCodec::Raw).unwrap().bytes;
        let zstd = index.checkpoint_with(CheckpointCodec::Zstd).unwrap().bytes;
        let header = zstd_rs::FrameHeader::parse(&zstd[Header::LEN..]).unwrap();
        assert_eq!(header.content_size, None);
        assert_eq!(
            decode_zstd_bytes(&zstd[Header::LEN..]).unwrap(),
            raw[Header::LEN..]
        );
        let restored = MemoryIndex::from_checkpoint(index.schema().clone(), &zstd).unwrap();
        assert_eq!(restored.len(), index.len());
    }
}
