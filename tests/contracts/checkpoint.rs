use super::*;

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

#[test]
fn unsupported_checkpoint_format_requires_rebuild() {
    let (fixture, index) = semantic_index();
    let mut bytes = index.checkpoint().unwrap().bytes;
    bytes[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(
        matches!(MemoryIndex::from_checkpoint(fixture.schema,&bytes),
        Err(Error::InvalidCheckpoint(message)) if message.contains("rebuild required"))
    );
}

#[test]
fn symbol_highlights_round_trip() {
    let mut builder = Schema::builder();
    let body = builder.text("body", full_text(), FieldOptions::indexed_stored());
    let schema = builder.build().unwrap();
    let mut cold = MemoryIndex::new(schema.clone());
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
fn checkpoint_payload_length_high_bits_are_rejected() {
    let (fixture, index) = semantic_index();
    let mut bytes = index.checkpoint_with(CheckpointCodec::Raw).unwrap().bytes;
    let payload_len = u64::from_le_bytes(bytes[52..60].try_into().unwrap());
    bytes[52..60].copy_from_slice(&(payload_len | (1 << 32)).to_le_bytes());
    assert!(MemoryIndex::from_checkpoint(fixture.schema.clone(), &bytes).is_err());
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
            Err(Error::InvalidCheckpoint(_)) => {}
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
        Err(Error::InvalidCheckpoint(_))
    ));
}
