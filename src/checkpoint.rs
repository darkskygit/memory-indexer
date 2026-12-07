use std::fmt;

use crate::{Error, MemoryIndex, Result, Schema, index::IndexState};

const MAGIC: &[u8; 8] = b"MEMIDX01";
/// zstd payload with the analyzer signature in the header.
const VERSION_ZSTD_SIGNED: u32 = 4;
/// Raw payload with the analyzer signature in the header.
const VERSION_RAW_SIGNED: u32 = 5;

#[derive(Debug, Clone)]
pub struct Checkpoint {
    pub sequence: u64,
    pub bytes: Vec<u8>,
}

/// Payload encoding of a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CheckpointCodec {
    /// zstd when the `checkpoint-zstd` feature is enabled, raw otherwise.
    #[default]
    Auto,
    /// Uncompressed bincode payload, readable by every build.
    Raw,
    /// zstd-compressed payload; requires the `checkpoint-zstd` feature.
    Zstd,
}

/// Compile-time analyzer identity: the features that change which postings
/// are produced for a text (low byte) and the analyzer revision (above it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AnalyzerSignature(pub(crate) u32);

impl AnalyzerSignature {
    const CHINESE_JIEBA: u32 = 1;
    const PINYIN: u32 = 1 << 1;
    const FEATURE_MASK: u32 = 0xff;
    /// Bumped whenever tokenization, derivation or the payload layout changes
    /// the state produced for the same documents.
    pub(crate) const REVISION: u32 = 3;

    /// The signature of this build.
    pub(crate) const fn current() -> Self {
        let mut features = 0;
        if cfg!(feature = "chinese-jieba") {
            features |= Self::CHINESE_JIEBA;
        }
        if cfg!(feature = "pinyin") {
            features |= Self::PINYIN;
        }
        Self(features | (Self::REVISION << 8))
    }

    pub(crate) const fn revision(self) -> u32 {
        self.0 >> 8
    }
}

impl fmt::Display for AnalyzerSignature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let features = self.0 & Self::FEATURE_MASK;
        let names = [
            (Self::CHINESE_JIEBA, "chinese-jieba"),
            (Self::PINYIN, "pinyin"),
        ]
        .into_iter()
        .filter(|(bit, _)| features & bit != 0)
        .map(|(_, name)| name)
        .collect::<Vec<_>>();
        if names.is_empty() {
            f.write_str("no analyzer features")?;
        } else {
            f.write_str(&names.join("+"))?;
        }
        write!(f, " (revision {})", self.revision())
    }
}

/// Fixed-size checkpoint header (little endian):
/// magic, version, schema fingerprint, sequence, payload length, CRC32 of the
/// payload, analyzer signature.
#[derive(Debug)]
struct Header {
    version: u32,
    fingerprint: [u8; 32],
    sequence: u64,
    payload_len: u64,
    checksum: u32,
    signature: AnalyzerSignature,
}

impl Header {
    const LEN: usize = 8 + 4 + 32 + 8 + 8 + 4 + 4;

    fn encode(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&self.fingerprint);
        out.extend_from_slice(&self.sequence.to_le_bytes());
        out.extend_from_slice(&self.payload_len.to_le_bytes());
        out.extend_from_slice(&self.checksum.to_le_bytes());
        out.extend_from_slice(&self.signature.0.to_le_bytes());
    }

    /// Splits `bytes` into the header and the payload after it.
    fn parse(bytes: &[u8]) -> Result<(Self, &[u8])> {
        if bytes.get(..MAGIC.len()) != Some(MAGIC.as_slice()) {
            return Err(Error::InvalidCheckpoint("invalid checkpoint magic".into()));
        }
        let (mut header, payload) = bytes
            .split_at_checked(Self::LEN)
            .ok_or_else(|| Error::InvalidCheckpoint("checkpoint header is truncated".into()))?;
        let _magic: [u8; 8] = take(&mut header)?;
        let header = Self {
            version: u32::from_le_bytes(take(&mut header)?),
            fingerprint: take(&mut header)?,
            sequence: u64::from_le_bytes(take(&mut header)?),
            payload_len: u64::from_le_bytes(take(&mut header)?),
            checksum: u32::from_le_bytes(take(&mut header)?),
            signature: AnalyzerSignature(u32::from_le_bytes(take(&mut header)?)),
        };
        Ok((header, payload))
    }
}

fn take<const N: usize>(bytes: &mut &[u8]) -> Result<[u8; N]> {
    let (head, rest) = bytes
        .split_first_chunk::<N>()
        .ok_or_else(|| Error::InvalidCheckpoint("checkpoint header is truncated".into()))?;
    *bytes = rest;
    Ok(*head)
}

fn bincode_config() -> impl bincode::config::Config {
    bincode::config::standard().with_fixed_int_encoding()
}

impl MemoryIndex {
    pub fn checkpoint(&self) -> Result<Checkpoint> {
        self.checkpoint_with(CheckpointCodec::Auto)
    }

    pub fn checkpoint_with(&self, codec: CheckpointCodec) -> Result<Checkpoint> {
        self.encode_checkpoint(codec, AnalyzerSignature::current())
    }

    pub(crate) fn encode_checkpoint(
        &self,
        codec: CheckpointCodec,
        signature: AnalyzerSignature,
    ) -> Result<Checkpoint> {
        let sequence = self.state.change_sequence;
        // The payload is the index state alone: the schema is identified by
        // the fingerprint in the header and supplied again on restore.
        let encoded = bincode::serde::encode_to_vec(&self.state, bincode_config())
            .map_err(|error| Error::Codec(error.to_string()))?;
        let (version, payload) = match codec {
            CheckpointCodec::Raw => (VERSION_RAW_SIGNED, encoded),
            #[cfg(feature = "checkpoint-zstd")]
            CheckpointCodec::Auto | CheckpointCodec::Zstd => {
                (VERSION_ZSTD_SIGNED, compress_zstd(&encoded)?)
            }
            #[cfg(not(feature = "checkpoint-zstd"))]
            CheckpointCodec::Auto => (VERSION_RAW_SIGNED, encoded),
            #[cfg(not(feature = "checkpoint-zstd"))]
            CheckpointCodec::Zstd => {
                return Err(Error::Codec(
                    "zstd checkpoints require the checkpoint-zstd feature".into(),
                ));
            }
        };
        let header = Header {
            version,
            fingerprint: self.schema.fingerprint(),
            sequence,
            payload_len: payload.len() as u64,
            checksum: crc32fast::hash(&payload),
            signature,
        };
        let mut bytes = Vec::with_capacity(Header::LEN + payload.len());
        header.encode(&mut bytes);
        bytes.extend_from_slice(&payload);
        Ok(Checkpoint { sequence, bytes })
    }

    pub fn from_checkpoint(expected_schema: Schema, bytes: &[u8]) -> Result<Self> {
        let (header, payload) = Header::parse(bytes)?;
        // A checkpoint is a rebuildable cache: every other format (including the
        // unsigned ones of 0.4.x) cannot prove its postings match this build's
        // analyzer.
        let raw = match header.version {
            VERSION_ZSTD_SIGNED => false,
            VERSION_RAW_SIGNED => true,
            version => {
                return Err(Error::InvalidCheckpoint(format!(
                    "unsupported checkpoint format {version} (rebuild required)"
                )));
            }
        };
        let current = AnalyzerSignature::current();
        if header.signature != current {
            return Err(Error::InvalidCheckpoint(format!(
                "checkpoint analyzer mismatch (rebuild required): written with {}, this build uses {current}",
                header.signature
            )));
        }
        if header.fingerprint != expected_schema.fingerprint() {
            return Err(Error::InvalidCheckpoint(
                "checkpoint schema does not match expected schema".into(),
            ));
        }
        // Compared as u64: a usize cast would drop the high bits on wasm32.
        if payload.len() as u64 != header.payload_len || crc32fast::hash(payload) != header.checksum
        {
            return Err(Error::InvalidCheckpoint(
                "checkpoint payload length or checksum is invalid".into(),
            ));
        }
        let mut state = if raw {
            decode_payload(payload)?
        } else {
            decode_zstd_payload(payload)?
        };
        if state.change_sequence != header.sequence {
            return Err(Error::InvalidCheckpoint(
                "checkpoint change sequence is inconsistent".into(),
            ));
        }
        state
            .validate_and_rebuild(&expected_schema)
            .map_err(|error| {
                Error::InvalidCheckpoint(format!(
                    "checkpoint document state is inconsistent: {error}"
                ))
            })?;
        state.persisted_sequence = header.sequence;
        Ok(Self::from_parts(expected_schema, state))
    }

    pub fn mark_checkpoint_persisted(&mut self, sequence: u64) -> Result<()> {
        if sequence > self.state.change_sequence {
            return Err(Error::CheckpointSequenceInFuture {
                sequence,
                current: self.state.change_sequence,
            });
        }
        self.state.persisted_sequence = self.state.persisted_sequence.max(sequence);
        Ok(())
    }

    #[must_use]
    pub fn has_unpersisted_changes(&self) -> bool {
        self.state.change_sequence > self.state.persisted_sequence
    }

    #[must_use]
    pub fn change_sequence(&self) -> u64 {
        self.state.change_sequence
    }
}

fn decode_payload(payload: &[u8]) -> Result<IndexState> {
    let (decoded, consumed): (IndexState, usize) =
        bincode::serde::decode_from_slice(payload, bincode_config())
            .map_err(|error| Error::InvalidCheckpoint(error.to_string()))?;
    if consumed != payload.len() {
        return Err(Error::InvalidCheckpoint(
            "checkpoint contains trailing decoded bytes".into(),
        ));
    }
    Ok(decoded)
}

/// zstd level used for checkpoints (fast; checkpoints are rebuildable caches).
#[cfg(feature = "checkpoint-zstd")]
const ZSTD_LEVEL: i32 = 1;
/// Upper bound on a decoded checkpoint payload.
#[cfg(feature = "checkpoint-zstd")]
const MAX_DECODED_PAYLOAD: usize = 1 << 30;

#[cfg(feature = "checkpoint-zstd")]
fn compress_zstd(encoded: &[u8]) -> Result<Vec<u8>> {
    // Symmetric with decoding: never write a zstd checkpoint this version
    // would refuse to read back.
    if encoded.len() > MAX_DECODED_PAYLOAD {
        return Err(Error::Codec(format!(
            "checkpoint payload of {} bytes exceeds the {MAX_DECODED_PAYLOAD}-byte zstd limit; use CheckpointCodec::Raw",
            encoded.len()
        )));
    }
    // No Frame_Content_Size: decoders then grow their output with the blocks
    // that really decode instead of reserving a size taken from the header.
    let config = zstd_rs::CompressionConfig {
        level: ZSTD_LEVEL,
        content_size: false,
        ..zstd_rs::CompressionConfig::FAST
    };
    let mut compressor =
        zstd_rs::Compressor::new(config).map_err(|error| Error::Codec(error.to_string()))?;
    let mut out = Vec::with_capacity(encoded.len() / 4 + 64);
    compressor
        .compress(encoded, None, &mut out)
        .map_err(|error| Error::Codec(error.to_string()))?;
    Ok(out)
}

#[cfg(feature = "checkpoint-zstd")]
fn decode_zstd_payload(payload: &[u8]) -> Result<IndexState> {
    decode_payload(&decode_zstd_bytes(payload)?)
}

/// Decodes the single zstd frame of a checkpoint payload. Checkpoint frames
/// never carry a content size: `zstd-rs` would reserve and zero-fill a declared
/// size before decoding a block, so such frames are refused. Without it the
/// output only grows with decoded blocks, bounded by `MAX_DECODED_PAYLOAD`.
#[cfg(feature = "checkpoint-zstd")]
pub(crate) fn decode_zstd_bytes(payload: &[u8]) -> Result<Vec<u8>> {
    let invalid = |error: zstd_rs::Error| Error::InvalidCheckpoint(error.to_string());
    if zstd_rs::FrameHeader::parse(payload)
        .map_err(invalid)?
        .content_size
        .is_some()
    {
        return Err(Error::InvalidCheckpoint(
            "zstd checkpoint frame declares a content size (rebuild required)".into(),
        ));
    }
    let mut decoded = Vec::new();
    // Exactly one frame: `decompress` would go on to decode any frame
    // concatenated after it.
    let consumed = zstd_rs::Decompressor::new()
        .decompress_frame(payload, None, MAX_DECODED_PAYLOAD, &mut decoded)
        .map_err(invalid)?;
    if consumed != payload.len() {
        return Err(Error::InvalidCheckpoint(
            "checkpoint contains trailing bytes after its zstd frame".into(),
        ));
    }
    Ok(decoded)
}

#[cfg(not(feature = "checkpoint-zstd"))]
fn decode_zstd_payload(_payload: &[u8]) -> Result<IndexState> {
    Err(Error::InvalidCheckpoint(
        "zstd checkpoint requires the checkpoint-zstd feature".into(),
    ))
}
