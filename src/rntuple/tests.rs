//! RNTuples built by hand, envelope by envelope, for the limits on what a file can make the reader do: the depth of
//! the field tree, the clusters' memory, and the zeros of deferred columns.

use super::format::tests::Writer;
use super::format::{FOOTER, HEADER, PAGE_LIST};
use super::*;
use crate::source::MemorySource;

/// A field: its parent (its own index for a top-level field), structural role, name, type and repetitions.
struct F(u32, u16, String, &'static str, u64);
/// A column: its type code, bits per element, field, and first element (0 unless deferred).
struct C(u16, u16, u32, i64);
/// A cluster: its entries and the pages of the columns it lists (the first `len()`), each page its element count
/// and bytes.
struct K(u64, Vec<Vec<(u32, Vec<u8>)>>);

const RECORD: u16 = 2;
const REAL32: u16 = 0x0C;

/// The bytes of an RNTuple of `fields`, `columns` and `clusters` (one cluster group), uncompressed: the header
/// envelope, the pages, the page list and the footer; and its anchor.
fn build(fields: &[F], columns: &[C], clusters: &[K]) -> (MemorySource, Anchor) {
    let mut w = Writer::default();
    w.u64(0).string("nt").string("").string("hand");
    w.list(fields.len() as u32, |w| {
        for F(parent, structure, name, type_name, repetitions) in fields {
            w.record(|w| {
                w.u32(0)
                    .u32(0)
                    .u32(*parent)
                    .u16(*structure)
                    .u16((*repetitions > 0) as u16);
                w.string(name).string(type_name).string("").string("");
                if *repetitions > 0 {
                    w.u64(*repetitions);
                }
            });
        }
    });
    w.list(columns.len() as u32, |w| {
        for C(kind, bits, field, first) in columns {
            w.record(|w| {
                w.u16(*kind)
                    .u16(*bits)
                    .u32(*field)
                    .u16((*first != 0) as u16)
                    .u16(0);
                if *first != 0 {
                    w.u64(*first as u64);
                }
            });
        }
    });
    w.list(0, |_| {}).list(0, |_| {});
    let mut data = w.envelope(HEADER);
    let header = (0, data.len() as u64);
    let checksum = u64::from_le_bytes(data[data.len() - 8..].try_into().unwrap());
    let mut locators = Vec::new();
    for K(_, listed) in clusters {
        locators.push(
            listed
                .iter()
                .map(|pages| {
                    pages
                        .iter()
                        .map(|(n, bytes)| {
                            let at = data.len() as u64;
                            data.extend(bytes);
                            (*n, bytes.len() as u32, at)
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>(),
        );
    }
    let mut w = Writer::default();
    w.u64(checksum);
    let mut first = 0;
    w.list(clusters.len() as u32, |w| {
        for K(entries, _) in clusters {
            w.record(|w| {
                w.u64(first).u64(*entries);
            });
            first += entries;
        }
    });
    let mut elements = vec![0u64; columns.len()];
    w.list(clusters.len() as u32, |w| {
        for listed in &locators {
            w.list(listed.len() as u32, |w| {
                for (c, pages) in listed.iter().enumerate() {
                    // The pages, then the column's first element in the cluster and its compression.
                    w.list(pages.len() as u32, |w| {
                        for &(n, size, at) in pages {
                            w.u32(n).u32(size).u64(at);
                        }
                        w.u64(elements[c]).u32(0);
                    });
                    elements[c] += pages.iter().map(|p| p.0 as u64).sum::<u64>();
                }
            });
        }
    });
    let list = w.envelope(PAGE_LIST);
    let page_list = (data.len() as u64, list.len() as u64);
    data.extend(list);
    let mut w = Writer::default();
    w.u64(0).u64(checksum).record(|_| {});
    w.list(1, |w| {
        w.record(|w| {
            w.u64(0)
                .u64(first)
                .u32(clusters.len() as u32)
                .u64(page_list.1)
                .u32(page_list.1 as u32)
                .u64(page_list.0);
        });
    });
    let footer = w.envelope(FOOTER);
    let at = data.len() as u64;
    let len = footer.len() as u64;
    data.extend(footer);
    let anchor = Anchor {
        version: [1, 0, 1, 0],
        seek_header: header.0,
        nbytes_header: header.1,
        len_header: header.1,
        seek_footer: at,
        nbytes_footer: len,
        len_footer: len,
        max_key_size: 0,
    };
    (MemorySource(data), anchor)
}

/// A chain of `depth` fields: untyped records, each the only subfield of the one before, then a `float` leaf of one
/// entry, 2.5.
fn chain(depth: usize) -> (MemorySource, Anchor) {
    let mut fields: Vec<F> = (0..depth - 1)
        .map(|i| F(i.saturating_sub(1) as u32, RECORD, format!("r{i}"), "", 0))
        .collect();
    fields.push(F(
        (depth as u32).saturating_sub(2),
        0,
        "x".into(),
        "float",
        0,
    ));
    build(
        &fields,
        &[C(REAL32, 32, depth as u32 - 1, 0)],
        &[K(1, vec![vec![(1, 2.5f32.to_le_bytes().to_vec())]])],
    )
}

/// The leaf at the bottom of a chain, read through its top-level field.
fn read_chain(depth: usize) -> Result<f32> {
    let (source, anchor) = chain(depth);
    let nt = open_with_anchor(&source, anchor, "nt")?;
    let mut data = read::read_field(&source, &nt, &nt.fields[0].name, 0, 1)?;
    while let FieldData::Record { mut fields, .. } = data {
        data = fields.pop().unwrap().1;
    }
    let FieldData::Values(v) = data else {
        panic!("a leaf")
    };
    Ok(f32::from_le_bytes(v.bytes[..].try_into().unwrap()))
}

/// On a thread of 2 MiB, the stack a spawned thread has unless asked otherwise.
fn on_small_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap()
}

#[test]
fn field_trees_read_to_the_depth_bound_and_deeper_ones_are_refused() {
    assert_eq!(on_small_stack(|| read_chain(3).unwrap()), 2.5);
    assert_eq!(on_small_stack(|| read_chain(MAX_FIELD_DEPTH).unwrap()), 2.5);
    let deeper = on_small_stack(|| read_chain(MAX_FIELD_DEPTH + 1));
    assert!(
        matches!(&deeper, Err(Error::Unsupported(m)) if m.contains("deeper than")),
        "{deeper:?}"
    );
    assert!(on_small_stack(|| read_chain(4 * MAX_FIELD_DEPTH)).is_err());
}

/// How deep a chain reads, for measuring the stack a level takes: `RNTUPLE_DEPTH=<n> cargo test depth_probe --
/// --ignored` reads a chain of `n` levels (with `MAX_FIELD_DEPTH` raised above it) on a 2 MiB thread; the process
/// aborts when the stack runs out.
#[test]
#[ignore]
fn depth_probe() {
    let depth: usize =
        std::env::var("RNTUPLE_DEPTH").map_or(MAX_FIELD_DEPTH, |d| d.parse().unwrap());
    assert_eq!(on_small_stack(move || read_chain(depth).unwrap()), 2.5);
}

/// The heap bytes the clusters hold: the vectors of clusters, column ranges, pages and page starts.
fn cluster_bytes(nt: &RNTuple) -> usize {
    use std::mem::size_of;
    nt.clusters.capacity() * size_of::<Cluster>()
        + nt.clusters
            .iter()
            .map(|c| {
                c.columns.capacity() * size_of::<ColumnRange>()
                    + c.columns
                        .iter()
                        .map(|r| r.pages.capacity() * size_of::<Page>() + r.starts.capacity() * 8)
                        .sum::<usize>()
            })
            .sum::<usize>()
}

#[test]
fn clusters_take_memory_by_their_page_lists_not_by_columns_times_clusters() {
    // 50 000 float columns added after the last cluster was written, over 40 000 clusters of one entry that list
    // none of them, then one cluster listing the first two: one with a page, one with none.
    let (n_columns, n_clusters) = (50_000u32, 40_000usize);
    let fields: Vec<F> = (0..n_columns)
        .map(|i| F(i, 0, format!("c{i}"), "float", 0))
        .collect();
    let columns: Vec<C> = (0..n_columns)
        .map(|i| C(REAL32, 32, i, n_clusters as i64))
        .collect();
    let mut clusters: Vec<K> = (0..n_clusters).map(|_| K(1, Vec::new())).collect();
    clusters.push(K(
        2,
        vec![vec![(1, 4.0f32.to_le_bytes().to_vec())], Vec::new()],
    ));
    let (source, anchor) = build(&fields, &columns, &clusters);
    let nt = open_with_anchor(&source, anchor, "nt").unwrap();
    assert_eq!(
        (nt.clusters.len(), nt.columns.len(), nt.entries),
        (n_clusters + 1, n_columns as usize, n_clusters as u64 + 2)
    );
    let bytes = cluster_bytes(&nt);
    eprintln!("{n_columns} columns, {} clusters, a file of {} bytes: the clusters hold {bytes} bytes of heap", n_clusters + 1, source.0.len());
    assert!(
        bytes < source.0.len(),
        "{bytes} bytes for the clusters of a file of {}",
        source.0.len()
    );
    // The columns a cluster does not list answer as the deferred columns they are: zeros, then their pages.
    let last = nt.clusters.last().unwrap();
    assert_eq!(
        (
            last.pages(0).len(),
            last.pages(1).len(),
            last.pages(7).len(),
            last.compression(7)
        ),
        (1, 0, 0, 0)
    );
    let read = |name: &str| {
        read::read_field(&source, &nt, name, n_clusters as u64 - 2, nt.entries)
            .unwrap()
            .into_values()
            .unwrap()
            .bytes
    };
    let floats = |values: &[f32]| {
        values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
    };
    assert_eq!(read("c0"), floats(&[0.0, 0.0, 0.0, 4.0]));
    assert_eq!(read("c1"), floats(&[0.0; 4]));
    assert_eq!(read("c49999"), floats(&[0.0; 4]));
}

#[test]
fn zeros_without_pages_are_bounded_per_call() {
    // A float and an array of 1024 floats, both added while writing after the first entry, in a cluster that claims
    // 2^40 entries and lists neither: every element is a zero no page holds.
    let fields = [
        F(0, 0, "x".into(), "float", 0),
        F(1, 0, "a".into(), "std::array<float,1024>", 1024),
        F(1, 0, "_0".into(), "float", 0),
    ];
    let columns = [C(REAL32, 32, 0, 1), C(REAL32, 32, 2, 1024)];
    let (source, anchor) = build(&fields, &columns, &[K(1 << 40, Vec::new())]);
    let nt = open_with_anchor(&source, anchor, "nt").unwrap();
    let refused = |name: &str, last: u64| match read::read_field(&source, &nt, name, 0, last) {
        Err(Error::Unsupported(m)) => assert!(m.contains("ask for fewer entries per call"), "{m}"),
        other => panic!("{name} over {last} entries: {other:?}"),
    };
    refused("x", 1 << 40);
    refused("x", MAX_ZEROS_PER_READ + 1);
    refused("a", MAX_ZEROS_PER_READ / 1024 + 1);
    let x = read::read_field(&source, &nt, "x", (1 << 40) - 10, 1 << 40).unwrap();
    assert_eq!(x.into_values().unwrap().bytes, vec![0; 40]);
    let FieldData::Array { size: 1024, items } =
        read::read_field(&source, &nt, "a", 5, 15).unwrap()
    else {
        panic!("an array")
    };
    assert_eq!(items.into_values().unwrap().bytes, vec![0; 10 * 1024 * 4]);
}

/// Write `blob` into `file` using ROOT's multi-key chunked-blob protocol (`max_key_size`), returning the offset of
/// the first chunk (which holds the leading bytes and trailing `n` little-endian `u64` extra-chunk offsets).
fn append_chunked_blob(file: &mut Vec<u8>, blob: &[u8], max_key_size: u64) -> u64 {
    let m = max_key_size as usize;
    if max_key_size == 0 || blob.len() <= m {
        let at = file.len() as u64;
        file.extend_from_slice(blob);
        return at;
    }
    let n = (blob.len() - m).div_ceil(m - 8);
    let first_data = m - 8 * n;
    let mut offsets = Vec::with_capacity(n);
    let mut pos = first_data;
    while pos < blob.len() {
        let end = (pos + m).min(blob.len());
        offsets.push(file.len() as u64);
        file.extend_from_slice(&blob[pos..end]);
        // Put a small gap between chunks so they are non-contiguous, exercising multi-span reads.
        file.extend_from_slice(&[0xEE; 17]);
        pos = end;
    }
    assert_eq!(offsets.len(), n);
    let first_at = file.len() as u64;
    file.extend_from_slice(&blob[..first_data]);
    for off in offsets {
        file.extend_from_slice(&off.to_le_bytes());
    }
    file.extend_from_slice(&[0xDD; 13]);
    first_at
}

#[test]
fn chunked_blobs_multi_chunk_envelopes_and_pages_reassemble_and_reject_hostile() {
    // 1. Direct read_blobs tests: 3 chunks, 5 chunks, and exact boundary 8 * n == m (first_data == 0).
    for (m, len) in [(64u64, 200usize), (64, 300), (64, 512), (40, 125)] {
        let payload: Vec<u8> = (0..len).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        let mut backing = vec![0xAA; 32];
        let at = append_chunked_blob(&mut backing, &payload, m);
        let src = MemorySource(backing);
        let got = read_blobs(&src, &[(at, len as u64)], m, "test blob").unwrap();
        assert_eq!(got[0], payload, "m={m}, len={len}");
    }

    // 2. Hostile chunked-blob inputs are rejected before allocating.
    let small_src = MemorySource(vec![0u8; 256]);
    // max_key_size <= 8
    assert!(matches!(
        read_blobs(&small_src, &[(0, 20)], 8, "h"),
        Err(Error::Format { .. })
    ));
    // size > source.len() (hostile 1 TiB blob)
    assert!(matches!(
        read_blobs(&small_src, &[(0, 1u64 << 40)], 1024, "h"),
        Err(Error::Format { .. })
    ));
    // 8 * n > max_key_size (for m=16, max capacity is 16 + 2*(16-8) = 32; 33 requires n=3, 8*3=24 > 16)
    assert!(matches!(
        read_blobs(&small_src, &[(0, 33)], 16, "h"),
        Err(Error::Format { .. })
    ));
    // Extra chunk offset pointing past EOF
    let mut bad = vec![0u8; 64];
    bad[56..64].copy_from_slice(&9999u64.to_le_bytes());
    assert!(matches!(
        read_blobs(&MemorySource(bad), &[(0, 80)], 64, "h"),
        Err(Error::Format { .. })
    ));

    // 3. Full RNTuple with chunked header, chunked footer, chunked page list, AND 4-chunk checksummed page!
    let max_key_size = 64u64;
    let mut w = Writer::default();
    w.u64(0)
        .string("chunked_all")
        .string("chunked header/footer/pagelist/page")
        .string("unit");
    w.list(1, |w| {
        w.record(|w| {
            w.u32(0).u32(0).u32(0).u16(0).u16(0);
            w.string("vals").string("float").string("").string("");
        });
    });
    w.list(1, |w| {
        w.record(|w| {
            w.u16(REAL32).u16(32).u32(0).u16(0).u16(0);
        });
    });
    w.list(0, |_| {}).list(0, |_| {});
    let header_env = w.envelope(HEADER);
    assert!(
        header_env.len() > max_key_size as usize * 2,
        "header spans 3+ chunks"
    );
    let header_csum = u64::from_le_bytes(header_env[header_env.len() - 8..].try_into().unwrap());

    let expected: Vec<f32> = (0..60).map(|i| i as f32 * 1.25 - 10.0).collect();
    let mut page_body: Vec<u8> = expected.iter().flat_map(|v| v.to_le_bytes()).collect();
    let page_csum = xxh3(&page_body);
    let body_size = page_body.len() as u64;
    page_body.extend_from_slice(&page_csum.to_le_bytes());
    assert!(
        page_body.len() > max_key_size as usize * 3,
        "page spans 4+ chunks"
    );

    let mut backing = Vec::new();
    let seek_header = append_chunked_blob(&mut backing, &header_env, max_key_size);
    let page_off = append_chunked_blob(&mut backing, &page_body, max_key_size);

    let mut w = Writer::default();
    w.u64(header_csum);
    w.list(1, |w| {
        w.record(|w| {
            w.u64(0).u64(expected.len() as u64);
        });
    });
    w.list(1, |w| {
        w.list(1, |w| {
            w.list(1, |w| {
                // Negative elements signals page checksum present!
                w.u32((-(expected.len() as i32)) as u32)
                    .u32(body_size as u32)
                    .u64(page_off);
                w.u64(0).u32(0);
            });
        });
    });
    let pl_env = w.envelope(PAGE_LIST);
    assert!(
        pl_env.len() > max_key_size as usize,
        "page list spans 2+ chunks"
    );
    let pl_off = append_chunked_blob(&mut backing, &pl_env, max_key_size);

    let mut w = Writer::default();
    w.u64(0).u64(header_csum).record(|w| {
        w.list(0, |_| {})
            .list(0, |_| {})
            .list(0, |_| {})
            .list(0, |_| {});
    });
    w.list(1, |w| {
        w.record(|w| {
            w.u64(0)
                .u64(expected.len() as u64)
                .u32(1)
                .u64(pl_env.len() as u64)
                .u32(pl_env.len() as u32)
                .u64(pl_off);
        });
    });
    let footer_env = w.envelope(FOOTER);
    assert!(
        footer_env.len() > max_key_size as usize * 2,
        "footer spans 3+ chunks"
    );
    let seek_footer = append_chunked_blob(&mut backing, &footer_env, max_key_size);

    let anchor = Anchor {
        version: [1, 0, 0, 0],
        seek_header,
        nbytes_header: header_env.len() as u64,
        len_header: header_env.len() as u64,
        seek_footer,
        nbytes_footer: footer_env.len() as u64,
        len_footer: footer_env.len() as u64,
        max_key_size,
    };
    let source = MemorySource(backing.clone());
    let nt = open_with_anchor(&source, anchor, "chunked_all").unwrap();
    let FieldData::Values(v) =
        read::read_field(&source, &nt, "vals", 0, expected.len() as u64).unwrap()
    else {
        panic!("values")
    };
    let got: Vec<f32> = v
        .bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert_eq!(got, expected);

    // Corrupting a byte inside one of the extra chunks trips the reassembled page checksum!
    let mut corrupt = backing;
    corrupt[page_off as usize - 20] ^= 0x80;
    let corrupt_src = MemorySource(corrupt);
    let nt = open_with_anchor(&corrupt_src, anchor, "chunked_all").unwrap();
    assert!(matches!(
        read::read_field(&corrupt_src, &nt, "vals", 0, expected.len() as u64),
        Err(Error::Format { message, .. }) if message.contains("checksum")
    ));
}

#[test]
fn generated_rntuple_streamer_info_matches_root_638_bytes_and_parses() {
    let generated = crate::write::streamers::rntuple_streamer_info(72);
    let parsed = crate::streamer_info::parse_streamer_infos(&generated, 72).unwrap();
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].class, "ROOT::RNTuple");
    assert_eq!(parsed[0].version, 2);
    assert_eq!(parsed[0].checksum, 0x4ba2_1bf5);
    assert_eq!(parsed[0].elements.len(), 11);

    // Compare byte-for-byte with real ROOT 6.38.04's StreamerInfo in tests/vectors/rntuple_empty.root!
    let fixture_path = format!(
        "{}/tests/vectors/rntuple_empty.root",
        env!("CARGO_MANIFEST_DIR")
    );
    let file = RootFile::open(crate::source::LocalFile::open(&fixture_path).unwrap()).unwrap();
    let hdr = file.header();
    let raw = file.read(hdr.seek_info, hdr.nbytes_info as usize).unwrap();
    let key = crate::file::parse_key(&mut crate::cursor::Cursor::new(&raw, 0)).unwrap();
    let (expected_si, origin) = crate::file::object_from_raw(&key, &raw).unwrap();
    assert_eq!(origin, 72);
    assert_eq!(generated, expected_si);
}

#[test]
fn rntuple_writer_generic_rblob_sink_and_extra_type_info_parsing() {
    struct MemSink(Vec<u8>);
    impl crate::write::compress::RBlobSink for MemSink {
        fn write_rblob(
            &mut self,
            payload: &[u8],
            _uncompressed_len: usize,
        ) -> std::result::Result<u64, crate::write::WriteError> {
            let at = self.0.len() as u64;
            self.0.extend_from_slice(payload);
            Ok(at)
        }
    }

    let schema = RNTupleSchema::new()
        .field("x", FieldSpec::I32)
        .field("s", FieldSpec::String);
    let mut w = write::RNTupleWriter::new(
        MemSink(Vec::new()),
        "mem",
        schema,
        RNTupleWriteOptions::default(),
    )
    .unwrap();
    w.fill(&[EntryValue::I32(10), EntryValue::from("hi")])
        .unwrap();
    w.fill(&[EntryValue::I32(-20), EntryValue::from("world")])
        .unwrap();
    assert_eq!(w.entries(), 2);
    let (anchor_bytes, sink) = w.finish_anchor().unwrap();
    let anchor = parse_anchor(&anchor_bytes, 0).unwrap();
    let src = MemorySource(sink.0);
    let nt = open_with_anchor(&src, anchor, "mem").unwrap();
    assert_eq!(nt.entries, 2);
    let FieldData::Values(v) = read::read_field(&src, &nt, "x", 0, 2).unwrap() else {
        panic!("values")
    };
    assert_eq!(
        v.bytes,
        [10i32.to_le_bytes(), (-20i32).to_le_bytes()].concat()
    );

    // Bare TList in extra_type_info (content_id == 0) + unknown content_id ignored + empty/null content accepted.
    assert!(format::parse_extra_streamer_infos(&[], 0)
        .unwrap()
        .is_empty());
    assert!(format::parse_extra_streamer_infos(&[0, 0, 0, 0], 0)
        .unwrap()
        .is_empty());
    let bare_tlist = crate::write::streamers::rntuple_streamer_info(0);
    let parsed = format::parse_extra_streamer_infos(&bare_tlist, 0).unwrap();
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].class, "ROOT::RNTuple");
    // Malformed content rejected with Error::Format.
    assert!(matches!(
        format::parse_extra_streamer_infos(&[0x40, 0, 0, 2, 0, 99], 42),
        Err(Error::Unsupported(_) | Error::Format { .. })
    ));
}

/// C11: Deferred Real32Quant column with value range [-5.0, 5.0] reads as logical 0.0 (not -5.0)
/// before its first element, both across whole clusters and mid-cluster before a real page.
#[test]
fn deferred_real32_quant_reads_logical_zero_not_min() {
    const REAL32_QUANT: u16 = 0x1D;
    // Header: one float field `q`, deferred Real32Quant column (bits = 8, first_element = 4, range = [-5.0, 5.0]).
    let mut w = Writer::default();
    w.u64(0).string("quant_def").string("").string("hand");
    w.list(1, |w| {
        w.record(|w| {
            w.u32(0).u32(0).u32(0).u16(0).u16(0);
            w.string("q").string("float").string("").string("");
        });
    });
    w.list(1, |w| {
        w.record(|w| {
            // flags = DEFERRED (0x01) | RANGE (0x02) = 0x03
            w.u16(REAL32_QUANT).u16(8).u32(0).u16(0x03).u16(0);
            w.u64(4u64); // first_element = 4
            w.u64((-5.0f64).to_bits()).u64(5.0f64.to_bits());
        });
    });
    w.list(0, |_| {}).list(0, |_| {});
    let mut data = w.envelope(HEADER);
    let header = (0u64, data.len() as u64);
    let checksum = u64::from_le_bytes(data[data.len() - 8..].try_into().unwrap());

    // Cluster 0: 3 entries (all deferred, column unlisted).
    // Cluster 1: 3 entries (entry 3 deferred -> 0.0; entries 4..6 in one page: raw 0 => -5.0, raw 255 => +5.0).
    let page_at = data.len() as u64;
    let page_bytes = vec![0u8, 255u8];
    data.extend_from_slice(&page_bytes);

    let mut w = Writer::default();
    w.u64(checksum);
    w.list(2, |w| {
        w.record(|w| {
            w.u64(0).u64(3);
        });
        w.record(|w| {
            w.u64(3).u64(3);
        });
    });
    w.list(2, |w| {
        w.list(0, |_| {});
        w.list(1, |w| {
            w.list(1, |w| {
                w.u32(2).u32(page_bytes.len() as u32).u64(page_at);
                w.u64(4).u32(0);
            });
        });
    });
    let pl = w.envelope(PAGE_LIST);
    let pl_at = data.len() as u64;
    let pl_len = pl.len() as u64;
    data.extend_from_slice(&pl);

    let mut w = Writer::default();
    w.u64(0).u64(checksum).record(|_| {});
    w.list(1, |w| {
        w.record(|w| {
            w.u64(0)
                .u64(6)
                .u32(2)
                .u64(pl_len)
                .u32(pl_len as u32)
                .u64(pl_at);
        });
    });
    let footer = w.envelope(FOOTER);
    let footer_at = data.len() as u64;
    let footer_len = footer.len() as u64;
    data.extend_from_slice(&footer);

    let anchor = Anchor {
        version: [1, 0, 1, 0],
        seek_header: header.0,
        nbytes_header: header.1,
        len_header: header.1,
        seek_footer: footer_at,
        nbytes_footer: footer_len,
        len_footer: footer_len,
        max_key_size: 0,
    };
    let src = MemorySource(data);
    let nt = open_with_anchor(&src, anchor, "quant_def").unwrap();
    let vals = read::read_field(&src, &nt, "q", 0, 6)
        .unwrap()
        .into_values()
        .unwrap()
        .to_f32_vec()
        .unwrap();
    assert_eq!(vals, vec![0.0, 0.0, 0.0, 0.0, -5.0, 5.0]);
}

/// R1 + R1c: Cumulative MAX_ZEROS_PER_READ across read_fields, plus deferred Structure::Streamer
/// index column must not pre-allocate `Vec::with_capacity(n)` before failing on entry 0.
#[test]
fn cumulative_zeros_budget_across_read_fields_and_deferred_streamer_no_oom() {
    const INDEX64: u16 = 0x0F;
    const BYTE: u16 = 0x01;
    const STREAMER: u16 = 4;

    // 3 deferred float fields over a cluster claiming 1 << 40 entries.
    let fields = [
        F(0, 0, "a".into(), "float", 0),
        F(1, 0, "b".into(), "float", 0),
        F(2, 0, "c".into(), "float", 0),
        F(3, STREAMER, "obj".into(), "FakeClass", 0),
    ];
    let columns = [
        C(REAL32, 32, 0, 1),
        C(REAL32, 32, 1, 1),
        C(REAL32, 32, 2, 1),
        C(INDEX64, 64, 3, 1),
        C(BYTE, 8, 3, 1),
    ];
    let (src, anchor) = build(&fields, &columns, &[K(1 << 40, Vec::new())]);
    let nt = open_with_anchor(&src, anchor, "nt").unwrap();

    // Each field requests half the budget + 1 => 3 fields cumulatively exceed MAX_ZEROS_PER_READ!
    let half = MAX_ZEROS_PER_READ / 2;
    let res = read::read_fields_with_options(&src, &nt, &["a", "b", "c"], 0, half, None, 1);
    assert!(
        matches!(res, Err(Error::Unsupported(ref m)) if m.contains("ask for fewer entries per call")),
        "expected cumulative zero budget error across 3 fields, got {res:?}"
    );

    // Deferred Structure::Streamer field over 2_000_000 entries fails on entry 0 cleanly (empty slice)
    // without trying to preallocate 2_000_000 * sizeof(StreamedObject).
    let res = read::read_field(&src, &nt, "obj", 0, 2_000_000);
    assert!(
        res.is_err(),
        "deferred streamer field with empty slices must fail cleanly"
    );
}

/// R4: Overlapping envelopes, non-contiguous footer groups, read_blobs budget, and page deduplication.
#[test]
fn overlapping_envelopes_discontinuous_groups_and_page_dedup() {
    // 1. Overlapping header and footer envelopes rejected before reading.
    let (src, mut bad_anchor) = build(
        &[F(0, 0, "x".into(), "float", 0)],
        &[C(REAL32, 32, 0, 0)],
        &[K(1, vec![vec![(1, 1.0f32.to_le_bytes().to_vec())]])],
    );
    bad_anchor.seek_footer = bad_anchor.seek_header + 1;
    assert!(
        matches!(open_with_anchor(&src, bad_anchor, "nt"), Err(Error::Format { ref message, .. }) if message.contains("overlap"))
    );

    // 2. Two cluster groups pointing to the SAME page list (overlapping page-list envelopes) rejected!
    {
        let mut w = Writer::default();
        w.u64(0).string("dup_pl").string("").string("hand");
        w.list(1, |w| {
            w.record(|w| {
                w.u32(0).u32(0).u32(0).u16(0).u16(0);
                w.string("x").string("float").string("").string("");
            });
        });
        w.list(1, |w| {
            w.record(|w| {
                w.u16(REAL32).u16(32).u32(0).u16(0).u16(0);
            });
        });
        w.list(0, |_| {}).list(0, |_| {});
        let mut data = w.envelope(HEADER);
        let h_len = data.len() as u64;
        let checksum = u64::from_le_bytes(data[data.len() - 8..].try_into().unwrap());

        let page_at = data.len() as u64;
        data.extend_from_slice(&3.5f32.to_le_bytes());

        let mut w = Writer::default();
        w.u64(checksum);
        w.list(1, |w| {
            w.record(|w| {
                w.u64(0).u64(1);
            });
        });
        w.list(1, |w| {
            w.list(1, |w| {
                w.list(1, |w| {
                    w.u32(1).u32(4).u64(page_at);
                    w.u64(0).u32(0);
                });
            });
        });
        let pl = w.envelope(PAGE_LIST);
        let pl_at = data.len() as u64;
        let pl_len = pl.len() as u64;
        data.extend_from_slice(&pl);

        // Two groups with contiguous entry ranges [0..1) and [1..2), but shifted overlapping page-list locators!
        let mut w = Writer::default();
        w.u64(0).u64(checksum).record(|_| {});
        w.list(2, |w| {
            w.record(|w| {
                w.u64(0)
                    .u64(1)
                    .u32(1)
                    .u64(pl_len)
                    .u32(pl_len as u32)
                    .u64(pl_at);
            });
            w.record(|w| {
                w.u64(1)
                    .u64(1)
                    .u32(1)
                    .u64(pl_len)
                    .u32((pl_len - 1) as u32)
                    .u64(pl_at + 1);
            });
        });
        let footer = w.envelope(FOOTER);
        let f_at = data.len() as u64;
        let f_len = footer.len() as u64;
        data.extend_from_slice(&footer);

        let anchor = Anchor {
            version: [1, 0, 1, 0],
            seek_header: 0,
            nbytes_header: h_len,
            len_header: h_len,
            seek_footer: f_at,
            nbytes_footer: f_len,
            len_footer: f_len,
            max_key_size: 0,
        };
        let counting = crate::source::Counting::new(MemorySource(data));
        let err = open_with_anchor(&counting, anchor, "dup_pl").unwrap_err();
        assert!(
            matches!(err, Error::Format { ref message, .. } if message.contains("overlap")),
            "got {err:?}"
        );
        // Page lists must NOT have been read at all (only the 1 coalesced header+footer read).
        assert_eq!(counting.stats().requests, 1);
    }

    // 3. Discontinuous footer.groups rejected BEFORE reading any page list!
    {
        let mut w = Writer::default();
        w.u64(0).string("gap_grp").string("").string("hand");
        w.list(0, |_| {})
            .list(0, |_| {})
            .list(0, |_| {})
            .list(0, |_| {});
        let mut data = w.envelope(HEADER);
        let h_len = data.len() as u64;
        let checksum = u64::from_le_bytes(data[data.len() - 8..].try_into().unwrap());
        let fake_pl0 = data.len() as u64;
        data.extend_from_slice(&[0u8; 32]);
        let fake_pl1 = data.len() as u64;
        data.extend_from_slice(&[0u8; 32]);
        let mut w = Writer::default();
        w.u64(0).u64(checksum).record(|_| {});
        w.list(2, |w| {
            w.record(|w| {
                w.u64(0).u64(5).u32(1).u64(32).u32(32).u64(fake_pl0);
            });
            // Gap: starts at entry 10 instead of 5!
            w.record(|w| {
                w.u64(10).u64(5).u32(1).u64(32).u32(32).u64(fake_pl1);
            });
        });
        let footer = w.envelope(FOOTER);
        let f_at = data.len() as u64;
        let f_len = footer.len() as u64;
        data.extend_from_slice(&footer);
        let anchor = Anchor {
            version: [1, 0, 1, 0],
            seek_header: 0,
            nbytes_header: h_len,
            len_header: h_len,
            seek_footer: f_at,
            nbytes_footer: f_len,
            len_footer: f_len,
            max_key_size: 0,
        };
        let counting = crate::source::Counting::new(MemorySource(data));
        let err = open_with_anchor(&counting, anchor, "gap_grp").unwrap_err();
        assert!(
            matches!(err, Error::Format { ref message, .. } if message.contains("expected 5")),
            "got {err:?}"
        );
        assert_eq!(
            counting.stats().requests,
            1,
            "discontinuous groups must fail before fetching page lists"
        );
    }

    // 4. read_blobs rejects overlapping span budget amplification (> 2 * file_size).
    let tiny = MemorySource(vec![0u8; 1024]);
    let many_shifted: Vec<(u64, u64)> = (0..10u64).map(|i| (i, 500)).collect();
    assert!(
        matches!(read_blobs(&tiny, &many_shifted, 0, "bomb"), Err(Error::Format { ref message, .. }) if message.contains("budget"))
    );

    // 5. Reader::fetch deduplicates identical page locators across clusters.
    {
        let mut w = Writer::default();
        w.u64(0).string("dedup").string("").string("hand");
        w.list(1, |w| {
            w.record(|w| {
                w.u32(0).u32(0).u32(0).u16(0).u16(0);
                w.string("x").string("float").string("").string("");
            });
        });
        w.list(1, |w| {
            w.record(|w| {
                w.u16(REAL32).u16(32).u32(0).u16(0).u16(0);
            });
        });
        w.list(0, |_| {}).list(0, |_| {});
        let mut data = w.envelope(HEADER);
        let h_len = data.len() as u64;
        let checksum = u64::from_le_bytes(data[data.len() - 8..].try_into().unwrap());
        let page_at = data.len() as u64;
        let page_bytes: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        data.extend_from_slice(&page_bytes);

        // 5 clusters all referencing the exact same page locator!
        let mut w = Writer::default();
        w.u64(checksum);
        w.list(5, |w| {
            for i in 0..5u64 {
                w.record(|w| {
                    w.u64(i * 2).u64(2);
                });
            }
        });
        w.list(5, |w| {
            for i in 0..5u64 {
                w.list(1, |w| {
                    w.list(1, |w| {
                        w.u32(2).u32(page_bytes.len() as u32).u64(page_at);
                        w.u64(i * 2).u32(0);
                    });
                });
            }
        });
        let pl = w.envelope(PAGE_LIST);
        let pl_at = data.len() as u64;
        let pl_len = pl.len() as u64;
        data.extend_from_slice(&pl);

        let mut w = Writer::default();
        w.u64(0).u64(checksum).record(|_| {});
        w.list(1, |w| {
            w.record(|w| {
                w.u64(0)
                    .u64(10)
                    .u32(5)
                    .u64(pl_len)
                    .u32(pl_len as u32)
                    .u64(pl_at);
            });
        });
        let footer = w.envelope(FOOTER);
        let f_at = data.len() as u64;
        let f_len = footer.len() as u64;
        data.extend_from_slice(&footer);
        let anchor = Anchor {
            version: [1, 0, 1, 0],
            seek_header: 0,
            nbytes_header: h_len,
            len_header: h_len,
            seek_footer: f_at,
            nbytes_footer: f_len,
            len_footer: f_len,
            max_key_size: 0,
        };
        let counting = crate::source::Counting::new(MemorySource(data));
        let nt = open_with_anchor(&counting, anchor, "dedup").unwrap();
        let before = counting.stats().bytes;
        let vals = read::read_field(&counting, &nt, "x", 0, 10)
            .unwrap()
            .into_values()
            .unwrap()
            .to_f32_vec()
            .unwrap();
        let bytes_read = counting.stats().bytes - before;
        assert_eq!(vals, vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
        assert_eq!(
            bytes_read,
            page_bytes.len() as u64,
            "shared page locator should be fetched once"
        );
    }
}

/// R10 + R10b: 65,537 columns on one field returns Error::Format (no u16 overflow panic in debug),
/// and interleaved representations assign per-representation indices and keep Field::columns sorted.
#[test]
fn column_index_u16_overflow_and_interleaved_representations() {
    // 1. 65,537 columns on field 0 in representation 0: must return Error::Format, never overflow u16!
    {
        let fields = [F(0, 0, "x".into(), "float", 0)];
        let columns: Vec<C> = (0..65_537).map(|_| C(REAL32, 32, 0, 0)).collect();
        let (src, anchor) = build(&fields, &columns, &[]);
        let err = open_with_anchor(&src, anchor, "overflow").unwrap_err();
        assert!(
            matches!(err, Error::Format { ref message, .. } if message.contains("more than 65536")),
            "got {err:?}"
        );
    }

    // 2. Interleaved representations on a string field:
    // col 0: rep 0 (Index64), col 1: rep 1 (Index32), col 2: rep 0 (Char), col 3: rep 1 (Char).
    {
        const INDEX32: u16 = 0x0E;
        const INDEX64: u16 = 0x0F;
        const CHAR: u16 = 0x02;
        let mut w = Writer::default();
        w.u64(0).string("interleaved").string("").string("hand");
        w.list(1, |w| {
            w.record(|w| {
                w.u32(0).u32(0).u32(0).u16(0).u16(0);
                w.string("s").string("std::string").string("").string("");
            });
        });
        w.list(4, |w| {
            w.record(|w| {
                w.u16(INDEX64).u16(64).u32(0).u16(0).u16(0);
            });
            w.record(|w| {
                w.u16(INDEX32).u16(32).u32(0).u16(0).u16(1);
            });
            w.record(|w| {
                w.u16(CHAR).u16(8).u32(0).u16(0).u16(0);
            });
            w.record(|w| {
                w.u16(CHAR).u16(8).u32(0).u16(0).u16(1);
            });
        });
        w.list(0, |_| {}).list(0, |_| {});
        let mut data = w.envelope(HEADER);
        let h_len = data.len() as u64;
        let checksum = u64::from_le_bytes(data[data.len() - 8..].try_into().unwrap());

        // Cluster 0 uses rep 0 ("hi"), Cluster 1 uses rep 1 ("ok!").
        let idx0_at = data.len() as u64;
        data.extend_from_slice(&2u64.to_le_bytes());
        let chr0_at = data.len() as u64;
        data.extend_from_slice(b"hi");
        let idx1_at = data.len() as u64;
        data.extend_from_slice(&3u32.to_le_bytes());
        let chr1_at = data.len() as u64;
        data.extend_from_slice(b"ok!");

        let mut w = Writer::default();
        w.u64(checksum);
        w.list(2, |w| {
            w.record(|w| {
                w.u64(0).u64(1);
            });
            w.record(|w| {
                w.u64(1).u64(1);
            });
        });
        w.list(2, |w| {
            // Cluster 0: col 0 & 2 active, col 1 & 3 suppressed (first_element = -1).
            w.list(4, |w| {
                w.list(1, |w| {
                    w.u32(1).u32(8).u64(idx0_at).u64(0).u32(0);
                });
                w.list(0, |w| {
                    w.u64((-1i64) as u64);
                });
                w.list(1, |w| {
                    w.u32(2).u32(2).u64(chr0_at).u64(0).u32(0);
                });
                w.list(0, |w| {
                    w.u64((-1i64) as u64);
                });
            });
            // Cluster 1: col 0 & 2 suppressed, col 1 & 3 active.
            w.list(4, |w| {
                w.list(0, |w| {
                    w.u64((-1i64) as u64);
                });
                w.list(1, |w| {
                    w.u32(1).u32(4).u64(idx1_at).u64(0).u32(0);
                });
                w.list(0, |w| {
                    w.u64((-1i64) as u64);
                });
                w.list(1, |w| {
                    w.u32(3).u32(3).u64(chr1_at).u64(0).u32(0);
                });
            });
        });
        let pl = w.envelope(PAGE_LIST);
        let pl_at = data.len() as u64;
        let pl_len = pl.len() as u64;
        data.extend_from_slice(&pl);

        let mut w = Writer::default();
        w.u64(0).u64(checksum).record(|_| {});
        w.list(1, |w| {
            w.record(|w| {
                w.u64(0)
                    .u64(2)
                    .u32(2)
                    .u64(pl_len)
                    .u32(pl_len as u32)
                    .u64(pl_at);
            });
        });
        let footer = w.envelope(FOOTER);
        let f_at = data.len() as u64;
        let f_len = footer.len() as u64;
        data.extend_from_slice(&footer);
        let anchor = Anchor {
            version: [1, 0, 1, 0],
            seek_header: 0,
            nbytes_header: h_len,
            len_header: h_len,
            seek_footer: f_at,
            nbytes_footer: f_len,
            len_footer: f_len,
            max_key_size: 0,
        };
        let src = MemorySource(data);
        let nt = open_with_anchor(&src, anchor, "interleaved").unwrap();
        let f = nt.field("s").unwrap();
        // Field::columns ordered by representation (0, 0, 1, 1), then index (0, 1, 0, 1).
        assert_eq!(f.columns, vec![0, 2, 1, 3]);
        assert_eq!(
            nt.columns
                .iter()
                .map(|c| (c.representation, c.index))
                .collect::<Vec<_>>(),
            vec![(0, 0), (1, 0), (0, 1), (1, 1)]
        );
        let FieldData::Strings { offsets, bytes } = read::read_field(&src, &nt, "s", 0, 2).unwrap()
        else {
            panic!("expected Strings");
        };
        let got: Vec<&str> = offsets
            .windows(2)
            .map(|w| std::str::from_utf8(&bytes[w[0] as usize..w[1] as usize]).unwrap())
            .collect();
        assert_eq!(got, vec!["hi", "ok!"]);
    }
}

/// R13: Writer poisons itself on any error during mutation (e.g. RBlobSink I/O error),
/// refusing all subsequent fill / fill_batch / commit_cluster / commit_cluster_group / finish_anchor calls.
#[test]
fn rntuple_writer_poisons_after_mutation_error() {
    struct FailAfterSink {
        remaining: usize,
        buf: Vec<u8>,
    }
    impl crate::write::compress::RBlobSink for FailAfterSink {
        fn write_rblob(
            &mut self,
            payload: &[u8],
            _uncompressed_len: usize,
        ) -> std::result::Result<u64, crate::write::WriteError> {
            if self.remaining == 0 {
                return Err(crate::write::WriteError::Io(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "simulated disk failure",
                )));
            }
            self.remaining -= 1;
            let at = self.buf.len() as u64;
            self.buf.extend_from_slice(payload);
            Ok(at)
        }
    }

    // remaining = 1 allows writing the header envelope, then fails on the first page flush!
    let schema = RNTupleSchema::new().field("x", FieldSpec::I32);
    let opts = RNTupleWriteOptions::default().with_page_size(4); // 1 i32 per page => flushes immediately in fill()
    let mut w = write::RNTupleWriter::new(
        FailAfterSink {
            remaining: 1,
            buf: Vec::new(),
        },
        "poison",
        schema,
        opts,
    )
    .unwrap();
    let err = w.fill(&[EntryValue::I32(1)]).unwrap_err();
    assert!(
        matches!(err, crate::write::WriteError::Io(_)),
        "expected simulated Io error, got {err:?}"
    );
    // Subsequent operations must ALL return WriteError::Invalid("...poisoned...").
    assert!(
        matches!(w.fill(&[EntryValue::I32(2)]), Err(crate::write::WriteError::Invalid(ref m)) if m.contains("poisoned"))
    );
    assert!(
        matches!(w.commit_cluster(), Err(crate::write::WriteError::Invalid(ref m)) if m.contains("poisoned"))
    );
    assert!(
        matches!(w.commit_cluster_group(), Err(crate::write::WriteError::Invalid(ref m)) if m.contains("poisoned"))
    );
    assert!(
        matches!(w.finish_anchor(), Err(crate::write::WriteError::Invalid(ref m)) if m.contains("poisoned"))
    );
}

/// R14: Corrupt extra_type_info streamer list does not abort open or break numeric reads,
/// surfaces on a Streamed field whose class is missing, and file-level StreamerTable fallback
/// reuses RootFile's cached StreamerTable across repeated reads without re-reading disk.
#[test]
fn r14_corrupt_extra_streamer_info_deferred_and_file_table_cached() {
    const INDEX64: u16 = 0x0F;
    const BYTE: u16 = 0x01;
    const STREAMER: u16 = 4;

    // 1. RNTuple with corrupt extra_type_info (content_id = 0) + numeric field `n` + Streamed field `obj`.
    {
        let mut w = Writer::default();
        w.u64(0).string("corrupt_si").string("").string("hand");
        w.list(2, |w| {
            w.record(|w| {
                w.u32(0).u32(0).u32(0).u16(0).u16(0);
                w.string("n").string("std::int32_t").string("").string("");
            });
            w.record(|w| {
                w.u32(0).u32(0).u32(1).u16(STREAMER).u16(0);
                w.string("obj")
                    .string("MissingCustomClass")
                    .string("")
                    .string("");
            });
        });
        w.list(3, |w| {
            w.record(|w| {
                w.u16(0x07).u16(32).u32(0).u16(0).u16(0);
            }); // Int32
            w.record(|w| {
                w.u16(INDEX64).u16(64).u32(1).u16(0).u16(0);
            });
            w.record(|w| {
                w.u16(BYTE).u16(8).u32(1).u16(0).u16(0);
            });
        });
        w.list(0, |_| {});
        // Extra type info list with content_id = 0 (EXTRA_STREAMER_INFO_LIST) and malformed bytes!
        w.list(1, |w| {
            w.record(|w| {
                w.u32(EXTRA_STREAMER_INFO_LIST).u32(0).string("");
                let bad = [0x40u8, 0, 0, 2, 0, 99];
                w.u32(bad.len() as u32).bytes(&bad);
            });
        });
        let mut data = w.envelope(HEADER);
        let h_len = data.len() as u64;
        let checksum = u64::from_le_bytes(data[data.len() - 8..].try_into().unwrap());

        let n_at = data.len() as u64;
        data.extend_from_slice(&42i32.to_le_bytes());
        let idx_at = data.len() as u64;
        data.extend_from_slice(&6u64.to_le_bytes());
        let obj_at = data.len() as u64;
        data.extend_from_slice(&[0x40, 0, 0, 2, 0, 1]);

        let mut w = Writer::default();
        w.u64(checksum);
        w.list(1, |w| {
            w.record(|w| {
                w.u64(0).u64(1);
            });
        });
        w.list(1, |w| {
            w.list(3, |w| {
                w.list(1, |w| {
                    w.u32(1).u32(4).u64(n_at).u64(0).u32(0);
                });
                w.list(1, |w| {
                    w.u32(1).u32(8).u64(idx_at).u64(0).u32(0);
                });
                w.list(1, |w| {
                    w.u32(6).u32(6).u64(obj_at).u64(0).u32(0);
                });
            });
        });
        let pl = w.envelope(PAGE_LIST);
        let pl_at = data.len() as u64;
        let pl_len = pl.len() as u64;
        data.extend_from_slice(&pl);

        let mut w = Writer::default();
        w.u64(0).u64(checksum).record(|_| {});
        w.list(1, |w| {
            w.record(|w| {
                w.u64(0)
                    .u64(1)
                    .u32(1)
                    .u64(pl_len)
                    .u32(pl_len as u32)
                    .u64(pl_at);
            });
        });
        let footer = w.envelope(FOOTER);
        let f_at = data.len() as u64;
        let f_len = footer.len() as u64;
        data.extend_from_slice(&footer);
        let anchor = Anchor {
            version: [1, 0, 1, 0],
            seek_header: 0,
            nbytes_header: h_len,
            len_header: h_len,
            seek_footer: f_at,
            nbytes_footer: f_len,
            len_footer: f_len,
            max_key_size: 0,
        };
        let src = MemorySource(data);
        // Open MUST succeed despite corrupt extra_type_info!
        let nt = open_with_anchor(&src, anchor, "corrupt_si").unwrap();
        assert!(nt.extra_streamer_info_error.is_some());
        // Numeric field `n` reads completely cleanly!
        assert_eq!(
            read::read_field(&src, &nt, "n", 0, 1)
                .unwrap()
                .into_values()
                .unwrap()
                .to_i32_vec()
                .unwrap(),
            vec![42]
        );
        // Streamed field `obj` surfaces the deferred extra_streamer_info_error!
        let err = read::read_field(&src, &nt, "obj", 0, 1).unwrap_err();
        assert!(
            matches!(err, Error::Format { ref message, .. } if message.contains("TList version 99")),
            "got {err:?}"
        );
    }

    // 2. File-level StreamerTable fallback reuses RootFile's cached StreamerTable across calls!
    {
        let fixture_path = format!(
            "{}/tests/vectors/rntuple_streamer.root",
            env!("CARGO_MANIFEST_DIR")
        );
        let file = RootFile::open(crate::source::LocalFile::open(&fixture_path).unwrap()).unwrap();
        let mut nt = file.rntuple_at("streamer").unwrap();
        // Force fallback to the file's StreamerInfo by clearing nt.streamer_infos (if the file itself holds Streamed,
        // or even if it doesn't, verify streamer_table is fetched from disk at most once across 20 calls!).
        nt.streamer_infos.clear();
        let _ = file.read_field(&nt, "obj", 0, 1);
        // Populate cache if not already populated; measure reads across 10 subsequent fallback calls vs page reads.
        let before = file.stats().requests;
        for _ in 0..5 {
            let _ = file.read_field(&nt, "obj", 0, 1);
        }
        let after = file.stats().requests;
        // Each read_field reads at most 2 page ranges (index + byte); if StreamerInfo were re-read every call it'd add +5 reads.
        // Verify streamer_table() itself makes 0 additional disk reads now!
        let before_st = file.stats().requests;
        let _ = file.streamer_table().unwrap();
        assert_eq!(
            file.stats().requests,
            before_st,
            "streamer_table should already be cached by fallback"
        );
        assert!(
            after - before <= 10,
            "expected <= 10 page reads across 5 calls, got {}",
            after - before
        );
    }
}

/// F8-rntuple: reading one alternative of a `std::variant` by sub-path (`v._0`) ignores
/// unsupported sibling alternatives (`v._1` with an unknown column type) and never fetches them.
#[test]
fn variant_subpath_ignores_unsupported_sibling_alternative() {
    const VARIANT: u16 = 3;
    const SWITCH: u16 = 0x10;
    const UNKNOWN_COL: u16 = 0x7F;

    // Field 0: Variant "v" (switch col 0)
    // Field 1: "_0" float (Real32 col 1)
    // Field 2: "_1" UnsupportedType (Unknown(0x7F) col 2)
    let fields = [
        F(0, VARIANT, "v".into(), "std::variant<float,CustomBad>", 0),
        F(0, 0, "_0".into(), "float", 0),
        F(0, 0, "_1".into(), "CustomBad", 0),
    ];
    let columns = [
        C(SWITCH, 96, 0, 0),
        C(REAL32, 32, 1, 0),
        C(UNKNOWN_COL, 32, 2, 0),
    ];
    // 4 entries: tags [1, 2, 1, 0] -> _0 holds items 0..2 ([10.5, 20.5]), _1 holds item 0..1.
    let mut sw_bytes = Vec::new();
    for &(idx, tag) in &[(0u64, 1u32), (0, 2), (1, 1), (0, 0)] {
        sw_bytes.extend_from_slice(&idx.to_le_bytes());
        sw_bytes.extend_from_slice(&tag.to_le_bytes());
    }
    let f_bytes: Vec<u8> = [10.5f32, 20.5]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bad_bytes = vec![0xDE, 0xAD, 0xBE, 0xEF];
    let (src, anchor) = build(
        &fields,
        &columns,
        &[K(
            4,
            vec![
                vec![(4, sw_bytes)],
                vec![(2, f_bytes)],
                vec![(1, bad_bytes)],
            ],
        )],
    );
    let counting = crate::source::Counting::new(src);
    let nt = open_with_anchor(&counting, anchor, "nt").unwrap();

    // Whole variant fails because _1 uses an unknown column type.
    assert!(matches!(
        read::read_field(&counting, &nt, "v", 0, 4),
        Err(Error::Unsupported(_))
    ));

    // Sub-path `v._0` succeeds and never touches `_1`'s page!
    let before = counting.stats().bytes;
    let FieldData::Optional { valid, items } =
        read::read_field(&counting, &nt, "v._0", 0, 4).unwrap()
    else {
        panic!("expected Optional for v._0");
    };
    let read_bytes = counting.stats().bytes - before;
    assert_eq!(valid, vec![true, false, true, false]);
    assert_eq!(
        items.into_values().unwrap().to_f32_vec().unwrap(),
        vec![10.5, 20.5]
    );
    // Switch page (48 B) + float page (8 B) = 56 B; _1's 4 bytes were NOT read (even if coalesced,
    // check exact range count or exact bytes if non-adjacent; here switch(48) + float(8) = 56).
    assert_eq!(
        read_bytes,
        48 + 8,
        "v._0 should only read switch + _0 pages"
    );
}

/// F12: RNTupleWriter::append_sealed_cluster validates inputs atomically and works on generic RBlobSink.
#[test]
fn rntuple_writer_append_sealed_cluster_generic_sink_and_validation() {
    struct MemSink(Vec<u8>);
    impl crate::write::compress::RBlobSink for MemSink {
        fn write_rblob(
            &mut self,
            payload: &[u8],
            _uncompressed_len: usize,
        ) -> std::result::Result<u64, crate::write::WriteError> {
            let at = self.0.len() as u64;
            self.0.extend_from_slice(payload);
            Ok(at)
        }
    }

    let schema =
        RNTupleSchema::new().field("x", FieldSpec::I32.with_encoding(ColumnEncoding::Plain));
    let mut w = write::RNTupleWriter::new(
        MemSink(Vec::new()),
        "sealed",
        schema,
        RNTupleWriteOptions::default(),
    )
    .unwrap();
    w.fill(&[EntryValue::I32(1)]).unwrap();

    // Atomic validation rejections leave writer unpoisoned:
    // wrong column count
    assert!(w.append_sealed_cluster(1, &[]).is_err());
    // 0 entries with non-empty pages
    let raw_page: Vec<u8> = [2i32, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
    let bad_zero = [SealedColumn {
        compression: 0,
        pages: vec![SealedPage {
            elements: 2,
            checksum: false,
            payload: raw_page.clone(),
            uncompressed_len: 8,
        }],
    }];
    assert!(w.append_sealed_cluster(0, &bad_zero).is_err());
    // 0-element page
    let bad_el = [SealedColumn {
        compression: 0,
        pages: vec![SealedPage {
            elements: 0,
            checksum: false,
            payload: vec![],
            uncompressed_len: 0,
        }],
    }];
    assert!(w.append_sealed_cluster(1, &bad_el).is_err());
    // checksum=true with < 8 bytes payload
    let bad_ck = [SealedColumn {
        compression: 0,
        pages: vec![SealedPage {
            elements: 1,
            checksum: true,
            payload: vec![1, 2, 3],
            uncompressed_len: 4,
        }],
    }];
    assert!(w.append_sealed_cluster(1, &bad_ck).is_err());

    // Valid sealed cluster with checksummed page succeeds right after the buffered entry 1!
    let mut payload = raw_page.clone();
    payload.extend_from_slice(&xxh3(&raw_page).to_le_bytes());
    let good = [SealedColumn {
        compression: 0,
        pages: vec![SealedPage {
            elements: 2,
            checksum: true,
            payload,
            uncompressed_len: raw_page.len(),
        }],
    }];
    w.append_sealed_cluster(2, &good).unwrap();
    // Follow up with another normal fill!
    w.fill(&[EntryValue::I32(4)]).unwrap();
    assert_eq!(w.entries(), 4);

    let (anchor_bytes, sink) = w.finish_anchor().unwrap();
    let anchor = parse_anchor(&anchor_bytes, 0).unwrap();
    let src = MemorySource(sink.0);
    let nt = open_with_anchor(&src, anchor, "sealed").unwrap();
    assert_eq!((nt.entries, nt.clusters.len()), (4, 3));
    assert_eq!(
        read::read_field(&src, &nt, "x", 0, 4)
            .unwrap()
            .into_values()
            .unwrap()
            .to_i32_vec()
            .unwrap(),
        vec![1, 2, 3, 4]
    );
}
