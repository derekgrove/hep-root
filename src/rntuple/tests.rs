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
                w.u32(0).u32(0).u32(*parent).u16(*structure).u16((*repetitions > 0) as u16);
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
                w.u16(*kind).u16(*bits).u32(*field).u16((*first != 0) as u16).u16(0);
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
        locators.push(listed.iter().map(|pages| pages.iter().map(|(n, bytes)| {
            let at = data.len() as u64;
            data.extend(bytes);
            (*n, bytes.len() as u32, at)
        }).collect::<Vec<_>>()).collect::<Vec<_>>());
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
            w.u64(0).u64(first).u32(clusters.len() as u32).u64(page_list.1).u32(page_list.1 as u32).u64(page_list.0);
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
    let mut fields: Vec<F> = (0..depth - 1).map(|i| F(i.saturating_sub(1) as u32, RECORD, format!("r{i}"), "", 0)).collect();
    fields.push(F((depth as u32).saturating_sub(2), 0, "x".into(), "float", 0));
    build(&fields, &[C(REAL32, 32, depth as u32 - 1, 0)], &[K(1, vec![vec![(1, 2.5f32.to_le_bytes().to_vec())]])])
}

/// The leaf at the bottom of a chain, read through its top-level field.
fn read_chain(depth: usize) -> Result<f32> {
    let (source, anchor) = chain(depth);
    let nt = open_with_anchor(&source, anchor, "nt")?;
    let mut data = read::read_field(&source, &nt, &nt.fields[0].name, 0, 1)?;
    while let FieldData::Record { mut fields, .. } = data {
        data = fields.pop().unwrap().1;
    }
    let FieldData::Values(v) = data else { panic!("a leaf") };
    Ok(f32::from_le_bytes(v.bytes[..].try_into().unwrap()))
}

/// On a thread of 2 MiB, the stack a spawned thread has unless asked otherwise.
fn on_small_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new().stack_size(2 << 20).spawn(f).unwrap().join().unwrap()
}

#[test]
fn field_trees_read_to_the_depth_bound_and_deeper_ones_are_refused() {
    assert_eq!(on_small_stack(|| read_chain(3).unwrap()), 2.5);
    assert_eq!(on_small_stack(|| read_chain(MAX_FIELD_DEPTH).unwrap()), 2.5);
    let deeper = on_small_stack(|| read_chain(MAX_FIELD_DEPTH + 1));
    assert!(matches!(&deeper, Err(Error::Unsupported(m)) if m.contains("deeper than")), "{deeper:?}");
    assert!(on_small_stack(|| read_chain(4 * MAX_FIELD_DEPTH)).is_err());
}

/// How deep a chain reads, for measuring the stack a level takes: `RNTUPLE_DEPTH=<n> cargo test depth_probe --
/// --ignored` reads a chain of `n` levels (with `MAX_FIELD_DEPTH` raised above it) on a 2 MiB thread; the process
/// aborts when the stack runs out.
#[test]
#[ignore]
fn depth_probe() {
    let depth: usize = std::env::var("RNTUPLE_DEPTH").map_or(MAX_FIELD_DEPTH, |d| d.parse().unwrap());
    assert_eq!(on_small_stack(move || read_chain(depth).unwrap()), 2.5);
}

/// The heap bytes the clusters hold: the vectors of clusters, column ranges, pages and page starts.
fn cluster_bytes(nt: &RNTuple) -> usize {
    use std::mem::size_of;
    nt.clusters.capacity() * size_of::<Cluster>()
        + nt.clusters.iter().map(|c| {
            c.columns.capacity() * size_of::<ColumnRange>()
                + c.columns.iter().map(|r| r.pages.capacity() * size_of::<Page>() + r.starts.capacity() * 8).sum::<usize>()
        }).sum::<usize>()
}

#[test]
fn clusters_take_memory_by_their_page_lists_not_by_columns_times_clusters() {
    // 50 000 float columns added after the last cluster was written, over 40 000 clusters of one entry that list
    // none of them, then one cluster listing the first two: one with a page, one with none.
    let (n_columns, n_clusters) = (50_000u32, 40_000usize);
    let fields: Vec<F> = (0..n_columns).map(|i| F(i, 0, format!("c{i}"), "float", 0)).collect();
    let columns: Vec<C> = (0..n_columns).map(|i| C(REAL32, 32, i, n_clusters as i64)).collect();
    let mut clusters: Vec<K> = (0..n_clusters).map(|_| K(1, Vec::new())).collect();
    clusters.push(K(2, vec![vec![(1, 4.0f32.to_le_bytes().to_vec())], Vec::new()]));
    let (source, anchor) = build(&fields, &columns, &clusters);
    let nt = open_with_anchor(&source, anchor, "nt").unwrap();
    assert_eq!((nt.clusters.len(), nt.columns.len(), nt.entries), (n_clusters + 1, n_columns as usize, n_clusters as u64 + 2));
    let bytes = cluster_bytes(&nt);
    eprintln!("{n_columns} columns, {} clusters, a file of {} bytes: the clusters hold {bytes} bytes of heap", n_clusters + 1, source.0.len());
    assert!(bytes < source.0.len(), "{bytes} bytes for the clusters of a file of {}", source.0.len());
    // The columns a cluster does not list answer as the deferred columns they are: zeros, then their pages.
    let last = nt.clusters.last().unwrap();
    assert_eq!((last.pages(0).len(), last.pages(1).len(), last.pages(7).len(), last.compression(7)), (1, 0, 0, 0));
    let read = |name: &str| read::read_field(&source, &nt, name, n_clusters as u64 - 2, nt.entries).unwrap().into_values().unwrap().bytes;
    let floats = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    assert_eq!(read("c0"), floats(&[0.0, 0.0, 0.0, 4.0]));
    assert_eq!(read("c1"), floats(&[0.0; 4]));
    assert_eq!(read("c49999"), floats(&[0.0; 4]));
}

#[test]
fn zeros_without_pages_are_bounded_per_call() {
    // A float and an array of 1024 floats, both added while writing after the first entry, in a cluster that claims
    // 2^40 entries and lists neither: every element is a zero no page holds.
    let fields = [F(0, 0, "x".into(), "float", 0), F(1, 0, "a".into(), "std::array<float,1024>", 1024), F(1, 0, "_0".into(), "float", 0)];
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
    let FieldData::Array { size: 1024, items } = read::read_field(&source, &nt, "a", 5, 15).unwrap() else { panic!("an array") };
    assert_eq!(items.into_values().unwrap().bytes, vec![0; 10 * 1024 * 4]);
}
