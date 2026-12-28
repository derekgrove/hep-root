//! Hostile `TTree` tests: verifies that corrupted tree records, cyclic base hierarchies, and
//! lying baskets return errors or bounded values without panicking, hanging, or over-allocating.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use hep_root::columns::{inventory_with_streamers, Shape};
use hep_root::source::MemorySource;
use hep_root::streamer_info::{types, ElementKind, StreamerElement, StreamerInfo};
use hep_root::tree::Basket;
use hep_root::write::{Column, Compression, Directory, Options, Tree as WriteTree};
use hep_root::{Branch, Error, RootFile, Tree, TreeChain};

thread_local! {
    /// Tracks the largest single allocation made by the current thread.
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

struct Watching;

unsafe impl GlobalAlloc for Watching {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        LARGEST.set(LARGEST.get().max(layout.size()));
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        System.dealloc(at, layout)
    }

    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        LARGEST.set(LARGEST.get().max(size));
        System.realloc(at, layout, size)
    }
}

#[global_allocator]
static WATCHING: Watching = Watching;

type File = RootFile<MemorySource>;

/// Build a test tree of `rows` entries with counter, counted-array, scalar, vector, and string branches.
fn tree(rows: usize) -> (File, Tree) {
    let counts: Vec<i32> = (0..rows as i32).map(|row| row % 3).collect();
    let items: Vec<Vec<f32>> = counts.iter().map(|&n| vec![1.5; n as usize]).collect();
    let columns = vec![
        ("n".into(), Column::I32(counts)),
        ("x".into(), Column::counted_f32("n", items.clone())),
        ("d".into(), Column::F64(vec![2.5; rows])),
        ("v".into(), Column::vec_f32(items)),
        ("s".into(), Column::StdString(vec!["name".into(); rows])),
    ];
    let mut directory = Directory::new();
    directory.add_tree(WriteTree::new("t", columns)).unwrap();
    let mut options = Options::default();
    options.compression = Compression::None;
    let file = open(directory.to_bytes("t.root", &options).unwrap());
    let tree = file.tree("t").unwrap();
    (file, tree)
}

fn open(bytes: Vec<u8>) -> File {
    RootFile::open(MemorySource(bytes)).unwrap()
}

/// Clone `branch` replacing its baskets with a single embedded `basket`.
fn with_basket(branch: &Branch, basket: Basket) -> Branch {
    let mut branch = branch.clone();
    branch.write_basket = 0;
    branch.embedded_baskets = vec![Arc::new(basket)];
    branch
}

/// Read entries `first..last` using the reader appropriate for `branch`'s type.
fn read(file: &File, branch: &Branch, first: i64, last: i64) -> Result<usize, Error> {
    if branch.name == "s" {
        return file.read_strings(branch, first, last).map(|s| s.len());
    }
    let one = file.read_range(branch, first, last).map(|v| v.entries());
    let many = file.read_branches(&[branch, branch], first, last);
    assert_eq!(one.is_ok(), many.is_ok(), "{}: {one:?}", branch.name);
    one
}

fn element(kind: ElementKind, name: &str) -> StreamerElement {
    StreamerElement {
        kind,
        name: name.into(),
        title: String::new(),
        type_code: types::BASE,
        type_name: "BASE".into(),
        size: 0,
        array_length: 0,
        array_dim: 0,
        max_index: [0; 5],
        counter: None,
        base_version: Some(1),
        stl: None,
    }
}

/// Self-referential base class listed twice yields 2^32 paths at depth 32 without cycle memoization.
#[test]
fn a_class_among_its_own_bases_is_searched_once() {
    let bases = |names: &[&str]| -> Vec<StreamerElement> {
        let base = |name: &&str| element(ElementKind::Base, name);
        names.iter().map(base).collect()
    };
    let info = |class: &str, elements| StreamerInfo {
        class: class.into(),
        version: 1,
        checksum: 1,
        elements,
    };
    let mut last = info("Last", bases(&["First", "Loop"]));
    last.elements.push(StreamerElement {
        type_name: "vector<float>".into(),
        type_code: types::STL,
        stl: Some((1, 5)),
        ..element(ElementKind::Stl, "found")
    });
    let infos = vec![
        info("Loop", bases(&["Loop", "Loop", "Loop"])),
        info("First", bases(&["Loop", "First", "Last", "Last"])),
        last,
    ];

    let (_, mut tree) = tree(1);
    let branch = &mut tree.branches[3];
    branch.class_name = "First".into();
    branch.class_version = 1;
    branch.streamer_type = types::STL;
    branch.leaves[0].element_type = types::STL;
    let mut shape = |name: &str| {
        tree.branches[3].name = name.into();
        inventory_with_streamers(&tree, &infos).swap_remove(3).shape
    };
    assert!(matches!(shape("a.b.missing"), Shape::Unreadable { .. }));
    assert!(matches!(shape("a.b.found"), Shape::Vector(_)));
}

/// An object branch whose basket claims millions of entries in zero payload bytes must not over-allocate.
#[test]
fn a_basket_of_entries_without_bytes_takes_no_memory() {
    let claimed = 4_000_000;
    let (file, tree) = tree(4);
    let vector = tree.branch("v").unwrap();
    let mut basket = file.read_basket(vector, 0).unwrap();
    basket.nev_buf = claimed;
    basket.last = i32::from(basket.key.key_len);
    basket.data.clear();
    let mut branch = with_basket(vector, basket);
    branch.entry_offset_len = 0;
    branch.entries = claimed.into();

    LARGEST.set(0);
    assert!(file.read_range(&branch, 0, 2).is_err());
    assert!(file.read_strings(&branch, 0, 2).is_err());
    branch.class_name = "TObject".into();
    assert!(file.read_object_range(&branch, 0, 2).is_err());
    assert!(LARGEST.get() < 100_000, "{} bytes", LARGEST.get());
}

#[test]
fn offset_tables_that_lie_are_refused() {
    let rows = 9;
    let (file, tree) = tree(rows);
    for name in ["x", "v", "s"] {
        let branch = tree.branch(name).unwrap();
        let good = file.read_basket(branch, 0).unwrap();
        let whole = with_basket(branch, good.clone());
        assert_eq!(read(&file, &whole, 0, rows as i64).unwrap(), rows, "{name}");

        let table = good.last as usize - usize::from(good.key.key_len);
        let slot = |entry: usize| table + 4 * (entry + 1);
        let refused = |what: &str, change: &dyn Fn(&mut Basket)| {
            let mut basket = good.clone();
            change(&mut basket);
            let bad = with_basket(branch, basket);
            assert!(read(&file, &bad, 0, rows as i64).is_err(), "{name}: {what}");
            // Single-entry reads must also return `Ok` or `Err` without panicking.
            for entry in 0..rows as i64 {
                let _ = (
                    read(&file, &bad, entry, entry + 1),
                    file.read_entry(&bad, entry),
                );
            }
        };
        let put = |basket: &mut Basket, at: usize, value: i32| {
            basket.data[at..at + 4].copy_from_slice(&value.to_be_bytes());
        };
        refused("fewer offsets than entries", &|b| put(b, table, 3));
        refused("a negative number of offsets", &|b| put(b, table, -1));
        refused("an entry before the key", &|b| put(b, slot(0), -5));
        refused("an entry inside the key", &|b| put(b, slot(0), 1));
        refused("an entry past the end", &|b| put(b, slot(4), i32::MAX));
        refused("entries out of order", &|b| {
            put(b, slot(7), i32::from(good.key.key_len))
        });
        refused("a table cut short", &|b| b.data.truncate(slot(3)));
        refused("no table", &|b| b.data.truncate(table));
        refused("entries that end before the key does", &|b| b.last = 3);
        refused("entries that end past the data", &|b| b.last = i32::MAX);
        refused("more entries than offsets", &|b| b.nev_buf = i32::MAX);
        refused("fewer entries than the branch", &|b| b.nev_buf = 5);
        refused("a negative number of entries", &|b| b.nev_buf = -1);
        refused("a first entry at the end of time", &|b| {
            b.first_entry = i64::MAX - 1
        });
    }
}

#[test]
fn basket_tables_that_lie_are_refused_and_other_entries_still_read() {
    let (file, tree) = tree(9);
    let whole = tree.branch("d").unwrap();
    assert_eq!(
        (whole.write_basket, read(&file, whole, 0, 9).unwrap()),
        (1, 9)
    );
    let refused = |what: &str, change: &dyn Fn(&mut Branch)| {
        let mut branch = whole.clone();
        change(&mut branch);
        assert!(read(&file, &branch, 0, 9).is_err(), "{what}");
        assert!(file
            .iter_branches(&tree, &[&branch], 4)
            .map_or(true, |mut batches| {
                let failed = batches.any(|batch| batch.is_err());
                // Batch iteration must terminate cleanly after yielding an error.
                failed && batches.next().is_none()
            }));
    };
    refused("a table shorter than its baskets", &|b| {
        b.basket_entry.truncate(1)
    });
    refused("no position", &|b| b.basket_seek[0] = 0);
    refused("a position before the file", &|b| b.basket_seek[0] = -8);
    refused("a position after the file", &|b| b.basket_seek[0] = 1 << 50);
    refused("another basket's position", &|b| {
        b.basket_seek[0] = tree.branch("n").unwrap().basket_seek[0]
    });
    refused("no size", &|b| b.basket_bytes[0] = 0);
    refused("the wrong size", &|b| b.basket_bytes[0] -= 1);
    refused("baskets without positions", &|b| b.basket_seek.clear());
    refused("more baskets than there are", &|b| {
        b.write_basket = i32::MAX
    });

    // Requests exceeding basket count still decode available entries cleanly.
    let mut longer = whole.clone();
    longer.entries = 20;
    longer.basket_entry[1] = 20;
    assert_eq!(read(&file, &longer, 2, 9).unwrap(), 7);
    assert!(read(&file, &longer, 2, 10).is_err());
    assert!(read(&file, &longer, 12, 13).is_err());
}

#[test]
fn a_tree_without_entries_reads_as_no_values() {
    let (file, tree) = tree(0);
    assert_eq!(tree.entries, 0);
    let numbers = ["n", "x", "d", "v"].map(|name| tree.branch(name).unwrap());
    for branch in tree.branches.iter() {
        assert_eq!(read(&file, branch, 0, 0).unwrap(), 0, "{}", branch.name);
        assert!(matches!(
            read(&file, branch, 0, 1),
            Err(Error::EntryOutOfRange {
                entry: 1,
                entries: 0
            })
        ));
        assert!(file.read_entry(branch, 0).is_err());
    }
    for values in file.read_branches(&numbers, 0, 0).unwrap() {
        assert!(values.is_empty() && values.entry_ranges().next().is_none());
    }
    assert!(file
        .iter_branches(&tree, &numbers, 10)
        .unwrap()
        .next()
        .is_none());
    assert!(file
        .iter_branches_fixed(&tree, &numbers, 10)
        .unwrap()
        .next()
        .is_none());

    let chain = TreeChain::from_files(vec![file, self::tree(3).0, self::tree(0).0], "t").unwrap();
    assert_eq!(chain.read_range("d", 0, 3).unwrap().entries(), 3);
    assert_eq!(chain.read_range("d", 0, 0).unwrap().entries(), 0);
    assert_eq!(chain.iter_branches(&["n", "x"], 1).count(), 1);
}
