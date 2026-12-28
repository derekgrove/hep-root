//! RNTuples written by `tests/vectors/make_rntuple_fixtures.C` with ROOT 6.38.04, read against the formulas the macro
//! filled them with: entry `i` of every field is a function of `i`.

use hep_root::columns::Kind;
use hep_root::rntuple::{ColumnType, FieldData, RNTuple, Structure};
use hep_root::source::MemorySource;
use hep_root::{Error, LocalFile, RootFile, Values};

fn path(name: &str) -> String {
    format!("{}/tests/vectors/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn open(name: &str) -> RootFile<LocalFile> {
    RootFile::open(LocalFile::open(path(name)).unwrap()).unwrap()
}

fn read<S: hep_root::ByteSource>(
    file: &RootFile<S>,
    nt: &RNTuple,
    field: &str,
    first: u64,
    last: u64,
) -> FieldData {
    file.read_field(nt, field, first, last)
        .unwrap_or_else(|e| panic!("{field}: {e}"))
}

/// The numbers of `Values` as i128 (integers and booleans) or f64 (floats), little-endian.
fn ints(values: &Values) -> Vec<i128> {
    let size = values.kind.size();
    values
        .bytes
        .chunks_exact(size)
        .map(|c| {
            let raw = c.iter().rev().fold(0u64, |v, b| v << 8 | *b as u64);
            match values.kind {
                Kind::I8 | Kind::I16 | Kind::I32 | Kind::I64 => {
                    (((raw << (64 - 8 * size)) as i64) >> (64 - 8 * size)) as i128
                }
                Kind::F32 | Kind::F64 => panic!("{:?} is not an integer kind", values.kind),
                _ => raw as i128,
            }
        })
        .collect()
}

fn floats(values: &Values) -> Vec<f64> {
    match values.kind {
        Kind::F32 => values
            .bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64)
            .collect(),
        Kind::F64 => values
            .bytes
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        kind => panic!("{kind:?} is not a float kind"),
    }
}

fn values(data: &FieldData) -> &Values {
    match data {
        FieldData::Values(v) => v,
        other => panic!("not numbers: {other:?}"),
    }
}

fn int_column(data: &FieldData, kind: Kind) -> Vec<i128> {
    assert_eq!(values(data).kind, kind);
    ints(values(data))
}

fn float_column(data: &FieldData, kind: Kind) -> Vec<f64> {
    assert_eq!(values(data).kind, kind);
    floats(values(data))
}

fn strings(data: &FieldData) -> Vec<String> {
    let FieldData::Strings { offsets, bytes } = data else {
        panic!("not strings: {data:?}")
    };
    offsets
        .windows(2)
        .map(|w| String::from_utf8(bytes[w[0] as usize..w[1] as usize].to_vec()).unwrap())
        .collect()
}

/// A collection's offsets as sizes, and its items.
fn collection(data: &FieldData) -> (Vec<u64>, &FieldData) {
    let FieldData::Collection { offsets, items } = data else {
        panic!("not a collection: {data:?}")
    };
    assert_eq!(offsets[0], 0);
    (offsets.windows(2).map(|w| w[1] - w[0]).collect(), items)
}

fn member<'a>(data: &'a FieldData, name: &str) -> &'a FieldData {
    let FieldData::Record { fields, .. } = data else {
        panic!("not a record: {data:?}")
    };
    &fields
        .iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("no member {name}"))
        .1
}

/// Entries `first..last` of the `types` RNTuple, every field against the macro's formulas.
fn check_types<S: hep_root::ByteSource>(file: &RootFile<S>, nt: &RNTuple, first: u64, last: u64) {
    let range: Vec<i128> = (first as i128..last as i128).collect();
    let n = range.len();
    let r = |field| read(file, nt, field, first, last);
    let each = |f: &dyn Fn(i128) -> i128| range.iter().map(|&i| f(i)).collect::<Vec<_>>();
    assert_eq!(
        int_column(&r("b"), Kind::Bool),
        each(&|i| (i % 3 == 0) as i128)
    );
    assert_eq!(
        int_column(&r("c"), Kind::I8),
        each(&|i| 'a' as i128 + i % 26)
    );
    assert_eq!(int_column(&r("i8"), Kind::I8), each(&|i| i - 15));
    assert_eq!(int_column(&r("u8"), Kind::U8), each(&|i| 200 + i));
    assert_eq!(int_column(&r("i16"), Kind::I16), each(&|i| -1000 * i));
    assert_eq!(int_column(&r("u16"), Kind::U16), each(&|i| 60000 + i));
    assert_eq!(int_column(&r("i32"), Kind::I32), each(&|i| -100000 * i));
    assert_eq!(
        int_column(&r("u32"), Kind::U32),
        each(&|i| 4_000_000_000 + i)
    );
    assert_eq!(
        int_column(&r("i64"), Kind::I64),
        each(&|i| -(1i128 << 40) * i)
    );
    assert_eq!(
        int_column(&r("u64"), Kind::U64),
        each(&|i| (1i128 << 63) + i)
    );
    assert_eq!(int_column(&r("by"), Kind::U8), each(&|i| i));
    assert_eq!(int_column(&r("constant"), Kind::I32), vec![7; n]);
    assert_eq!(int_column(&r("at"), Kind::I32), each(&|i| 7 * i));
    assert_eq!(int_column(&r("color"), Kind::I16), each(&|i| i % 3 + 1));
    assert_eq!(
        float_column(&r("f"), Kind::F32),
        range.iter().map(|&i| i as f64 * 0.5).collect::<Vec<_>>()
    );
    assert_eq!(
        float_column(&r("d"), Kind::F64),
        range.iter().map(|&i| i as f64 / 4.0).collect::<Vec<_>>()
    );
    let letter = |i: i128| char::from(b'a' + (i % 26) as u8);
    assert_eq!(
        strings(&r("s")),
        range
            .iter()
            .map(|&i| letter(i).to_string().repeat((i % 4) as usize))
            .collect::<Vec<_>>()
    );

    let vf = r("vf");
    let (sizes, items) = collection(&vf);
    assert_eq!(
        sizes,
        range.iter().map(|&i| (i % 4) as u64).collect::<Vec<_>>()
    );
    let want: Vec<f64> = range
        .iter()
        .flat_map(|&i| (0..i % 4).map(move |k| i as f64 + 0.25 * k as f64))
        .collect();
    assert_eq!(float_column(items, Kind::F32), want);
    // As the tree reader returns a collection of numbers: items with each entry's count.
    let as_values = vf.clone().into_values().unwrap();
    assert_eq!(
        as_values.counts.unwrap(),
        sizes.iter().map(|&s| s as usize).collect::<Vec<_>>()
    );

    let rv = r("rv");
    let (sizes, items) = collection(&rv);
    assert_eq!(
        sizes,
        range.iter().map(|&i| (i % 3) as u64).collect::<Vec<_>>()
    );
    assert_eq!(
        int_column(items, Kind::I32),
        range
            .iter()
            .flat_map(|&i| (0..i % 3).map(move |k| 10 * i + k))
            .collect::<Vec<_>>()
    );

    let vv = r("vv");
    let (outer, inner) = collection(&vv);
    let (inner_sizes, items) = collection(inner);
    assert_eq!(
        outer,
        range.iter().map(|&i| (i % 3) as u64).collect::<Vec<_>>()
    );
    assert_eq!(
        inner_sizes,
        range
            .iter()
            .flat_map(|&i| (0..i % 3).map(|k| k as u64 + 1))
            .collect::<Vec<_>>()
    );
    let want: Vec<i128> = range
        .iter()
        .flat_map(|&i| (0..i % 3).flat_map(move |k| (0..=k).map(move |m| i * 100 + 10 * k + m)))
        .collect();
    assert_eq!(int_column(items, Kind::I16), want);

    let vs = r("vs");
    let (_, items) = collection(&vs);
    assert_eq!(
        strings(items),
        range
            .iter()
            .flat_map(|&i| (0..i % 3).map(move |k| format!("e{i}_{k}")))
            .collect::<Vec<_>>()
    );

    let FieldData::Array { size: 3, items } = r("arr") else {
        panic!("arr")
    };
    assert_eq!(
        float_column(&items, Kind::F32),
        range
            .iter()
            .flat_map(|&i| [i as f64, i as f64 + 0.5, -(i as f64)])
            .collect::<Vec<_>>()
    );

    let FieldData::Array { size: 2, items } = r("av") else {
        panic!("av")
    };
    let (sizes, items) = collection(&items);
    assert_eq!(
        sizes,
        range
            .iter()
            .flat_map(|&i| [(i % 2) as u64, (i % 3) as u64])
            .collect::<Vec<_>>()
    );
    let want: Vec<i128> = range
        .iter()
        .flat_map(|&i| {
            std::iter::repeat_n(i, (i % 2) as usize)
                .chain(std::iter::repeat_n(-i, (i % 3) as usize))
        })
        .collect();
    assert_eq!(int_column(items, Kind::I32), want);

    let FieldData::Array { size: 10, items } = r("bits") else {
        panic!("bits")
    };
    assert_eq!(
        int_column(&items, Kind::Bool),
        range
            .iter()
            .flat_map(|&i| (0..10).map(move |k| (i * 37) >> k & 1))
            .collect::<Vec<_>>()
    );

    let pr = r("pr");
    assert_eq!(int_column(member(&pr, "_0"), Kind::I32), range);
    assert_eq!(
        strings(member(&pr, "_1")),
        range.iter().map(|i| format!("p{i}")).collect::<Vec<_>>()
    );
    let tp = r("tp");
    assert_eq!(int_column(member(&tp, "_0"), Kind::I8), range);
    assert_eq!(
        float_column(member(&tp, "_1"), Kind::F64),
        range.iter().map(|&i| -1.5 * i as f64).collect::<Vec<_>>()
    );
    assert_eq!(
        strings(member(&tp, "_2")),
        range
            .iter()
            .map(|&i| "t".repeat((i % 3) as usize))
            .collect::<Vec<_>>()
    );

    let FieldData::Optional { valid, items } = r("opt") else {
        panic!("opt")
    };
    assert_eq!(valid, range.iter().map(|&i| i % 2 == 1).collect::<Vec<_>>());
    assert_eq!(
        float_column(&items, Kind::F64),
        range
            .iter()
            .filter(|&&i| i % 2 == 1)
            .map(|&i| 1.25 * i as f64)
            .collect::<Vec<_>>()
    );
    let FieldData::Optional { valid, items } = r("optstr") else {
        panic!("optstr")
    };
    assert_eq!(valid, range.iter().map(|&i| i % 4 == 1).collect::<Vec<_>>());
    assert_eq!(
        strings(&items),
        range
            .iter()
            .filter(|&&i| i % 4 == 1)
            .map(|i| format!("o{i}"))
            .collect::<Vec<_>>()
    );
    let FieldData::Optional { valid, items } = r("up") else {
        panic!("up")
    };
    assert_eq!(valid, range.iter().map(|&i| i % 3 == 0).collect::<Vec<_>>());
    assert_eq!(
        int_column(&items, Kind::I32),
        range
            .iter()
            .copied()
            .filter(|i| i % 3 == 0)
            .collect::<Vec<_>>()
    );

    let FieldData::Variant { tags, alternatives } = r("var") else {
        panic!("var")
    };
    assert_eq!(
        tags,
        range.iter().map(|&i| (i % 3 + 1) as u8).collect::<Vec<_>>()
    );
    assert_eq!(
        int_column(&alternatives[0], Kind::I32),
        range
            .iter()
            .copied()
            .filter(|i| i % 3 == 0)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        strings(&alternatives[1]),
        range
            .iter()
            .filter(|&&i| i % 3 == 1)
            .map(|i| format!("v{i}"))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        float_column(&alternatives[2], Kind::F64),
        range
            .iter()
            .filter(|&&i| i % 3 == 2)
            .map(|&i| i as f64 + 0.5)
            .collect::<Vec<_>>()
    );

    let vvar = r("vvar");
    let (sizes, items) = collection(&vvar);
    assert_eq!(
        sizes,
        range.iter().map(|&i| (i % 4) as u64).collect::<Vec<_>>()
    );
    let FieldData::Variant { tags, alternatives } = items else {
        panic!("vvar items")
    };
    let pairs: Vec<(i128, i128)> = range
        .iter()
        .flat_map(|&i| (0..i % 4).map(move |k| (i, k)))
        .collect();
    assert_eq!(
        tags,
        &pairs
            .iter()
            .map(|&(_, k)| (k % 2 + 1) as u8)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        int_column(&alternatives[0], Kind::I32),
        pairs
            .iter()
            .filter(|p| p.1 % 2 == 0)
            .map(|&(i, k)| i + k)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        float_column(&alternatives[1], Kind::F32),
        pairs
            .iter()
            .filter(|p| p.1 % 2 == 1)
            .map(|&(_, k)| 0.5 * k as f64)
            .collect::<Vec<_>>()
    );

    let point = r("point");
    assert_eq!(point.len(), n);
    assert_eq!(
        float_column(member(&point, "x"), Kind::F32),
        range.iter().map(|&i| i as f64).collect::<Vec<_>>()
    );
    assert_eq!(
        float_column(member(&point, "y"), Kind::F64),
        range.iter().map(|&i| -(i as f64)).collect::<Vec<_>>()
    );
    assert_eq!(
        strings(member(&point, "label")),
        range.iter().map(|i| format!("pt{i}")).collect::<Vec<_>>()
    );

    let derived = r("derived");
    let base = member(&derived, ":_0");
    assert_eq!(int_column(member(base, "a"), Kind::I32), range);
    assert_eq!(
        float_column(member(base, "b"), Kind::F32),
        range.iter().map(|&i| 0.5 * i as f64).collect::<Vec<_>>()
    );
    assert_eq!(
        int_column(member(&derived, "d"), Kind::I32),
        range.iter().map(|i| -i).collect::<Vec<_>>()
    );
    assert_eq!(
        r("empty"),
        FieldData::Record {
            len: n,
            fields: vec![]
        }
    );

    let points = r("points");
    let (sizes, items) = collection(&points);
    assert_eq!(
        sizes,
        range.iter().map(|&i| (i % 3) as u64).collect::<Vec<_>>()
    );
    let pairs: Vec<(i128, i128)> = range
        .iter()
        .flat_map(|&i| (0..i % 3).map(move |k| (i, k)))
        .collect();
    assert_eq!(
        float_column(member(items, "x"), Kind::F32),
        pairs.iter().map(|&(_, k)| k as f64).collect::<Vec<_>>()
    );
    assert_eq!(
        float_column(member(items, "y"), Kind::F64),
        pairs.iter().map(|&(i, _)| i as f64).collect::<Vec<_>>()
    );
    assert_eq!(
        strings(member(items, "label")),
        pairs
            .iter()
            .map(|&(_, k)| "q".repeat(k as usize))
            .collect::<Vec<_>>()
    );

    let set = r("set");
    let (_, items) = collection(&set);
    assert_eq!(
        int_column(items, Kind::I32),
        pairs.iter().map(|&(i, k)| k * (i + 1)).collect::<Vec<_>>()
    );
    let map = r("map");
    let (_, items) = collection(&map);
    assert_eq!(
        int_column(member(items, "_0"), Kind::I32),
        pairs.iter().map(|&(_, k)| k).collect::<Vec<_>>()
    );
    assert_eq!(
        float_column(member(items, "_1"), Kind::F32),
        pairs
            .iter()
            .map(|&(_, k)| 0.5 * k as f64)
            .collect::<Vec<_>>()
    );
}

#[test]
fn every_type_reads_as_filled_over_any_range_of_entries() {
    let file = open("rntuple_types.root");
    let nt = file.rntuple_at("types").unwrap();
    assert_eq!((nt.name.as_str(), nt.entries), ("types", 30));
    assert!(nt.writer.starts_with("ROOT v6.38"), "{}", nt.writer);
    assert_eq!(nt.anchor.version[0], 1);
    // Clusters of 10 entries, the last in a second cluster group.
    let clusters: Vec<(u64, u64, usize)> = nt
        .clusters
        .iter()
        .map(|c| (c.first_entry, c.entries, c.group))
        .collect();
    assert_eq!(clusters, [(0, 10, 0), (10, 10, 0), (20, 10, 1)]);
    // Small pages: a cluster's column holds several (bits, the bitset: 100 bits fit one).
    let i64_column = nt.field("i64").unwrap().columns[0];
    assert!(nt.clusters[0].pages(i64_column).len() > 1);
    assert_eq!(nt.clusters[0].compression(i64_column), 505);
    let derived = nt.field("derived").unwrap();
    assert_eq!(
        (derived.type_name.as_str(), derived.structure),
        ("Derived", Structure::Record)
    );
    assert_eq!(nt.field("derived.:_0").unwrap().type_name, "Base");
    assert_eq!(nt.field("bits").unwrap().repetitions, 10);
    assert_eq!(nt.field("arr").unwrap().repetitions, 3);
    assert_eq!(nt.field("var").unwrap().structure, Structure::Variant);
    assert_eq!(
        nt.path(nt.field("points._0.label").unwrap().id),
        "points._0.label"
    );
    assert!(nt
        .walk()
        .iter()
        .any(|(p, f)| p == "map._0._1" && f.type_name == "float"));

    for (first, last) in [
        (0, 30),
        (0, 10),
        (7, 23),
        (13, 14),
        (29, 30),
        (20, 30),
        (5, 5),
    ] {
        check_types(&file, &nt, first, last);
    }
    // A subfield, inside its ancestors.
    let pt = read(&file, &nt, "points._0.x", 0, 30);
    let (sizes, items) = collection(&pt);
    assert_eq!(sizes.iter().sum::<u64>(), 30);
    assert!(
        matches!(items, FieldData::Record { fields, .. } if fields.len() == 1 && fields[0].0 == "x")
    );
    // Single alternative of a std::variant by sub-path returns Optional { valid, items }.
    let FieldData::Optional { valid, items } = read(&file, &nt, "var._1", 0, 3) else {
        panic!("var._1")
    };
    assert_eq!(valid, [false, true, false]);
    assert_eq!(strings(&items), ["v1"]);
    let FieldData::Optional { valid, items } = read(&file, &nt, "var._0", 7, 23) else {
        panic!("var._0")
    };
    assert_eq!(valid, (7..23).map(|i| i % 3 == 0).collect::<Vec<_>>());
    assert_eq!(
        int_column(&items, Kind::I32),
        (7..23i128).filter(|i| i % 3 == 0).collect::<Vec<_>>()
    );
    let FieldData::Optional { valid, items } = read(&file, &nt, "var._2", 0, 30) else {
        panic!("var._2")
    };
    assert_eq!(valid, (0..30).map(|i| i % 3 == 2).collect::<Vec<_>>());
    assert_eq!(
        float_column(&items, Kind::F64),
        (0..30)
            .filter(|i| i % 3 == 2)
            .map(|i| i as f64 + 0.5)
            .collect::<Vec<_>>()
    );
    let FieldData::Optional { valid, items } = read(&file, &nt, "var._1", 5, 5) else {
        panic!("var._1 empty")
    };
    assert!(valid.is_empty() && items.is_empty());
    // Variant alternative inside a vector (`vvar._0._1`).
    let vvar1 = read(&file, &nt, "vvar._0._1", 0, 30);
    let (sizes, items) = collection(&vvar1);
    assert_eq!(sizes, (0..30u64).map(|i| i % 4).collect::<Vec<_>>());
    let FieldData::Optional { valid, items } = items else {
        panic!("vvar._0._1 items")
    };
    let pairs: Vec<(i128, i128)> = (0..30i128)
        .flat_map(|i| (0..i % 4).map(move |k| (i, k)))
        .collect();
    assert_eq!(
        valid,
        &pairs.iter().map(|&(_, k)| k % 2 == 1).collect::<Vec<_>>()
    );
    assert_eq!(
        float_column(items, Kind::F32),
        pairs
            .iter()
            .filter(|p| p.1 % 2 == 1)
            .map(|&(_, k)| 0.5 * k as f64)
            .collect::<Vec<_>>()
    );
    assert!(matches!(
        file.read_field(&nt, "nothing", 0, 3),
        Err(Error::KeyNotFound(_))
    ));
    assert!(file.read_field(&nt, "i8", 20, 31).is_err());
}

#[test]
fn every_writable_encoding_reads_as_filled() {
    let file = open("rntuple_encodings.root");
    for name in ["encodings", "nochecksums"] {
        let nt = file.rntuple_at(name).unwrap();
        assert_eq!(nt.entries, 40);
        let column = |field: &str| nt.columns[nt.field(field).unwrap().columns[0]].clone();
        for (field, column_type, bits) in [
            ("i32", ColumnType::Int32, 32),
            ("i32split", ColumnType::SplitInt32, 32),
            ("u16", ColumnType::UInt16, 16),
            ("u16split", ColumnType::SplitUInt16, 16),
            ("i64", ColumnType::Int64, 64),
            ("i64split", ColumnType::SplitInt64, 64),
            ("u64split", ColumnType::SplitUInt64, 64),
            ("f32", ColumnType::Real32, 32),
            ("f64", ColumnType::Real64, 64),
            ("f64split", ColumnType::SplitReal64, 64),
            ("f64as32", ColumnType::SplitReal32, 32),
            ("v64", ColumnType::Index64, 64),
            ("v32", ColumnType::Index32, 32),
            ("v32split", ColumnType::SplitIndex32, 32),
            ("half", ColumnType::Real16, 16),
            ("dhalf", ColumnType::Real16, 16),
            ("trunc10", ColumnType::Real32Trunc, 10),
            ("trunc12", ColumnType::Real32Trunc, 12),
            ("trunc31", ColumnType::Real32Trunc, 31),
            ("quant1", ColumnType::Real32Quant, 1),
            ("quant8", ColumnType::Real32Quant, 8),
            ("quant20", ColumnType::Real32Quant, 20),
            ("quant32", ColumnType::Real32Quant, 32),
            ("dquant", ColumnType::Real32Quant, 24),
        ] {
            let c = column(field);
            assert_eq!((c.column_type, c.bits), (column_type, bits), "{field}");
        }
        assert_eq!(column("quant8").value_range, Some((-10.0, 10.0)));
        // Double32_t: a double field of a float column, the type alias kept.
        let d32 = nt.field("d32").unwrap();
        assert_eq!(
            (
                d32.type_name.as_str(),
                d32.type_alias.as_str(),
                column("d32").column_type
            ),
            ("double", "Double32_t", ColumnType::SplitReal32)
        );
        let checksums = nt
            .clusters
            .iter()
            .flat_map(|c| (0..nt.columns.len()).flat_map(move |k| c.pages(k)))
            .all(|p| p.checksum == (name == "encodings"));
        assert!(checksums, "{name}: every page has a checksum, or none");

        let r = |field| read(&file, &nt, field, 0, 40);
        let sign = |i: i128| if i % 2 == 1 { -1 } else { 1 };
        let range: Vec<i128> = (0..40).collect();
        let each = |f: &dyn Fn(i128) -> i128| range.iter().map(|&i| f(i)).collect::<Vec<_>>();
        let each_f = |f: &dyn Fn(f64) -> f64| (0..40).map(|i| f(i as f64)).collect::<Vec<_>>();
        let fsign = |i: f64| if i as i64 % 2 == 1 { -1.0 } else { 1.0 };
        for field in ["i32", "i32split"] {
            assert_eq!(
                int_column(&r(field), Kind::I32),
                each(&|i| sign(i) * i * 1000),
                "{field}"
            );
        }
        for field in ["u16", "u16split"] {
            assert_eq!(
                int_column(&r(field), Kind::U16),
                each(&|i| 65535 - i),
                "{field}"
            );
        }
        for field in ["i64", "i64split"] {
            assert_eq!(
                int_column(&r(field), Kind::I64),
                each(&|i| sign(i) * (1 << 50) * i),
                "{field}"
            );
        }
        assert_eq!(
            int_column(&r("u64split"), Kind::U64),
            each(&|i| u64::MAX as i128 - i)
        );
        assert_eq!(
            float_column(&r("f32"), Kind::F32),
            each_f(&|i| fsign(i) * i * 0.125)
        );
        for field in ["f64", "f64split"] {
            assert_eq!(
                float_column(&r(field), Kind::F64),
                each_f(&|i| fsign(i) * i / 3.0),
                "{field}"
            );
        }
        assert_eq!(
            float_column(&r("f64as32"), Kind::F64),
            each_f(&|i| fsign(i) * i * 0.25)
        );
        // A double stored as a float: the float nearest.
        assert_eq!(
            float_column(&r("d32"), Kind::F64),
            each_f(&|i| (fsign(i) * i / 3.0) as f32 as f64)
        );
        for field in ["v64", "v32", "v32split"] {
            let data = r(field);
            let (sizes, items) = collection(&data);
            assert_eq!(
                sizes,
                (0..40).map(|i| i % 5).collect::<Vec<u64>>(),
                "{field}"
            );
            assert_eq!(
                float_column(items, Kind::F32),
                (0..40)
                    .flat_map(|i| std::iter::repeat_n(i as f64 * 0.5, i % 5))
                    .collect::<Vec<_>>()
            );
        }
        // Half precision holds multiples of 0.375 below 16 exactly, and those to 2^-6 of their size above.
        for field in ["half", "dhalf"] {
            let got = floats(values(&r(field)));
            for (i, g) in got.iter().enumerate() {
                let want = fsign(i as f64) * i as f64 * 0.375;
                assert!(
                    (g - want).abs() <= want.abs() / 1024.0,
                    "{field}[{i}]: {g} for {want}"
                );
            }
        }
        // Truncated: the float with its low 32 - bits mantissa bits cleared (rounded towards zero).
        for (field, bits) in [("trunc10", 10), ("trunc12", 12), ("trunc31", 31)] {
            let mask = u32::MAX << (32 - bits);
            let want = each_f(&|i| {
                f32::from_bits((fsign(i) as f32 * (i as f32 + 1.0) / 7.0).to_bits() & mask) as f64
            });
            assert_eq!(float_column(&r(field), Kind::F32), want, "{field}");
        }
        // Quantized over [-10, 10]: within half a step of the value; 1 bit holds only the ends.
        for (field, bits) in [
            ("quant1", 1),
            ("quant8", 8),
            ("quant20", 20),
            ("quant32", 32),
        ] {
            let step = 20.0 / ((1u64 << bits) - 1) as f64;
            for (i, g) in float_column(&r(field), Kind::F32).iter().enumerate() {
                let want = -10.0 + i as f64 * 0.5;
                assert!(
                    (g - want).abs() <= step / 2.0 + 1e-5,
                    "{field}[{i}]: {g} for {want}"
                );
            }
        }
        assert_eq!(
            float_column(&r("quant1"), Kind::F32),
            each_f(&|i| if i < 20.0 { -10.0 } else { 10.0 })
        );
        let step = 1000.0 / ((1u64 << 24) - 1) as f64;
        for (i, g) in float_column(&r("dquant"), Kind::F64).iter().enumerate() {
            // Within a step (half a step and the rounding of ROOT's arithmetic).
            assert!(
                (g - i as f64 * 25.0 / 3.0).abs() <= step,
                "dquant[{i}]: {g}"
            );
        }
    }
}

#[test]
fn every_codec_reads_the_same_values() {
    let file = open("rntuple_codecs.root");
    for (name, compression) in [
        ("none", 0),
        ("zlib", 101),
        ("lz4", 404),
        ("lzma", 207),
        ("zstd", 505),
    ] {
        let nt = file.rntuple_at(name).unwrap();
        assert_eq!(nt.entries, 500);
        let n = nt.field("n").unwrap().columns[0];
        assert!(
            nt.clusters.iter().all(|c| c.compression(n) == compression),
            "{name}"
        );
        assert_eq!(
            int_column(&read(&file, &nt, "n", 0, 500), Kind::I32),
            (0..500).map(|i| i * i).collect::<Vec<i128>>()
        );
        assert_eq!(
            float_column(&read(&file, &nt, "x", 0, 500), Kind::F64),
            (0..500).map(|i| i as f64 * 0.1).collect::<Vec<_>>()
        );
        let v = read(&file, &nt, "v", 0, 500);
        let (sizes, items) = collection(&v);
        assert_eq!(sizes, (0..500).map(|i| i % 7).collect::<Vec<u64>>());
        assert_eq!(
            int_column(items, Kind::I16),
            (0..500)
                .flat_map(|i| std::iter::repeat_n(i as i128 % 100, i % 7))
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn fields_added_while_writing_read_as_zero_before() {
    let file = open("rntuple_extension.root");
    let nt = file.rntuple_at("extension").unwrap();
    assert_eq!((nt.entries, nt.clusters.len()), (40, 4));
    let extension: Vec<&str> = nt
        .top_fields()
        .iter()
        .filter(|f| f.extension)
        .map(|f| f.name.as_str())
        .collect();
    assert_eq!(extension, ["b", "c", "s", "p", "e"]);
    // Deferred columns: the first element of each added field's first column is its first entry.
    let first = |field: &str| nt.columns[nt.field(field).unwrap().columns[0]].first_element;
    assert_eq!(
        (first("b"), first("c"), first("s"), first("e._0")),
        (10, 20, 20, 50)
    );
    for (from, to) in [(0, 40), (5, 27), (24, 26), (0, 10)] {
        let range: Vec<i128> = (from as i128..to as i128).collect();
        let r = |field| read(&file, &nt, field, from, to);
        assert_eq!(int_column(&r("a"), Kind::I32), range);
        assert_eq!(
            float_column(&r("b"), Kind::F32),
            range
                .iter()
                .map(|&i| if i < 10 { 0.0 } else { 2.0 * i as f64 })
                .collect::<Vec<_>>()
        );
        let c = r("c");
        let (sizes, items) = collection(&c);
        assert_eq!(
            sizes,
            range
                .iter()
                .map(|&i| if i < 20 { 0 } else { (i % 3) as u64 })
                .collect::<Vec<_>>()
        );
        assert_eq!(
            int_column(items, Kind::I32),
            range
                .iter()
                .filter(|&&i| i >= 20)
                .flat_map(|&i| std::iter::repeat_n(i, (i % 3) as usize))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            strings(&r("s")),
            range
                .iter()
                .map(|&i| if i < 20 {
                    String::new()
                } else {
                    "x".repeat((i % 3) as usize)
                })
                .collect::<Vec<_>>()
        );
        let p = r("p");
        assert_eq!(
            float_column(member(&p, "y"), Kind::F64),
            range
                .iter()
                .map(|&i| if i < 20 { 0.0 } else { 0.5 * i as f64 })
                .collect::<Vec<_>>()
        );
        assert_eq!(
            strings(member(&p, "label")),
            range
                .iter()
                .map(|&i| if i < 20 { "" } else { "p" })
                .collect::<Vec<_>>()
        );
        // Added at entry 25, inside the cluster of entries 20 to 30.
        let FieldData::Array { size: 2, items } = r("e") else {
            panic!("e")
        };
        assert_eq!(
            int_column(&items, Kind::I16),
            range
                .iter()
                .flat_map(|&i| if i < 25 { [0, 0] } else { [i, -i] })
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn projected_fields_read_the_fields_they_project() {
    let file = open("rntuple_projected.root");
    let nt = file.rntuple_at("projected").unwrap();
    assert_eq!(nt.entries, 12);
    let met = nt.field("met").unwrap().id;
    assert_eq!(nt.field("missing_et").unwrap().projected_from, Some(met));
    assert_eq!(
        nt.field("missing_et").unwrap().columns,
        nt.field("met").unwrap().columns
    );
    assert_eq!(
        read(&file, &nt, "missing_et", 0, 12),
        read(&file, &nt, "met", 0, 12)
    );
    let sizes: Vec<u64> = (0..12).map(|i| i % 4).collect();
    let jet_pt = read(&file, &nt, "jet_pt", 0, 12);
    let (got, items) = collection(&jet_pt);
    assert_eq!(got, sizes);
    assert_eq!(
        float_column(items, Kind::F32),
        (0..12)
            .flat_map(|i| (0..i % 4).map(move |k| (10 * i + k) as f64))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        int_column(&read(&file, &nt, "njets", 2, 9), Kind::U32),
        (2..9).map(|i| i % 4).collect::<Vec<i128>>()
    );
    assert_eq!(
        int_column(&read(&file, &nt, "njets64", 0, 12), Kind::U64),
        sizes.iter().map(|&s| s as i128).collect::<Vec<_>>()
    );
}

#[test]
fn a_column_representation_per_cluster() {
    let file = open("rntuple_representations.root");
    let nt = file.rntuple_at("representations").unwrap();
    let x = nt.field("x").unwrap();
    let types: Vec<(u16, ColumnType)> = x
        .columns
        .iter()
        .map(|&c| (nt.columns[c].representation, nt.columns[c].column_type))
        .collect();
    assert_eq!(types, [(0, ColumnType::Real64), (1, ColumnType::Real32)]);
    // Clusters 0 and 2 store representation 0, 1 and 3 representation 1; the other is suppressed (no pages).
    for (k, cluster) in nt.clusters.iter().enumerate() {
        let (primary, other) = if k % 2 == 0 {
            (x.columns[0], x.columns[1])
        } else {
            (x.columns[1], x.columns[0])
        };
        assert!(
            !cluster.pages(primary).is_empty() && cluster.pages(other).is_empty(),
            "cluster {k}"
        );
    }
    assert_eq!(
        float_column(&read(&file, &nt, "x", 0, 20), Kind::F64),
        (0..20).map(|i| i as f64 * 0.75).collect::<Vec<_>>()
    );
    let v = read(&file, &nt, "v", 3, 17);
    let (sizes, items) = collection(&v);
    assert_eq!(sizes, (3..17).map(|i| i % 3).collect::<Vec<u64>>());
    assert_eq!(
        int_column(items, Kind::I32),
        (3..17)
            .flat_map(|i| std::iter::repeat_n(i as i128, i as usize % 3))
            .collect::<Vec<_>>()
    );
}

#[test]
fn an_rntuple_without_entries() {
    let file = open("rntuple_empty.root");
    let nt = file.rntuple_at("empty").unwrap();
    assert_eq!(nt.entries, 0);
    assert!(nt.clusters.iter().all(|c| c.entries == 0));
    assert_eq!(read(&file, &nt, "a", 0, 0).len(), 0);
    assert!(
        matches!(read(&file, &nt, "v", 0, 0), FieldData::Collection { offsets, .. } if offsets == [0])
    );
    assert!(
        matches!(read(&file, &nt, "s", 0, 0), FieldData::Strings { offsets, .. } if offsets == [0])
    );
}

#[test]
fn streamer_fields_and_blobs_over_several_keys_read_as_filled() {
    let file = open("rntuple_streamer.root");
    let nt = file.rntuple_at("streamer").unwrap();
    assert_eq!(nt.field("obj").unwrap().structure, Structure::Streamer);
    assert!(nt.streamer_infos.iter().any(|si| si.class == "Streamed"));
    assert_eq!(
        int_column(&read(&file, &nt, "n", 0, 5), Kind::I32),
        (0..5).collect::<Vec<i128>>()
    );
    let FieldData::Streamed(objs) = read(&file, &nt, "obj", 0, 5) else {
        panic!("expected Streamed")
    };
    assert_eq!(objs.len(), 5);
    for (i, obj) in objs.iter().enumerate() {
        let root = obj.root();
        assert_eq!(root.class.as_str(), "Streamed");
        assert_eq!(root.get("a"), Some(&hep_root::Value::Int(i as i64)));
        assert_eq!(
            root.get("v"),
            Some(&hep_root::Value::Array(vec![
                hep_root::Value::Int(i as i64);
                i
            ]))
        );
    }

    let file = open("rntuple_chunked.root");
    let nt = file.rntuple_at("chunked").unwrap();
    assert_eq!(nt.anchor.max_key_size, 4096);
    assert_eq!(
        int_column(&read(&file, &nt, "small", 0, 1), Kind::I32),
        [42]
    );
    let big = read(&file, &nt, "big", 0, 1);
    let (sizes, items) = collection(&big);
    assert_eq!(sizes, [1000]);
    let mut state = 1u64;
    let expected: Vec<i128> = (0..1000)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            state as i128
        })
        .collect();
    assert_eq!(int_column(items, Kind::U64), expected);
}

#[test]
fn only_the_pages_a_read_needs_are_fetched() {
    let file = open("rntuple_types.root");
    let nt = file.rntuple_at("types").unwrap();
    // Range tracing is opt-in (off by default); aggregate counters are always maintained.
    let s_off = file.stats();
    assert!(s_off.ranges.is_empty());
    assert!(s_off.range_count > 0 && s_off.requests > 0);
    file.trace_ranges(true);
    // Entries 12 and 13 of a number: the pages of cluster 1 holding its elements 2 and 3, alone.
    let wanted = |column: usize, cluster: usize, from: u64, to: u64| -> Vec<(u64, u64)> {
        let mut start = 0u64;
        let mut out = Vec::new();
        for page in nt.clusters[cluster].pages(column) {
            let end = start + page.elements as u64;
            if end > from && start < to {
                out.push((
                    page.locator.offset,
                    page.locator.size + if page.checksum { 8 } else { 0 },
                ));
            }
            start = end;
        }
        out
    };
    let joined = |spans: Vec<(u64, u64)>| -> Vec<(u64, u64)> {
        let asked: Vec<(u64, usize)> = spans.iter().map(|&(o, l)| (o, l as usize)).collect();
        hep_root::source::joined(&asked, 8 * 1024)
            .into_iter()
            .map(|(o, l)| (o, l as u64))
            .collect()
    };
    let read_now = |f: &dyn Fn()| -> Vec<(u64, u64)> {
        let before = file.source().stats().ranges.len();
        f();
        file.source().stats().ranges[before..]
            .iter()
            .map(|r| (r.offset, r.length))
            .collect()
    };
    let i64_column = nt.field("i64").unwrap().columns[0];
    let pages = wanted(i64_column, 1, 2, 4);
    assert!(
        nt.clusters[1].pages(i64_column).len() > pages.len(),
        "the cluster holds other pages"
    );
    assert_eq!(
        read_now(&|| assert_eq!(
            int_column(&read(&file, &nt, "i64", 12, 14), Kind::I64),
            [-(12i128 << 40), -(13i128 << 40)]
        )),
        joined(pages)
    );
    // A string, entries 12 and 13 (lengths 0 and 1, after 2 and 3 for entries 10 and 11): the index elements 1 to 3
    // of cluster 1 (where entry 12 starts and each end), then character 5, a second read.
    let s = nt.field("s").unwrap();
    let mut expected = joined(wanted(s.columns[0], 1, 1, 4));
    expected.extend(joined(wanted(s.columns[1], 1, 5, 6)));
    assert_eq!(
        read_now(&|| assert_eq!(strings(&read(&file, &nt, "s", 12, 14)), ["", "n"])),
        expected
    );
}

/// The bytes of a fixture.
fn bytes(name: &str) -> Vec<u8> {
    std::fs::read(path(name)).unwrap()
}

/// Rewrite the anchor of the RNTuple behind `key` in `data`, re-computing its checksum.
fn patch_anchor(data: &mut [u8], key: &hep_root::file::Key, patch: impl Fn(&mut [u8])) {
    let start = (key.seek_key + key.key_len as u64) as usize;
    let anchor = &mut data[start..start + key.obj_len as usize];
    patch(anchor);
    let end = anchor.len() - 8;
    let sum = xxhash_rust::xxh3::xxh3_64(&anchor[6..end]);
    anchor[end..].copy_from_slice(&sum.to_be_bytes());
}

#[test]
fn unknown_versions_features_and_corruption_are_refused() {
    let original = bytes("rntuple_codecs.root");
    let file = RootFile::open(MemorySource(original.clone())).unwrap();
    let key = file.key_at("none").unwrap();
    let nt = file.rntuple(&key).unwrap();

    // The pre-release class.
    let mut old = key.clone();
    old.class_name = "ROOT::Experimental::RNTuple".into();
    assert!(matches!(file.rntuple(&old), Err(Error::Unsupported(m)) if m.contains("pre-release")));

    // Epoch 2, and epoch 0.
    for epoch in [2u16, 0] {
        let mut data = original.clone();
        patch_anchor(&mut data, &key, |a| {
            a[6..8].copy_from_slice(&epoch.to_be_bytes())
        });
        let file = RootFile::open(MemorySource(data)).unwrap();
        assert!(
            matches!(file.rntuple_at("none"), Err(Error::Unsupported(m)) if m.contains("epoch")),
            "epoch {epoch}"
        );
    }
    // A changed anchor byte: its checksum fails.
    let mut data = original.clone();
    let anchor = (key.seek_key + key.key_len as u64) as usize;
    data[anchor + 20] ^= 1;
    assert!(
        matches!(RootFile::open(MemorySource(data)).unwrap().rntuple_at("none"), Err(Error::Format { message, .. }) if message.contains("checksum"))
    );

    // A feature flag in the (uncompressed) header, its checksum re-computed: refused before the footer's copy of
    // the header checksum is compared.
    assert_eq!(nt.anchor.nbytes_header, nt.anchor.len_header);
    let mut data = original.clone();
    let (at, len) = (
        nt.anchor.seek_header as usize,
        nt.anchor.len_header as usize,
    );
    data[at + 8] |= 1;
    let sum = xxhash_rust::xxh3::xxh3_64(&data[at..at + len - 8]);
    data[at + len - 8..at + len].copy_from_slice(&sum.to_le_bytes());
    assert!(
        matches!(RootFile::open(MemorySource(data)).unwrap().rntuple_at("none"), Err(Error::Unsupported(m)) if m.contains("feature"))
    );

    // A changed header byte: the envelope's checksum fails, naming its offset.
    let mut data = original.clone();
    data[at + 30] ^= 0x40;
    let got = RootFile::open(MemorySource(data))
        .unwrap()
        .rntuple_at("none");
    assert!(
        matches!(&got, Err(Error::Format { offset, message }) if *offset == at as u64 && message.contains("checksum")),
        "{got:?}"
    );

    // A changed page byte: the page's checksum fails when the page is read.
    let column = nt.field("n").unwrap().columns[0];
    let page = nt.clusters[0].pages(column)[0];
    assert!(page.checksum);
    let mut data = original.clone();
    data[page.locator.offset as usize + 3] ^= 1;
    let file = RootFile::open(MemorySource(data)).unwrap();
    let nt = file.rntuple_at("none").unwrap();
    assert!(
        matches!(file.read_field(&nt, "n", 0, 500), Err(Error::Format { offset, message }) if offset == page.locator.offset && message.contains("checksum"))
    );
    assert!(file.read_field(&nt, "x", 0, 500).is_ok());
}

#[test]
fn truncated_files_are_errors() {
    let original = bytes("rntuple_types.root");
    for cut in [
        original.len() - 1,
        original.len() - 600,
        original.len() / 2,
        3000,
    ] {
        let mut data = original[..cut].to_vec();
        data.resize(original.len(), 0);
        let Ok(file) = RootFile::open(MemorySource(data)) else {
            continue;
        };
        match file.rntuple_at("types") {
            Ok(nt) => {
                for (name, _) in nt.walk().iter().filter(|(p, _)| !p.contains('.')) {
                    let _ = file.read_field(&nt, name, 0, nt.entries);
                }
            }
            Err(e) => assert!(!e.to_string().is_empty()),
        }
    }
}
