//! Integration tests for `hep-root` v0.5.0 RNTuple completeness (multi-key chunked blobs,
//! `Structure::Streamer` fields) and the pure-Rust Format 1.0 writer (`RNTupleFileWriter`).

use std::io::Cursor;

use hep_root::columns::Kind;
use hep_root::rntuple::{
    ColumnEncoding, ColumnType, EntryValue, FieldData, FieldSpec, RNTupleFileWriter, RNTupleSchema,
    RNTupleWriteOptions, Structure, MAX_FIELD_DEPTH,
};
use hep_root::source::MemorySource;
use hep_root::write::{Compression, WriteError};
use hep_root::{Error, LocalFile, RootFile, Value, Values};

fn fixture_path(name: &str) -> String {
    format!("{}/tests/vectors/{name}", env!("CARGO_MANIFEST_DIR"))
}

fn open_bytes(bytes: Vec<u8>) -> RootFile<MemorySource> {
    RootFile::open(MemorySource(bytes)).unwrap()
}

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

fn int_col(data: &FieldData, kind: Kind) -> Vec<i128> {
    let FieldData::Values(v) = data else {
        panic!("expected Values, got {data:?}")
    };
    assert_eq!(v.kind, kind);
    ints(v)
}

fn float_col(data: &FieldData, kind: Kind) -> Vec<f64> {
    let FieldData::Values(v) = data else {
        panic!("expected Values, got {data:?}")
    };
    assert_eq!(v.kind, kind);
    floats(v)
}

fn strings(data: &FieldData) -> Vec<String> {
    let FieldData::Strings { offsets, bytes } = data else {
        panic!("expected Strings, got {data:?}")
    };
    offsets
        .windows(2)
        .map(|w| String::from_utf8(bytes[w[0] as usize..w[1] as usize].to_vec()).unwrap())
        .collect()
}

fn collection(data: &FieldData) -> (Vec<u64>, &FieldData) {
    let FieldData::Collection { offsets, items } = data else {
        panic!("expected Collection, got {data:?}")
    };
    assert_eq!(offsets[0], 0);
    (offsets.windows(2).map(|w| w[1] - w[0]).collect(), items)
}

fn member<'a>(data: &'a FieldData, name: &str) -> &'a FieldData {
    let FieldData::Record { fields, .. } = data else {
        panic!("expected Record, got {data:?}")
    };
    &fields
        .iter()
        .find(|(n, _)| n == name)
        .unwrap_or_else(|| panic!("no member {name}"))
        .1
}

#[test]
fn chunked_fixture_reads_all_lcg_values_and_empty_range() {
    let file =
        RootFile::open(LocalFile::open(fixture_path("rntuple_chunked.root")).unwrap()).unwrap();
    let nt = file.rntuple_at("chunked").unwrap();
    assert_eq!((nt.entries, nt.anchor.max_key_size), (1, 4096));

    assert_eq!(
        int_col(&file.read_field(&nt, "small", 0, 1).unwrap(), Kind::I32),
        [42]
    );
    let big = file.read_field(&nt, "big", 0, 1).unwrap();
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
    assert_eq!(int_col(items, Kind::U64), expected);

    // Empty slice reads no pages and returns an empty collection.
    let empty = file.read_field(&nt, "big", 0, 0).unwrap();
    assert_eq!(empty.len(), 0);
}

#[test]
fn streamer_fixture_reads_all_entries_and_subranges() {
    let file =
        RootFile::open(LocalFile::open(fixture_path("rntuple_streamer.root")).unwrap()).unwrap();
    let nt = file.rntuple_at("streamer").unwrap();
    assert_eq!(nt.entries, 5);
    assert_eq!(nt.field("obj").unwrap().structure, Structure::Streamer);
    assert!(nt.streamer_infos.iter().any(|si| si.class == "Streamed"));

    for (first, last) in [(0, 5), (1, 4), (4, 5), (0, 1), (2, 2)] {
        let data = file.read_field(&nt, "obj", first, last).unwrap();
        assert_eq!(data.len(), (last - first) as usize);
        let FieldData::Streamed(objs) = data else {
            panic!("expected Streamed")
        };
        for (offset, obj) in objs.iter().enumerate() {
            let i = first as usize + offset;
            let root = obj.root();
            assert_eq!(root.class.as_str(), "Streamed");
            assert_eq!(root.get("a"), Some(&Value::Int(i as i64)));
            assert_eq!(
                root.get("v"),
                Some(&Value::Array(vec![Value::Int(i as i64); i]))
            );
        }
    }
}

fn all_types_schema() -> RNTupleSchema {
    let point = FieldSpec::record(
        "Point",
        vec![
            ("x", FieldSpec::F32),
            ("y", FieldSpec::F64),
            ("label", FieldSpec::String),
        ],
    );
    let untyped =
        FieldSpec::untyped_record(vec![("id", FieldSpec::I32), ("tag", FieldSpec::String)]);
    RNTupleSchema::new()
        .with_description("all Format 1.0 field types")
        .field("b", FieldSpec::Bool)
        .field("c", FieldSpec::Char)
        .field("by", FieldSpec::Byte)
        .field("i8", FieldSpec::I8)
        .field("u8", FieldSpec::U8)
        .field("i16", FieldSpec::I16)
        .field("u16", FieldSpec::U16)
        .field("i32", FieldSpec::I32)
        .field("u32", FieldSpec::U32)
        .field("i64", FieldSpec::I64)
        .field("u64", FieldSpec::U64)
        .field("f", FieldSpec::F32)
        .field("d", FieldSpec::F64)
        .field("s", FieldSpec::String)
        .field("vf", FieldSpec::vector(FieldSpec::F32))
        .field("rv", FieldSpec::rvec(FieldSpec::I32))
        .field("vv", FieldSpec::vector(FieldSpec::vector(FieldSpec::I16)))
        .field("vs", FieldSpec::vector(FieldSpec::String))
        .field("arr", FieldSpec::array(3, FieldSpec::F32))
        .field("av", FieldSpec::array(2, FieldSpec::vector(FieldSpec::I32)))
        .field("opt", FieldSpec::optional(FieldSpec::F64))
        .field("optstr", FieldSpec::optional(FieldSpec::String))
        .field("pr", FieldSpec::pair(FieldSpec::I32, FieldSpec::String))
        .field(
            "tp",
            FieldSpec::tuple(vec![FieldSpec::I8, FieldSpec::F64, FieldSpec::String]),
        )
        .field("point", point.clone())
        .field("points", FieldSpec::vector(point.clone()))
        .field("untyped", untyped)
        .field("optrec", FieldSpec::optional(point))
        .field(
            "empty_rec",
            FieldSpec::untyped_record(Vec::<(&str, FieldSpec)>::new()),
        )
}

fn fill_all_types_row(i: usize) -> Vec<EntryValue> {
    let ii = i as i64;
    let letter = char::from(b'a' + (i % 26) as u8);
    let s = if i.is_multiple_of(5) {
        format!("café_{i}")
    } else {
        letter.to_string().repeat(i % 4)
    };
    let vf: Vec<f32> = (0..i % 4).map(|k| i as f32 + 0.25 * k as f32).collect();
    let rv: Vec<i32> = (0..i % 3).map(|k| (10 * i + k) as i32).collect();
    let vv: Vec<Vec<i16>> = (0..i % 3)
        .map(|k| (0..=k).map(|m| (i * 100 + 10 * k + m) as i16).collect())
        .collect();
    let vs: Vec<String> = (0..i % 3).map(|k| format!("e{i}_{k}")).collect();
    let arr = EntryValue::List(vec![
        EntryValue::F32(i as f32),
        EntryValue::F32(i as f32 + 0.5),
        EntryValue::F32(-(i as f32)),
    ]);
    let av = EntryValue::List(vec![
        EntryValue::from(vec![i as i32; i % 2]),
        EntryValue::from(vec![-(i as i32); i % 3]),
    ]);
    let opt: Option<f64> = (i % 2 == 1).then_some(i as f64 * 1.25);
    let optstr: Option<String> = (i % 4 == 1).then(|| format!("o{i}"));
    let pr = EntryValue::Record(vec![
        EntryValue::I32(i as i32),
        EntryValue::from(format!("p{i}")),
    ]);
    let tp = EntryValue::Record(vec![
        EntryValue::I8(i as i8),
        EntryValue::F64(-1.5 * i as f64),
        EntryValue::from("t".repeat(i % 3)),
    ]);
    let point = EntryValue::Record(vec![
        EntryValue::F32(i as f32),
        EntryValue::F64(-(i as f64)),
        EntryValue::from(format!("pt{i}")),
    ]);
    let points = EntryValue::List(
        (0..i % 3)
            .map(|k| {
                EntryValue::Record(vec![
                    EntryValue::F32(k as f32),
                    EntryValue::F64(i as f64),
                    EntryValue::from("q".repeat(k)),
                ])
            })
            .collect(),
    );
    let untyped = EntryValue::Record(vec![
        EntryValue::I32(i as i32 * 3),
        EntryValue::from(format!("u{i}")),
    ]);
    let optrec = EntryValue::Option(i.is_multiple_of(3).then(|| {
        Box::new(EntryValue::Record(vec![
            EntryValue::F32(-(i as f32)),
            EntryValue::F64(i as f64 * 2.0),
            EntryValue::from("ok"),
        ]))
    }));
    let empty_rec = EntryValue::Record(vec![]);
    vec![
        EntryValue::Bool(i.is_multiple_of(3)),
        EntryValue::Char(('a' as i8) + (i % 26) as i8),
        EntryValue::Byte((i & 0xFF) as u8),
        EntryValue::I8(i as i8 - 15),
        EntryValue::U8(200 + i as u8),
        EntryValue::I16(-1000 * i as i16),
        EntryValue::U16(60000 + i as u16),
        EntryValue::I32(-100_000 * i as i32),
        EntryValue::U32(4_000_000_000 + i as u32),
        EntryValue::I64(-(1i64 << 40) * ii),
        EntryValue::U64((1u64 << 63) + i as u64),
        EntryValue::F32(i as f32 * 0.5),
        EntryValue::F64(i as f64 / 4.0),
        EntryValue::String(s),
        EntryValue::from(vf),
        EntryValue::from(rv),
        EntryValue::from(vv),
        EntryValue::from(vs),
        arr,
        av,
        EntryValue::from(opt),
        EntryValue::from(optstr),
        pr,
        tp,
        point,
        points,
        untyped,
        optrec,
        empty_rec,
    ]
}

fn check_all_types<S: hep_root::ByteSource>(
    file: &RootFile<S>,
    nt: &hep_root::RNTuple,
    first: u64,
    last: u64,
) {
    let range: Vec<i128> = (first as i128..last as i128).collect();
    let n = range.len();
    let r = |name: &str| {
        file.read_field(nt, name, first, last)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
    };
    let each = |f: &dyn Fn(i128) -> i128| range.iter().map(|&i| f(i)).collect::<Vec<_>>();

    assert_eq!(
        int_col(&r("b"), Kind::Bool),
        each(&|i| (i % 3 == 0) as i128)
    );
    assert_eq!(int_col(&r("c"), Kind::I8), each(&|i| 'a' as i128 + i % 26));
    assert_eq!(int_col(&r("by"), Kind::U8), each(&|i| i & 0xFF));
    assert_eq!(int_col(&r("i8"), Kind::I8), each(&|i| i - 15));
    assert_eq!(int_col(&r("u8"), Kind::U8), each(&|i| 200 + i));
    assert_eq!(int_col(&r("i16"), Kind::I16), each(&|i| -1000 * i));
    assert_eq!(int_col(&r("u16"), Kind::U16), each(&|i| 60000 + i));
    assert_eq!(int_col(&r("i32"), Kind::I32), each(&|i| -100_000 * i));
    assert_eq!(int_col(&r("u32"), Kind::U32), each(&|i| 4_000_000_000 + i));
    assert_eq!(int_col(&r("i64"), Kind::I64), each(&|i| -(1i128 << 40) * i));
    assert_eq!(int_col(&r("u64"), Kind::U64), each(&|i| (1i128 << 63) + i));
    assert_eq!(
        float_col(&r("f"), Kind::F32),
        range.iter().map(|&i| i as f64 * 0.5).collect::<Vec<_>>()
    );
    assert_eq!(
        float_col(&r("d"), Kind::F64),
        range.iter().map(|&i| i as f64 / 4.0).collect::<Vec<_>>()
    );
    assert_eq!(
        strings(&r("s")),
        range
            .iter()
            .map(|&i| if i % 5 == 0 {
                format!("café_{i}")
            } else {
                char::from(b'a' + (i % 26) as u8)
                    .to_string()
                    .repeat((i % 4) as usize)
            })
            .collect::<Vec<_>>()
    );

    let vf = r("vf");
    let (sizes, items) = collection(&vf);
    assert_eq!(
        sizes,
        range.iter().map(|&i| (i % 4) as u64).collect::<Vec<_>>()
    );
    assert_eq!(
        float_col(items, Kind::F32),
        range
            .iter()
            .flat_map(|&i| (0..i % 4).map(move |k| i as f64 + 0.25 * k as f64))
            .collect::<Vec<_>>()
    );

    let rv = r("rv");
    let (sizes, items) = collection(&rv);
    assert_eq!(
        sizes,
        range.iter().map(|&i| (i % 3) as u64).collect::<Vec<_>>()
    );
    assert_eq!(
        int_col(items, Kind::I32),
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
    assert_eq!(
        int_col(items, Kind::I16),
        range
            .iter()
            .flat_map(|&i| (0..i % 3).flat_map(move |k| (0..=k).map(move |m| i * 100 + 10 * k + m)))
            .collect::<Vec<_>>()
    );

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
        float_col(&items, Kind::F32),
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
    assert_eq!(
        int_col(items, Kind::I32),
        range
            .iter()
            .flat_map(|&i| std::iter::repeat_n(i, (i % 2) as usize)
                .chain(std::iter::repeat_n(-i, (i % 3) as usize)))
            .collect::<Vec<_>>()
    );

    let FieldData::Optional { valid, items } = r("opt") else {
        panic!("opt")
    };
    assert_eq!(valid, range.iter().map(|&i| i % 2 == 1).collect::<Vec<_>>());
    assert_eq!(
        float_col(&items, Kind::F64),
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

    let pr = r("pr");
    assert_eq!(int_col(member(&pr, "_0"), Kind::I32), range);
    assert_eq!(
        strings(member(&pr, "_1")),
        range.iter().map(|i| format!("p{i}")).collect::<Vec<_>>()
    );

    let tp = r("tp");
    assert_eq!(int_col(member(&tp, "_0"), Kind::I8), range);
    assert_eq!(
        float_col(member(&tp, "_1"), Kind::F64),
        range.iter().map(|&i| -1.5 * i as f64).collect::<Vec<_>>()
    );
    assert_eq!(
        strings(member(&tp, "_2")),
        range
            .iter()
            .map(|&i| "t".repeat((i % 3) as usize))
            .collect::<Vec<_>>()
    );

    let point = r("point");
    assert_eq!(
        float_col(member(&point, "x"), Kind::F32),
        range.iter().map(|&i| i as f64).collect::<Vec<_>>()
    );
    assert_eq!(
        float_col(member(&point, "y"), Kind::F64),
        range.iter().map(|&i| -(i as f64)).collect::<Vec<_>>()
    );
    assert_eq!(
        strings(member(&point, "label")),
        range.iter().map(|i| format!("pt{i}")).collect::<Vec<_>>()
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
        float_col(member(items, "x"), Kind::F32),
        pairs.iter().map(|&(_, k)| k as f64).collect::<Vec<_>>()
    );
    assert_eq!(
        float_col(member(items, "y"), Kind::F64),
        pairs.iter().map(|&(i, _)| i as f64).collect::<Vec<_>>()
    );
    assert_eq!(
        strings(member(items, "label")),
        pairs
            .iter()
            .map(|&(_, k)| "q".repeat(k as usize))
            .collect::<Vec<_>>()
    );

    let untyped = r("untyped");
    assert_eq!(int_col(member(&untyped, "id"), Kind::I32), each(&|i| i * 3));
    assert_eq!(
        strings(member(&untyped, "tag")),
        range.iter().map(|i| format!("u{i}")).collect::<Vec<_>>()
    );

    let FieldData::Optional { valid, items } = r("optrec") else {
        panic!("optrec")
    };
    assert_eq!(valid, range.iter().map(|&i| i % 3 == 0).collect::<Vec<_>>());
    assert_eq!(
        float_col(member(&items, "x"), Kind::F32),
        range
            .iter()
            .filter(|&&i| i % 3 == 0)
            .map(|&i| -(i as f64))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        float_col(member(&items, "y"), Kind::F64),
        range
            .iter()
            .filter(|&&i| i % 3 == 0)
            .map(|&i| i as f64 * 2.0)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        strings(member(&items, "label")),
        vec!["ok".to_string(); valid.iter().filter(|&&v| v).count()]
    );

    assert_eq!(
        r("empty_rec"),
        FieldData::Record {
            len: n,
            fields: vec![]
        }
    );
}

#[test]
fn writer_all_field_types_multi_page_multi_cluster_group_and_batch_roundtrip() {
    let schema = all_types_schema();
    let options = RNTupleWriteOptions::default()
        .with_compression(Compression::Zstd(5))
        .with_page_size(32)
        .with_cluster_entries(10)
        .with_checksums(true);
    let mut writer = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "all_types.root",
        "events",
        schema.clone(),
        options,
    )
    .unwrap();
    for i in 0..30 {
        writer.fill(&fill_all_types_row(i)).unwrap();
        if i == 19 {
            writer.commit_cluster_group().unwrap();
        }
    }
    assert_eq!(writer.entries(), 30);
    let bytes = writer.finish().unwrap().into_inner();

    let file = open_bytes(bytes);
    let nt = file.rntuple_at("events").unwrap();
    assert_eq!(
        (nt.name.as_str(), nt.description.as_str(), nt.entries),
        ("events", "all Format 1.0 field types", 30)
    );
    assert_eq!(nt.anchor.version, [1, 0, 0, 0]);
    assert!(nt.writer.starts_with("hep-root "));
    // 3 clusters of 10 entries across 2 cluster groups: [0, 0, 1]
    let layout: Vec<(u64, u64, usize)> = nt
        .clusters
        .iter()
        .map(|c| (c.first_entry, c.entries, c.group))
        .collect();
    assert_eq!(layout, [(0, 10, 0), (10, 10, 0), (20, 10, 1)]);
    // Small page_size = 32 forces multiple pages per cluster for i64 (80 bytes > 32).
    let i64_col = nt.field("i64").unwrap().columns[0];
    assert!(nt.clusters[0].pages(i64_col).len() >= 3);
    assert_eq!(nt.clusters[0].compression(i64_col), 505);

    for (first, last) in [(0, 30), (0, 10), (7, 23), (13, 14), (29, 30), (5, 5)] {
        check_all_types(&file, &nt, first, last);
    }

    // Round-trip directly via FieldData -> fill_batch with different cluster/page settings!
    let top_names: Vec<String> = schema.fields.iter().map(|(n, _)| n.clone()).collect();
    let batch: Vec<FieldData> = top_names
        .iter()
        .map(|name| file.read_field(&nt, name, 0, 30).unwrap())
        .collect();

    let opts2 = RNTupleWriteOptions::default()
        .with_compression(Compression::Lz4(4))
        .with_page_size(24)
        .with_cluster_entries(7);
    let mut w2 = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "batch.root",
        "events",
        schema,
        opts2,
    )
    .unwrap();
    w2.fill_batch(&batch).unwrap();
    let bytes2 = w2.finish().unwrap().into_inner();
    let file2 = open_bytes(bytes2);
    let nt2 = file2.rntuple_at("events").unwrap();
    assert_eq!(nt2.entries, 30);
    assert_eq!(
        nt2.clusters.iter().map(|c| c.entries).collect::<Vec<_>>(),
        [7, 7, 7, 7, 2]
    );
    for (name, expected_data) in top_names.iter().zip(&batch) {
        assert_eq!(
            &file2.read_field(&nt2, name, 0, 30).unwrap(),
            expected_data,
            "batch roundtrip {name}"
        );
    }
}

#[test]
fn writer_all_encodings_plain_default_and_explicit() {
    use ColumnEncoding::{Default as Def, Explicit, Plain};
    use ColumnType::*;

    let schema = RNTupleSchema::new()
        .field("i16_plain", FieldSpec::I16.with_encoding(Plain))
        .field("i16_def", FieldSpec::I16.with_encoding(Def))
        .field("u16_plain", FieldSpec::U16.with_encoding(Plain))
        .field("u16_def", FieldSpec::U16.with_encoding(Def))
        .field("i32_plain", FieldSpec::I32.with_encoding(Plain))
        .field("i32_def", FieldSpec::I32.with_encoding(Def))
        .field("u32_plain", FieldSpec::U32.with_encoding(Plain))
        .field("u32_def", FieldSpec::U32.with_encoding(Def))
        .field("i64_plain", FieldSpec::I64.with_encoding(Plain))
        .field("i64_def", FieldSpec::I64.with_encoding(Def))
        .field("u64_plain", FieldSpec::U64.with_encoding(Plain))
        .field("u64_def", FieldSpec::U64.with_encoding(Def))
        .field("f32_plain", FieldSpec::F32.with_encoding(Plain))
        .field("f32_def", FieldSpec::F32.with_encoding(Def))
        .field("f64_plain", FieldSpec::F64.with_encoding(Plain))
        .field("f64_def", FieldSpec::F64.with_encoding(Def))
        .field(
            "f64_as_f32",
            FieldSpec::F64.with_encoding(Explicit(SplitReal32)),
        )
        .field(
            "v_idx32",
            FieldSpec::vector(FieldSpec::I32.with_encoding(Plain)).with_encoding(Explicit(Index32)),
        )
        .field(
            "v_sidx32",
            FieldSpec::vector(FieldSpec::I32).with_encoding(Explicit(SplitIndex32)),
        )
        .field(
            "v_idx64",
            FieldSpec::vector(FieldSpec::F32).with_encoding(Explicit(Index64)),
        )
        .field(
            "v_sidx64",
            FieldSpec::vector(FieldSpec::F32).with_encoding(Explicit(SplitIndex64)),
        )
        .field(
            "s_sidx32",
            FieldSpec::String.with_encoding(Explicit(SplitIndex32)),
        )
        .field(
            "opt_idx32",
            FieldSpec::optional(FieldSpec::I64).with_encoding(Explicit(Index32)),
        );

    let options = RNTupleWriteOptions::default()
        .with_page_size(24)
        .with_cluster_entries(15);
    let mut w = RNTupleFileWriter::new(Cursor::new(Vec::new()), "enc.root", "enc", schema, options)
        .unwrap();

    for i in 0..35usize {
        let sign = if i % 2 == 1 { -1 } else { 1 };
        let i16v = if i == 0 {
            i16::MIN
        } else if i == 1 {
            i16::MAX
        } else {
            sign as i16 * i as i16 * 100
        };
        let i32v = if i == 0 {
            i32::MIN
        } else if i == 1 {
            i32::MAX
        } else {
            sign * i as i32 * 1000
        };
        let i64v = if i == 0 {
            i64::MIN
        } else if i == 1 {
            i64::MAX
        } else {
            sign as i64 * (1 << 50) * i as i64
        };
        let u64v = if i == 0 {
            u64::MAX
        } else {
            (1u64 << 62) + i as u64
        };
        let f32v = if i == 0 {
            -0.0f32
        } else if i == 1 {
            f32::INFINITY
        } else {
            sign as f32 * i as f32 * 0.125
        };
        let f64v = if i == 0 {
            -0.0f64
        } else if i == 1 {
            f64::NEG_INFINITY
        } else {
            sign as f64 * i as f64 / 3.0
        };
        let f64_narrow = sign as f64 * i as f64 * 0.25;
        let vi: Vec<i32> = (0..i % 5).map(|k| (i * 10 + k) as i32).collect();
        let vf: Vec<f32> = (0..i % 4).map(|k| i as f32 + 0.5 * k as f32).collect();
        let opt = (i % 3 == 0).then_some(i64v);
        w.fill(&[
            EntryValue::I16(i16v),
            EntryValue::I16(i16v),
            EntryValue::U16(65535 - i as u16),
            EntryValue::U16(65535 - i as u16),
            EntryValue::I32(i32v),
            EntryValue::I32(i32v),
            EntryValue::U32(u32::MAX - i as u32),
            EntryValue::U32(u32::MAX - i as u32),
            EntryValue::I64(i64v),
            EntryValue::I64(i64v),
            EntryValue::U64(u64v),
            EntryValue::U64(u64v),
            EntryValue::F32(f32v),
            EntryValue::F32(f32v),
            EntryValue::F64(f64v),
            EntryValue::F64(f64v),
            EntryValue::F64(f64_narrow),
            EntryValue::from(vi.clone()),
            EntryValue::from(vi),
            EntryValue::from(vf.clone()),
            EntryValue::from(vf),
            EntryValue::from("x".repeat(i % 6)),
            EntryValue::from(opt),
        ])
        .unwrap();
    }
    let bytes = w.finish().unwrap().into_inner();
    let file = open_bytes(bytes);
    let nt = file.rntuple_at("enc").unwrap();
    assert_eq!(nt.entries, 35);

    let col_type = |path: &str| nt.columns[nt.field(path).unwrap().columns[0]].column_type;
    for (path, expected_ct) in [
        ("i16_plain", Int16),
        ("i16_def", SplitInt16),
        ("u16_plain", UInt16),
        ("u16_def", SplitUInt16),
        ("i32_plain", Int32),
        ("i32_def", SplitInt32),
        ("u32_plain", UInt32),
        ("u32_def", SplitUInt32),
        ("i64_plain", Int64),
        ("i64_def", SplitInt64),
        ("u64_plain", UInt64),
        ("u64_def", SplitUInt64),
        ("f32_plain", Real32),
        ("f32_def", SplitReal32),
        ("f64_plain", Real64),
        ("f64_def", SplitReal64),
        ("f64_as_f32", SplitReal32),
        ("v_idx32", Index32),
        ("v_idx32._0", Int32),
        ("v_sidx32", SplitIndex32),
        ("v_sidx32._0", SplitInt32),
        ("v_idx64", Index64),
        ("v_sidx64", SplitIndex64),
        ("s_sidx32", SplitIndex32),
        ("opt_idx32", Index32),
    ] {
        assert_eq!(col_type(path), expected_ct, "{path}");
    }

    // Plain and split columns decode identically.
    for (a, b) in [
        ("i16_plain", "i16_def"),
        ("u16_plain", "u16_def"),
        ("i32_plain", "i32_def"),
        ("u32_plain", "u32_def"),
        ("i64_plain", "i64_def"),
        ("u64_plain", "u64_def"),
        ("f32_plain", "f32_def"),
        ("f64_plain", "f64_def"),
        ("v_idx32", "v_sidx32"),
        ("v_idx64", "v_sidx64"),
    ] {
        assert_eq!(
            file.read_field(&nt, a, 0, 35).unwrap(),
            file.read_field(&nt, b, 0, 35).unwrap(),
            "{a} vs {b}"
        );
    }
    assert_eq!(
        float_col(
            &file.read_field(&nt, "f64_as_f32", 0, 35).unwrap(),
            Kind::F64
        ),
        (0..35)
            .map(|i| if i % 2 == 1 { -1.0 } else { 1.0 } * i as f64 * 0.25)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        strings(&file.read_field(&nt, "s_sidx32", 0, 35).unwrap()),
        (0..35).map(|i| "x".repeat(i % 6)).collect::<Vec<_>>()
    );
}

#[test]
fn writer_all_codecs_checksum_modes_and_deterministic_output() {
    let schema = RNTupleSchema::new()
        .field("n", FieldSpec::I32)
        .field("x", FieldSpec::F64)
        .field("v", FieldSpec::vector(FieldSpec::I16))
        .field("s", FieldSpec::String);

    for (compression, setting) in [
        (Compression::None, 0u32),
        (Compression::Zlib(1), 101),
        (Compression::Zlib(6), 106),
        (Compression::Lz4(4), 404),
        (Compression::Zstd(1), 501),
        (Compression::Zstd(5), 505),
    ] {
        for checksums in [true, false] {
            let options = RNTupleWriteOptions::default()
                .with_compression(compression)
                .with_checksums(checksums)
                .with_page_size(512)
                .with_time(1_795_700_525)
                .with_uuid([0x42; 16]);
            let write_once = || {
                let mut w = RNTupleFileWriter::new(
                    Cursor::new(Vec::new()),
                    "codec.root",
                    "nt",
                    schema.clone(),
                    options.clone(),
                )
                .unwrap();
                for i in 0..300 {
                    let v: Vec<i16> = vec![(i % 50) as i16; i % 7];
                    w.fill(&[
                        EntryValue::I32(i as i32 * i as i32),
                        EntryValue::F64(i as f64 * 0.1),
                        EntryValue::from(v),
                        EntryValue::from(format!("row_{:03}", i % 20)),
                    ])
                    .unwrap();
                }
                w.finish().unwrap().into_inner()
            };
            let bytes = write_once();
            // Deterministic when time + uuid are fixed.
            assert_eq!(
                bytes,
                write_once(),
                "{compression:?} checksums={checksums} non-deterministic"
            );

            let file = open_bytes(bytes.clone());
            let nt = file.rntuple_at("nt").unwrap();
            assert_eq!(nt.entries, 300);
            let n_col = nt.field("n").unwrap().columns[0];
            assert_eq!(nt.clusters[0].compression(n_col), setting);
            assert!(nt.clusters[0]
                .pages(n_col)
                .iter()
                .all(|p| p.checksum == checksums));
            assert_eq!(
                int_col(&file.read_field(&nt, "n", 0, 300).unwrap(), Kind::I32),
                (0..300).map(|i| i * i).collect::<Vec<i128>>()
            );
            assert_eq!(
                float_col(&file.read_field(&nt, "x", 0, 300).unwrap(), Kind::F64),
                (0..300).map(|i| i as f64 * 0.1).collect::<Vec<_>>()
            );
            let v_data = file.read_field(&nt, "v", 0, 300).unwrap();
            let (sizes, items) = collection(&v_data);
            assert_eq!(sizes, (0..300).map(|i| i % 7).collect::<Vec<u64>>());
            assert_eq!(
                int_col(items, Kind::I16),
                (0..300)
                    .flat_map(|i| std::iter::repeat_n((i % 50) as i128, i % 7))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                strings(&file.read_field(&nt, "s", 0, 300).unwrap()),
                (0..300)
                    .map(|i| format!("row_{:03}", i % 20))
                    .collect::<Vec<_>>()
            );

            // Corrupting a page byte fails checksum verification when checksums == true.
            if checksums {
                let page = nt.clusters[0].pages(n_col)[0];
                let mut corrupt = bytes;
                corrupt[page.locator.offset as usize] ^= 0xFF;
                let cf = open_bytes(corrupt);
                let cnt = cf.rntuple_at("nt").unwrap();
                assert!(matches!(
                    cf.read_field(&cnt, "n", 0, 300),
                    Err(Error::Format { message, .. }) if message.contains("checksum")
                ));
            }
        }
    }
}

#[test]
fn writer_empty_rntuple_and_zero_item_clusters() {
    let schema = RNTupleSchema::new()
        .field("a", FieldSpec::I32)
        .field("v", FieldSpec::vector(FieldSpec::F32))
        .field("s", FieldSpec::String)
        .field("opt", FieldSpec::optional(FieldSpec::I64));

    // 1. 0-entry RNTuple
    let w = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "empty.root",
        "empty",
        schema.clone(),
        RNTupleWriteOptions::default(),
    )
    .unwrap();
    let bytes = w.finish().unwrap().into_inner();
    let file = open_bytes(bytes);
    let nt = file.rntuple_at("empty").unwrap();
    assert_eq!(nt.entries, 0);
    assert!(nt.clusters.is_empty());
    assert_eq!(file.read_field(&nt, "a", 0, 0).unwrap().len(), 0);
    assert!(
        matches!(file.read_field(&nt, "v", 0, 0).unwrap(), FieldData::Collection { offsets, .. } if offsets == [0])
    );
    assert!(
        matches!(file.read_field(&nt, "s", 0, 0).unwrap(), FieldData::Strings { offsets, .. } if offsets == [0])
    );
    assert!(
        matches!(file.read_field(&nt, "opt", 0, 0).unwrap(), FieldData::Optional { valid, .. } if valid.is_empty())
    );

    // 2. Cluster 0 has only empty vectors/strings/None optionals; Cluster 1 has non-empty items.
    let mut w = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "sparse.root",
        "sparse",
        schema,
        RNTupleWriteOptions::default().with_compression(Compression::Zlib(4)),
    )
    .unwrap();
    for i in 0..5 {
        w.fill(&[
            EntryValue::I32(i),
            EntryValue::List(vec![]),
            EntryValue::from(""),
            EntryValue::Option(None),
        ])
        .unwrap();
    }
    w.commit_cluster().unwrap();
    // Redundant commit_cluster is a safe no-op.
    w.commit_cluster().unwrap();
    for i in 5..10 {
        w.fill(&[
            EntryValue::I32(i),
            EntryValue::from(vec![i as f32, i as f32 + 0.5]),
            EntryValue::from(format!("s{i}")),
            EntryValue::Option(Some(Box::new(EntryValue::I64(i as i64 * 10)))),
        ])
        .unwrap();
    }
    let bytes = w.finish().unwrap().into_inner();
    let file = open_bytes(bytes);
    let nt = file.rntuple_at("sparse").unwrap();
    assert_eq!((nt.entries, nt.clusters.len()), (10, 2));
    let v_item_col = nt.field("v._0").unwrap().columns[0];
    assert!(nt.clusters[0].pages(v_item_col).is_empty());
    assert!(!nt.clusters[1].pages(v_item_col).is_empty());

    let v_data = file.read_field(&nt, "v", 0, 10).unwrap();
    let (sizes, items) = collection(&v_data);
    assert_eq!(sizes, [0, 0, 0, 0, 0, 2, 2, 2, 2, 2]);
    assert_eq!(
        float_col(items, Kind::F32),
        [5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5]
    );
    assert_eq!(
        strings(&file.read_field(&nt, "s", 0, 10).unwrap()),
        ["", "", "", "", "", "s5", "s6", "s7", "s8", "s9"]
    );
    let FieldData::Optional { valid, items } = file.read_field(&nt, "opt", 0, 10).unwrap() else {
        panic!("opt")
    };
    assert_eq!(
        valid,
        [false, false, false, false, false, true, true, true, true, true]
    );
    assert_eq!(int_col(&items, Kind::I64), [50, 60, 70, 80, 90]);
}

#[test]
fn writer_roundtrips_real_root638_types_fixture_via_fill_batch() {
    let src_file =
        RootFile::open(LocalFile::open(fixture_path("rntuple_types.root")).unwrap()).unwrap();
    let src_nt = src_file.rntuple_at("types").unwrap();

    let point = FieldSpec::record(
        "Point",
        vec![
            ("x", FieldSpec::F32),
            ("y", FieldSpec::F64),
            ("label", FieldSpec::String),
        ],
    );
    let schema = RNTupleSchema::new()
        .field("b", FieldSpec::Bool)
        .field("c", FieldSpec::Char)
        .field("i8", FieldSpec::I8)
        .field("u8", FieldSpec::U8)
        .field("i16", FieldSpec::I16)
        .field("u16", FieldSpec::U16)
        .field("i32", FieldSpec::I32)
        .field("u32", FieldSpec::U32)
        .field("i64", FieldSpec::I64)
        .field("u64", FieldSpec::U64)
        .field("f", FieldSpec::F32)
        .field("d", FieldSpec::F64)
        .field("by", FieldSpec::Byte)
        .field("s", FieldSpec::String)
        .field("vf", FieldSpec::vector(FieldSpec::F32))
        .field("rv", FieldSpec::rvec(FieldSpec::I32))
        .field("vv", FieldSpec::vector(FieldSpec::vector(FieldSpec::I16)))
        .field("vs", FieldSpec::vector(FieldSpec::String))
        .field("arr", FieldSpec::array(3, FieldSpec::F32))
        .field("av", FieldSpec::array(2, FieldSpec::vector(FieldSpec::I32)))
        .field("pr", FieldSpec::pair(FieldSpec::I32, FieldSpec::String))
        .field(
            "tp",
            FieldSpec::tuple(vec![FieldSpec::I8, FieldSpec::F64, FieldSpec::String]),
        )
        .field("opt", FieldSpec::optional(FieldSpec::F64))
        .field("optstr", FieldSpec::optional(FieldSpec::String))
        .field("point", point.clone())
        .field(
            "empty",
            FieldSpec::record("Empty", Vec::<(&str, FieldSpec)>::new()),
        )
        .field("points", FieldSpec::vector(point));

    let names: Vec<String> = schema.fields.iter().map(|(n, _)| n.clone()).collect();
    let original: Vec<FieldData> = names
        .iter()
        .map(|n| src_file.read_field(&src_nt, n, 0, src_nt.entries).unwrap())
        .collect();

    let opts = RNTupleWriteOptions::default()
        .with_compression(Compression::Zstd(5))
        .with_page_size(48)
        .with_cluster_entries(10);
    let mut w =
        RNTupleFileWriter::new(Cursor::new(Vec::new()), "rt.root", "types", schema, opts).unwrap();
    w.fill_batch(&original).unwrap();
    let bytes = w.finish().unwrap().into_inner();

    let dst_file = open_bytes(bytes);
    let dst_nt = dst_file.rntuple_at("types").unwrap();
    assert_eq!(dst_nt.entries, src_nt.entries);
    for (name, orig) in names.iter().zip(&original) {
        let got = dst_file
            .read_field(&dst_nt, name, 0, dst_nt.entries)
            .unwrap();
        assert_eq!(&got, orig, "fixture roundtrip mismatch on {name}");
    }
}

#[test]
fn writer_validates_schema_options_and_is_atomic_on_bad_entries() {
    let mk = |name: &str, schema: RNTupleSchema, opts: RNTupleWriteOptions| {
        RNTupleFileWriter::new(Cursor::new(Vec::new()), "bad.root", name, schema, opts)
    };
    let simple = RNTupleSchema::new().field("x", FieldSpec::I32);

    assert!(matches!(
        mk("", simple.clone(), RNTupleWriteOptions::default()),
        Err(WriteError::Invalid(_))
    ));
    assert!(matches!(
        mk("a/b", simple.clone(), RNTupleWriteOptions::default()),
        Err(WriteError::Invalid(_))
    ));
    assert!(matches!(
        mk(
            "ok",
            RNTupleSchema::new().field("", FieldSpec::I32),
            RNTupleWriteOptions::default()
        ),
        Err(WriteError::Invalid(_))
    ));
    assert!(matches!(
        mk(
            "ok",
            RNTupleSchema::new().field("a.b", FieldSpec::I32),
            RNTupleWriteOptions::default()
        ),
        Err(WriteError::Invalid(_))
    ));
    assert!(matches!(
        mk(
            "ok",
            RNTupleSchema::new()
                .field("x", FieldSpec::I32)
                .field("x", FieldSpec::F32),
            RNTupleWriteOptions::default()
        ),
        Err(WriteError::Invalid(_))
    ));
    assert!(matches!(
        mk(
            "ok",
            RNTupleSchema::new().field("a", FieldSpec::array(0, FieldSpec::I32)),
            RNTupleWriteOptions::default()
        ),
        Err(WriteError::Invalid(_))
    ));
    assert!(matches!(
        mk(
            "ok",
            RNTupleSchema::new().field(
                "o",
                FieldSpec::optional(FieldSpec::untyped_record(vec![("a", FieldSpec::I32)]))
            ),
            RNTupleWriteOptions::default()
        ),
        Err(WriteError::Invalid(_))
    ));
    assert!(matches!(
        mk(
            "ok",
            RNTupleSchema::new().field(
                "x",
                FieldSpec::I32.with_encoding(ColumnEncoding::Explicit(ColumnType::Real32))
            ),
            RNTupleWriteOptions::default()
        ),
        Err(WriteError::Invalid(_))
    ));
    assert!(matches!(
        mk(
            "ok",
            RNTupleSchema::new().field(
                "v",
                FieldSpec::vector(FieldSpec::I32)
                    .with_encoding(ColumnEncoding::Explicit(ColumnType::Int32))
            ),
            RNTupleWriteOptions::default()
        ),
        Err(WriteError::Invalid(_))
    ));
    assert!(matches!(
        mk(
            "ok",
            simple.clone(),
            RNTupleWriteOptions::default().with_page_size(0)
        ),
        Err(WriteError::Invalid(_))
    ));
    assert!(matches!(
        mk(
            "ok",
            simple.clone(),
            RNTupleWriteOptions::default().with_compression(Compression::Zlib(0))
        ),
        Err(WriteError::Invalid(_))
    ));
    assert!(matches!(
        mk(
            "ok",
            simple.clone(),
            RNTupleWriteOptions::default().with_compression(Compression::Zstd(23))
        ),
        Err(WriteError::Invalid(_))
    ));

    // Depth exceeding MAX_FIELD_DEPTH rejected.
    let mut deep = FieldSpec::I32;
    for _ in 0..MAX_FIELD_DEPTH {
        deep = FieldSpec::vector(deep);
    }
    assert!(matches!(
        mk(
            "ok",
            RNTupleSchema::new().field("d", deep),
            RNTupleWriteOptions::default()
        ),
        Err(WriteError::Invalid(_))
    ));

    // Atomic rejection on bad row / bad batch: valid rows before and after still succeed cleanly!
    let schema = RNTupleSchema::new()
        .field(
            "x",
            FieldSpec::I32.with_encoding(ColumnEncoding::Explicit(ColumnType::Int16)),
        )
        .field("a", FieldSpec::array(2, FieldSpec::F32));
    let mut w = mk("atomic", schema, RNTupleWriteOptions::default()).unwrap();
    w.fill(&[
        EntryValue::I32(10),
        EntryValue::List(vec![EntryValue::F32(1.0), EntryValue::F32(2.0)]),
    ])
    .unwrap();
    // Out-of-range for Int16 column
    assert!(matches!(
        w.fill(&[
            EntryValue::I32(100_000),
            EntryValue::List(vec![EntryValue::F32(1.0), EntryValue::F32(2.0)])
        ]),
        Err(WriteError::Invalid(_))
    ));
    // Wrong array length
    assert!(matches!(
        w.fill(&[
            EntryValue::I32(20),
            EntryValue::List(vec![EntryValue::F32(1.0)])
        ]),
        Err(WriteError::Invalid(_))
    ));
    // Wrong type
    assert!(matches!(
        w.fill(&[
            EntryValue::F32(1.0),
            EntryValue::List(vec![EntryValue::F32(1.0), EntryValue::F32(2.0)])
        ]),
        Err(WriteError::Invalid(_))
    ));
    // Bad batch (non-matching lengths)
    let good_x = FieldData::Values(Values {
        kind: Kind::I32,
        bytes: 30i32.to_le_bytes().to_vec(),
        counts: None,
    });
    let bad_a = FieldData::Array {
        size: 2,
        items: Box::new(FieldData::Values(Values {
            kind: Kind::F32,
            bytes: vec![],
            counts: None,
        })),
    };
    assert!(matches!(
        w.fill_batch(&[good_x, bad_a]),
        Err(WriteError::Invalid(_))
    ));

    // Writer is completely clean and only holds entry 0!
    assert_eq!(w.entries(), 1);
    w.fill(&[
        EntryValue::I32(-30),
        EntryValue::List(vec![EntryValue::F32(3.0), EntryValue::F32(4.0)]),
    ])
    .unwrap();
    let bytes = w.finish().unwrap().into_inner();
    let file = open_bytes(bytes);
    let nt = file.rntuple_at("atomic").unwrap();
    assert_eq!(nt.entries, 2);
    assert_eq!(
        int_col(&file.read_field(&nt, "x", 0, 2).unwrap(), Kind::I32),
        [10, -30]
    );
}

#[test]
fn writer_create_on_disk_roundtrips() {
    let path = std::env::temp_dir().join(format!("hep_root_ws4_disk_{}.root", std::process::id()));
    let schema = RNTupleSchema::new()
        .field("id", FieldSpec::U64)
        .field("v", FieldSpec::vector(FieldSpec::F32));
    let mut w = RNTupleFileWriter::create(
        &path,
        "disk_nt",
        schema,
        RNTupleWriteOptions::default().with_compression(Compression::Zstd(3)),
    )
    .unwrap();
    for i in 0..20u64 {
        w.fill(&[
            EntryValue::U64(i * 100),
            EntryValue::from(vec![i as f32; (i % 4) as usize]),
        ])
        .unwrap();
    }
    w.finish().unwrap();

    let file = RootFile::open(LocalFile::open(&path).unwrap()).unwrap();
    let nt = file.rntuple_at("disk_nt").unwrap();
    assert_eq!(nt.entries, 20);
    assert_eq!(
        int_col(&file.read_field(&nt, "id", 0, 20).unwrap(), Kind::U64),
        (0..20).map(|i| i * 100).collect::<Vec<i128>>()
    );
    let _ = std::fs::remove_file(&path);
}

/// Emit comprehensive test RNTuples into `/tmp/ws4_oracle` for cross-checking against real ROOT 6.38 and uproot.
#[test]
#[ignore]
fn generate_oracle_files() {
    let dir = std::path::PathBuf::from("/tmp/ws4_oracle");
    std::fs::create_dir_all(&dir).unwrap();

    // 1. All types (multi-page, multi-cluster, multi-cluster-group, Zstd)
    {
        let opts = RNTupleWriteOptions::default()
            .with_compression(Compression::Zstd(5))
            .with_page_size(32)
            .with_cluster_entries(10)
            .with_checksums(true);
        let mut w = RNTupleFileWriter::create(
            dir.join("all_types.root"),
            "events",
            all_types_schema(),
            opts,
        )
        .unwrap();
        for i in 0..30 {
            w.fill(&fill_all_types_row(i)).unwrap();
            if i == 19 {
                w.commit_cluster_group().unwrap();
            }
        }
        w.finish().unwrap();
    }

    // 2. All encodings (Plain, Default split/zigzag/delta, Index32, SplitIndex32, Index64, SplitIndex64)
    {
        use ColumnEncoding::{Default as Def, Explicit, Plain};
        use ColumnType::*;
        let schema = RNTupleSchema::new()
            .field("i16_plain", FieldSpec::I16.with_encoding(Plain))
            .field("i16_split", FieldSpec::I16.with_encoding(Def))
            .field("u16_plain", FieldSpec::U16.with_encoding(Plain))
            .field("u16_split", FieldSpec::U16.with_encoding(Def))
            .field("i32_plain", FieldSpec::I32.with_encoding(Plain))
            .field("i32_split", FieldSpec::I32.with_encoding(Def))
            .field("u32_plain", FieldSpec::U32.with_encoding(Plain))
            .field("u32_split", FieldSpec::U32.with_encoding(Def))
            .field("i64_plain", FieldSpec::I64.with_encoding(Plain))
            .field("i64_split", FieldSpec::I64.with_encoding(Def))
            .field("u64_plain", FieldSpec::U64.with_encoding(Plain))
            .field("u64_split", FieldSpec::U64.with_encoding(Def))
            .field("f32_plain", FieldSpec::F32.with_encoding(Plain))
            .field("f32_split", FieldSpec::F32.with_encoding(Def))
            .field("f64_plain", FieldSpec::F64.with_encoding(Plain))
            .field("f64_split", FieldSpec::F64.with_encoding(Def))
            .field(
                "f64_as_f32",
                FieldSpec::F64.with_encoding(Explicit(SplitReal32)),
            )
            .field(
                "v_idx32",
                FieldSpec::vector(FieldSpec::I32.with_encoding(Plain))
                    .with_encoding(Explicit(Index32)),
            )
            .field(
                "v_sidx32",
                FieldSpec::vector(FieldSpec::I32).with_encoding(Explicit(SplitIndex32)),
            )
            .field(
                "v_idx64",
                FieldSpec::vector(FieldSpec::F32).with_encoding(Explicit(Index64)),
            )
            .field(
                "v_sidx64",
                FieldSpec::vector(FieldSpec::F32).with_encoding(Explicit(SplitIndex64)),
            )
            .field(
                "s_sidx32",
                FieldSpec::String.with_encoding(Explicit(SplitIndex32)),
            )
            .field(
                "opt_idx32",
                FieldSpec::optional(FieldSpec::I64).with_encoding(Explicit(Index32)),
            );
        let opts = RNTupleWriteOptions::default()
            .with_page_size(32)
            .with_cluster_entries(15);
        let mut w =
            RNTupleFileWriter::create(dir.join("encodings.root"), "enc", schema, opts).unwrap();
        for i in 0..35usize {
            let sign = if i % 2 == 1 { -1 } else { 1 };
            let i16v = sign as i16 * i as i16 * 100;
            let i32v = sign * i as i32 * 1000;
            let i64v = sign as i64 * (1 << 45) * i as i64;
            let u64v = (1u64 << 62) + i as u64;
            let f32v = sign as f32 * i as f32 * 0.125;
            let f64v = sign as f64 * i as f64 / 3.0;
            let f64_narrow = sign as f64 * i as f64 * 0.25;
            let vi: Vec<i32> = (0..i % 5).map(|k| (i * 10 + k) as i32).collect();
            let vf: Vec<f32> = (0..i % 4).map(|k| i as f32 + 0.5 * k as f32).collect();
            let opt = (i % 3 == 0).then_some(i64v);
            w.fill(&[
                EntryValue::I16(i16v),
                EntryValue::I16(i16v),
                EntryValue::U16(65535 - i as u16),
                EntryValue::U16(65535 - i as u16),
                EntryValue::I32(i32v),
                EntryValue::I32(i32v),
                EntryValue::U32(4_000_000_000 + i as u32),
                EntryValue::U32(4_000_000_000 + i as u32),
                EntryValue::I64(i64v),
                EntryValue::I64(i64v),
                EntryValue::U64(u64v),
                EntryValue::U64(u64v),
                EntryValue::F32(f32v),
                EntryValue::F32(f32v),
                EntryValue::F64(f64v),
                EntryValue::F64(f64v),
                EntryValue::F64(f64_narrow),
                EntryValue::from(vi.clone()),
                EntryValue::from(vi),
                EntryValue::from(vf.clone()),
                EntryValue::from(vf),
                EntryValue::from("x".repeat(i % 6)),
                EntryValue::from(opt),
            ])
            .unwrap();
        }
        w.finish().unwrap();
    }

    // 3. All 4 codecs + nochecksums
    for (fname, comp, csum) in [
        ("codec_none.root", Compression::None, true),
        ("codec_zlib.root", Compression::Zlib(6), true),
        ("codec_lz4.root", Compression::Lz4(4), true),
        ("codec_zstd.root", Compression::Zstd(5), true),
        ("nochecksums.root", Compression::Zstd(5), false),
    ] {
        let schema = RNTupleSchema::new()
            .field("n", FieldSpec::I32)
            .field("x", FieldSpec::F64)
            .field("v", FieldSpec::vector(FieldSpec::I16))
            .field("s", FieldSpec::String);
        let opts = RNTupleWriteOptions::default()
            .with_compression(comp)
            .with_checksums(csum)
            .with_page_size(512)
            .with_cluster_entries(100);
        let mut w = RNTupleFileWriter::create(dir.join(fname), "nt", schema, opts).unwrap();
        for i in 0..250 {
            let v: Vec<i16> = vec![(i % 50) as i16; i % 7];
            w.fill(&[
                EntryValue::I32(i as i32 * i as i32),
                EntryValue::F64(i as f64 * 0.1),
                EntryValue::from(v),
                EntryValue::from(format!("row_{:03}", i % 20)),
            ])
            .unwrap();
        }
        w.finish().unwrap();
    }

    // 4. Empty (0-entry) RNTuple
    {
        let schema = RNTupleSchema::new()
            .field("a", FieldSpec::I32)
            .field("v", FieldSpec::vector(FieldSpec::F32))
            .field("s", FieldSpec::String);
        let w = RNTupleFileWriter::create(
            dir.join("empty.root"),
            "empty",
            schema,
            RNTupleWriteOptions::default().with_compression(Compression::Zstd(5)),
        )
        .unwrap();
        w.finish().unwrap();
    }

    // 5. Sparse cluster (0 items in cluster 0, non-empty in cluster 1)
    {
        let schema = RNTupleSchema::new()
            .field("a", FieldSpec::I32)
            .field("v", FieldSpec::vector(FieldSpec::F32))
            .field("s", FieldSpec::String)
            .field("opt", FieldSpec::optional(FieldSpec::I64));
        let mut w = RNTupleFileWriter::create(
            dir.join("sparse.root"),
            "sparse",
            schema,
            RNTupleWriteOptions::default().with_compression(Compression::Zlib(4)),
        )
        .unwrap();
        for i in 0..5 {
            w.fill(&[
                EntryValue::I32(i),
                EntryValue::List(vec![]),
                EntryValue::from(""),
                EntryValue::Option(None),
            ])
            .unwrap();
        }
        w.commit_cluster().unwrap();
        for i in 5..10 {
            w.fill(&[
                EntryValue::I32(i),
                EntryValue::from(vec![i as f32, i as f32 + 0.5]),
                EntryValue::from(format!("s{i}")),
                EntryValue::Option(Some(Box::new(EntryValue::I64(i as i64 * 10)))),
            ])
            .unwrap();
        }
        w.finish().unwrap();
    }
}

/// C1-rntuple: RNTupleFileWriter::create validates name, schema, compression, page_size, and datime
/// BEFORE calling File::create(path) so invalid inputs never truncate an existing file on disk.
#[test]
fn writer_create_validates_upfront_without_clobbering_existing_file() {
    let path =
        std::env::temp_dir().join(format!("hep_root_c1_noclobb_{}.root", std::process::id()));
    let sentinel = b"DO NOT TRUNCATE EXISTING SENTINEL BYTES";
    std::fs::write(&path, sentinel).unwrap();

    let good_schema = RNTupleSchema::new().field("x", FieldSpec::I32);
    // Invalid RNTuple name
    assert!(matches!(
        RNTupleFileWriter::create(
            &path,
            "bad/name",
            good_schema.clone(),
            RNTupleWriteOptions::default()
        ),
        Err(WriteError::Invalid(_))
    ));
    // Invalid field name
    assert!(matches!(
        RNTupleFileWriter::create(
            &path,
            "ok",
            RNTupleSchema::new().field("bad name", FieldSpec::I32),
            RNTupleWriteOptions::default()
        ),
        Err(WriteError::Invalid(_))
    ));
    // Invalid page_size
    assert!(matches!(
        RNTupleFileWriter::create(
            &path,
            "ok",
            good_schema.clone(),
            RNTupleWriteOptions::default().with_page_size(0)
        ),
        Err(WriteError::Invalid(_))
    ));
    // Invalid compression
    assert!(matches!(
        RNTupleFileWriter::create(
            &path,
            "ok",
            good_schema.clone(),
            RNTupleWriteOptions::default().with_compression(Compression::Zlib(0))
        ),
        Err(WriteError::Invalid(_))
    ));
    // Invalid datime (1970 < 1995)
    assert!(matches!(
        RNTupleFileWriter::create(
            &path,
            "ok",
            good_schema,
            RNTupleWriteOptions::default().with_time(0)
        ),
        Err(WriteError::Invalid(_))
    ));

    assert_eq!(
        std::fs::read(&path).unwrap(),
        sentinel,
        "existing file must not be truncated on invalid create()"
    );
    let _ = std::fs::remove_file(&path);
}

/// F12-names + R13 (Bit column bounds) + P9 (linear Optional batch writing across many clusters).
#[test]
fn writer_f12_names_bit_bounds_and_linear_optional_batch() {
    let mk = |name: &str, schema: RNTupleSchema| {
        RNTupleFileWriter::new(
            Cursor::new(Vec::new()),
            "f.root",
            name,
            schema,
            RNTupleWriteOptions::default(),
        )
    };
    let good = RNTupleSchema::new().field("x", FieldSpec::I32);

    // F12: reject empty, '.', '/', '\\', ' ', and ASCII control chars in both RNTuple names and field names.
    for bad in [
        "", "a.b", "a/b", "a\\b", "a b", "a\tb", "a\nb", "a\rb", "a\0b", "a\x7fb",
    ] {
        assert!(
            matches!(mk(bad, good.clone()), Err(WriteError::Invalid(_))),
            "RNTuple name {bad:?} must fail"
        );
        assert!(
            matches!(
                mk("ok", RNTupleSchema::new().field(bad, FieldSpec::I32)),
                Err(WriteError::Invalid(_))
            ),
            "top field name {bad:?} must fail"
        );
        assert!(
            matches!(
                mk(
                    "ok",
                    RNTupleSchema::new().field(
                        "rec",
                        FieldSpec::untyped_record(vec![(bad, FieldSpec::I32)])
                    )
                ),
                Err(WriteError::Invalid(_))
            ),
            "record member name {bad:?} must fail"
        );
    }

    // R13: Integer field with Explicit(ColumnType::Bit) accepts 0 and 1, rejects 5 and -1 in fill & fill_batch!
    let bit_schema = RNTupleSchema::new().field(
        "flag",
        FieldSpec::I32.with_encoding(ColumnEncoding::Explicit(ColumnType::Bit)),
    );
    let mut bw = mk("bit_check", bit_schema).unwrap();
    bw.fill(&[EntryValue::I32(0)]).unwrap();
    bw.fill(&[EntryValue::I32(1)]).unwrap();
    assert!(matches!(
        bw.fill(&[EntryValue::I32(5)]),
        Err(WriteError::Invalid(_))
    ));
    assert!(matches!(
        bw.fill(&[EntryValue::I32(-1)]),
        Err(WriteError::Invalid(_))
    ));
    let bad_batch = vec![FieldData::Values(Values {
        kind: Kind::I32,
        bytes: [0i32, 5i32].iter().flat_map(|v| v.to_le_bytes()).collect(),
        counts: None,
    })];
    assert!(matches!(
        bw.fill_batch(&bad_batch),
        Err(WriteError::Invalid(_))
    ));
    let good_batch = vec![FieldData::Values(Values {
        kind: Kind::I32,
        bytes: [1i32, 0i32].iter().flat_map(|v| v.to_le_bytes()).collect(),
        counts: None,
    })];
    bw.fill_batch(&good_batch).unwrap();
    let bytes = bw.finish().unwrap().into_inner();
    let rf = open_bytes(bytes);
    let nt = rf.rntuple_at("bit_check").unwrap();
    assert_eq!(
        int_col(&rf.read_field(&nt, "flag", 0, 4).unwrap(), Kind::I32),
        [0, 1, 1, 0]
    );

    // P9: Optional (top-level, inside Vector, and inside Record) across 2,000 tiny clusters (cluster_entries = 1)
    // runs in linear time using per-field running cursors and round-trips every entry identically.
    let n = 2_000usize;
    let opt_schema = RNTupleSchema::new()
        .field("opt", FieldSpec::optional(FieldSpec::I32))
        .field(
            "vopt",
            FieldSpec::vector(FieldSpec::optional(FieldSpec::F32)),
        )
        .field(
            "rec",
            FieldSpec::untyped_record(vec![("os", FieldSpec::optional(FieldSpec::String))]),
        );

    let opt_valid: Vec<bool> = (0..n).map(|i| i % 3 != 0).collect();
    let opt_items: Vec<i32> = (0..n)
        .filter(|i| i % 3 != 0)
        .map(|i| i as i32 * 7)
        .collect();
    let opt_fd = FieldData::Optional {
        valid: opt_valid.clone(),
        items: Box::new(FieldData::Values(Values {
            kind: Kind::I32,
            bytes: opt_items.iter().flat_map(|v| v.to_le_bytes()).collect(),
            counts: None,
        })),
    };

    let mut vopt_offsets = Vec::with_capacity(n + 1);
    vopt_offsets.push(0u64);
    let mut vopt_valid = Vec::new();
    let mut vopt_vals = Vec::new();
    for i in 0..n {
        let count = i % 3;
        for k in 0..count {
            let present = (i + k) % 2 == 0;
            vopt_valid.push(present);
            if present {
                vopt_vals.push(i as f32 + 0.5 * k as f32);
            }
        }
        vopt_offsets.push(vopt_valid.len() as u64);
    }
    let vopt_fd = FieldData::Collection {
        offsets: vopt_offsets,
        items: Box::new(FieldData::Optional {
            valid: vopt_valid,
            items: Box::new(FieldData::Values(Values {
                kind: Kind::F32,
                bytes: vopt_vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
                counts: None,
            })),
        }),
    };

    let os_valid: Vec<bool> = (0..n).map(|i| i % 4 == 1).collect();
    let mut os_offsets = vec![0u64];
    let mut os_bytes = Vec::new();
    for i in (0..n).filter(|i| i % 4 == 1) {
        let s = format!("v{i}");
        os_bytes.extend_from_slice(s.as_bytes());
        os_offsets.push(os_bytes.len() as u64);
    }
    let rec_fd = FieldData::Record {
        len: n,
        fields: vec![(
            "os".into(),
            FieldData::Optional {
                valid: os_valid,
                items: Box::new(FieldData::Strings {
                    offsets: os_offsets,
                    bytes: os_bytes,
                }),
            },
        )],
    };

    let opts = RNTupleWriteOptions::default().with_cluster_entries(1);
    let mut w = RNTupleFileWriter::new(
        Cursor::new(Vec::new()),
        "opt_p9.root",
        "p9",
        opt_schema,
        opts,
    )
    .unwrap();
    w.fill_batch(&[opt_fd.clone(), vopt_fd.clone(), rec_fd.clone()])
        .unwrap();
    let bytes = w.finish().unwrap().into_inner();
    let rf = open_bytes(bytes);
    let nt = rf.rntuple_at("p9").unwrap();
    assert_eq!((nt.entries, nt.clusters.len()), (n as u64, n));
    assert_eq!(rf.read_field(&nt, "opt", 0, n as u64).unwrap(), opt_fd);
    assert_eq!(rf.read_field(&nt, "vopt", 0, n as u64).unwrap(), vopt_fd);
    assert_eq!(rf.read_field(&nt, "rec", 0, n as u64).unwrap(), rec_fd);
}
