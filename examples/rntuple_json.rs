//! Print every RNTuple of a ROOT file as JSON, one line per RNTuple: its schema (each field with its qualified name,
//! type and structure), and the values of each top-level field over entries `first..last` as nested lists, one item
//! per entry (records as objects, optionals as the value or null, variants as the alternative held, strings as
//! text, non-finite numbers as "nan", "inf", "-inf"). A field hep-root refuses is printed with its error instead.
//! `tests/vectors/compare_rntuple.py` reads the same file with uproot and ROOT and compares.
//!
//!   cargo run --release --example rntuple_json -- file.root [first last] > rntuples.jsonl

use hep_root::rntuple::FieldData;
use hep_root::{LocalFile, RootFile};
use serde_json::{json, Map, Value};

fn num(v: f64) -> Value {
    if v.is_finite() {
        json!(v)
    } else if v.is_nan() {
        json!("nan")
    } else if v > 0.0 {
        json!("inf")
    } else {
        json!("-inf")
    }
}

/// The values `from..to` of `data`, one JSON item each.
fn items(data: &FieldData, from: usize, to: usize) -> Vec<Value> {
    match data {
        FieldData::Values(v) => {
            use hep_root::columns::Kind;
            let size = v.kind.size();
            // Values are little-endian.
            let raw = |i: usize| -> u64 {
                v.bytes[i * size..(i + 1) * size]
                    .iter()
                    .rev()
                    .fold(0, |s, b| s << 8 | *b as u64)
            };
            let signed = |i: usize| -> i64 {
                let shift = 64 - 8 * size as u32;
                ((raw(i) << shift) as i64) >> shift
            };
            (from..to)
                .map(|i| match v.kind {
                    Kind::Bool => json!(raw(i) != 0),
                    Kind::U8 | Kind::U16 | Kind::U32 | Kind::U64 => json!(raw(i)),
                    Kind::I8 | Kind::I16 | Kind::I32 | Kind::I64 => json!(signed(i)),
                    Kind::F32 => num(f32::from_bits(raw(i) as u32) as f64),
                    Kind::F64 => num(f64::from_bits(raw(i))),
                })
                .collect()
        }
        FieldData::Strings { offsets, bytes } => (from..to)
            .map(|i| {
                json!(String::from_utf8_lossy(
                    &bytes[offsets[i] as usize..offsets[i + 1] as usize]
                ))
            })
            .collect(),
        FieldData::Collection {
            offsets,
            items: inner,
        } => (from..to)
            .map(|i| Value::Array(items(inner, offsets[i] as usize, offsets[i + 1] as usize)))
            .collect(),
        FieldData::Optional {
            valid,
            items: inner,
        } => {
            let mut held = valid[..from].iter().filter(|v| **v).count();
            (from..to)
                .map(|i| {
                    if !valid[i] {
                        return Value::Null;
                    }
                    held += 1;
                    items(inner, held - 1, held).remove(0)
                })
                .collect()
        }
        FieldData::Array { size, items: inner } => (from..to)
            .map(|i| Value::Array(items(inner, i * size, (i + 1) * size)))
            .collect(),
        FieldData::Record { fields, .. } => {
            let columns: Vec<(String, Vec<Value>)> = fields
                .iter()
                .map(|(name, d)| (name.clone(), items(d, from, to)))
                .collect();
            (0..to - from)
                .map(|i| {
                    Value::Object(
                        columns
                            .iter()
                            .map(|(n, v)| (n.clone(), v[i].clone()))
                            .collect::<Map<_, _>>(),
                    )
                })
                .collect()
        }
        FieldData::Variant { tags, alternatives } => {
            let mut seen = vec![0usize; alternatives.len()];
            for &t in &tags[..from] {
                if t > 0 {
                    seen[t as usize - 1] += 1;
                }
            }
            (from..to)
                .map(|i| match tags[i] {
                    0 => Value::Null,
                    t => {
                        let k = t as usize - 1;
                        seen[k] += 1;
                        items(&alternatives[k], seen[k] - 1, seen[k]).remove(0)
                    }
                })
                .collect()
        }
        FieldData::Streamed(objs) => objs[from..to]
            .iter()
            .map(|s| streamed_object(s.root(), s.objects(), 0))
            .collect(),
        // `FieldData` can gain kinds in a later version of the crate.
        _ => vec![json!("a kind of field this example does not print"); to - from],
    }
}

fn streamed_object(
    obj: &hep_root::members::Object,
    pool: &[Option<hep_root::members::Object>],
    depth: usize,
) -> Value {
    if depth > 64 {
        return Value::Null;
    }
    let mut m = Map::new();
    for (i, base) in obj.bases.iter().enumerate() {
        m.insert(format!(":_{i}"), streamed_object(base, pool, depth + 1));
    }
    for (k, v) in &obj.members {
        m.insert(k.as_str().to_owned(), streamed_value(v, pool, depth + 1));
    }
    Value::Object(m)
}

fn streamed_value(
    val: &hep_root::members::Value,
    pool: &[Option<hep_root::members::Object>],
    depth: usize,
) -> Value {
    use hep_root::members::Value as MV;
    match val {
        MV::Null => Value::Null,
        MV::Bool(b) => json!(b),
        MV::Int(i) => json!(i),
        MV::UInt(u) => json!(u),
        MV::Float(f) => num(*f),
        MV::Str(s) => json!(s),
        MV::Doubles(v) => Value::Array(v.iter().map(|&x| num(x)).collect()),
        MV::Array(v) => Value::Array(
            v.iter()
                .map(|x| streamed_value(x, pool, depth + 1))
                .collect(),
        ),
        MV::Object(o) => streamed_object(o, pool, depth + 1),
        MV::Pointer(idx) => pool
            .get(*idx)
            .and_then(Option::as_ref)
            .map_or(Value::Null, |o| streamed_object(o, pool, depth + 1)),
        _ => Value::Null,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .expect("usage: rntuple_json file.root [first last]");
    let file = RootFile::open(LocalFile::open(path).expect("open")).expect("a ROOT file");
    let listing = file.trees_listing().expect("a listing");
    for name in listing.rntuples {
        let mut line = Map::new();
        line.insert("name".into(), json!(name));
        match file.rntuple_at(&name) {
            Err(e) => {
                line.insert("error".into(), json!(e.to_string()));
            }
            Ok(nt) => {
                let first: u64 = args.get(2).map_or(0, |a| a.parse().expect("first"));
                let last: u64 = args.get(3).map_or(nt.entries, |a| {
                    a.parse::<u64>().expect("last").min(nt.entries)
                });
                line.insert("entries".into(), json!(nt.entries));
                line.insert("clusters".into(), json!(nt.clusters.len()));
                line.insert("first".into(), json!(first));
                line.insert("last".into(), json!(last));
                let schema: Vec<Value> = nt
                    .walk()
                    .into_iter()
                    .map(|(p, f)| json!({"path": p, "type": f.type_name, "structure": format!("{:?}", f.structure), "columns": f.columns.len()}))
                    .collect();
                line.insert("fields".into(), Value::Array(schema));
                let mut values = Map::new();
                let mut errors = Map::new();
                for field in nt.top_fields() {
                    match file.read_field(&nt, &field.name, first, last) {
                        Ok(data) => {
                            values.insert(
                                field.name.clone(),
                                Value::Array(items(&data, 0, data.len())),
                            );
                        }
                        Err(e) => {
                            errors.insert(field.name.clone(), json!(e.to_string()));
                        }
                    }
                }
                line.insert("values".into(), Value::Object(values));
                line.insert("errors".into(), Value::Object(errors));
            }
        }
        println!("{}", Value::Object(line));
    }
}
