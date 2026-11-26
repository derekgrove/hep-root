//! Print what hep-root reads of a file's RooFit objects as JSON, one line each: the streamer infos (`--infos`).
//! `tests/vectors/compare_roofit_with_root.py` reads the same file with PyROOT and compares.
//!
//!   cargo run --release --example roofit_json -- [--infos] file.root > roofit.jsonl

use hep_root::{LocalFile, RootFile};
use serde_json::json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.iter().find(|a| !a.starts_with("--")).ok_or("usage: roofit_json [--infos] file.root")?;
    let file = RootFile::open(LocalFile::open(path)?)?;
    if args.iter().any(|a| a == "--infos") {
        match file.streamer_infos() {
            Ok(infos) => {
                for info in infos {
                    let elements: Vec<_> = info
                        .elements
                        .iter()
                        .map(|e| {
                            let mut d = json!({
                                "kind": e.kind.class_name(), "name": e.name, "title": e.title, "type": e.type_code, "type_name": e.type_name,
                                "size": e.size, "array_length": e.array_length, "array_dim": e.array_dim, "max_index": e.max_index,
                            });
                            if let Some(v) = e.base_version {
                                d["base_version"] = json!(v);
                            }
                            if let Some(c) = &e.counter {
                                d["count_name"] = json!(c.name);
                                d["count_class"] = json!(c.class);
                                d["count_version"] = json!(c.version);
                            }
                            if let Some((stl, ctype)) = e.stl {
                                d["stl_type"] = json!(stl);
                                d["ctype"] = json!(ctype);
                            }
                            d
                        })
                        .collect();
                    println!("{}", json!({"class": info.class, "version": info.version, "checksum": info.checksum, "elements": elements}));
                }
            }
            Err(e) => println!("{}", json!({"error": e.to_string()})),
        }
    }
    Ok(())
}
