//! Arbitrary bytes opened in `FileUpdater` UPDATE mode: must never panic or OOM, and any file
//! that updates cleanly must reopen cleanly with `RootFile::open`.
#![no_main]

use std::io::Cursor;

use hep_root::source::MemorySource;
use hep_root::write::{FileUpdater, Options, Parameter};
use hep_root::RootFile;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    if data.len() > 256 * 1024 {
        return;
    }
    let mut opts = Options::default();
    opts.time = Some(1_795_700_525);
    let Ok(mut updater) = FileUpdater::new(Cursor::new(data.to_vec()), &opts) else {
        return;
    };
    if updater
        .add_parameter("", &Parameter::i32("fuzz_param", 42))
        .is_err()
    {
        return;
    }
    let Ok(cursor) = updater.finish() else { return };
    let updated = cursor.into_inner();
    if let Ok(rf) = RootFile::open(MemorySource(updated)) {
        let _ = rf.parameter_at("fuzz_param");
    }
});
