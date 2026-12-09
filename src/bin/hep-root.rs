//! Zero-ROOT pure-Rust CLI for inspecting, diffing, merging, and converting ROOT files.
#![forbid(unsafe_code)]

fn main() -> std::process::ExitCode {
    hep_root::cli::main()
}
