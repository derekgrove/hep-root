//! Zero-ROOT pure-Rust CLI for inspecting, diffing, merging, and converting ROOT files.
//!
//! Exposes [`run`] for programmatic invocation (for example from Python bindings or tests, with
//! captured stdout/stderr streams and exact exit codes) and [`main`] for the `hep-root` binary.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::OsString;
use std::fmt::Display;
use std::io::{self, BufWriter, Write};
use std::process::ExitCode;
use std::str::FromStr;
use std::{env, slice, vec};

use crate::bulk::Values;
use crate::columns::{self, Kind, Shape};
use crate::cursor::Cursor;
use crate::file::{latest_cycles, Key};
use crate::members::{Object, StreamedObject, Value};
use crate::rntuple::{Field, FieldData};
use crate::tree::{parse_tree, Branch, Tree};
use crate::write::{Compression, MAX_FILE_SIZE};
use crate::{
    chain_to_rntuple_file, classify, merge_files, tree_to_rntuple_file, AnyHistogram, Axis,
    ByteSource, ConvertOptions, Efficiency, EfficiencyStatistic, FitResult, JaggedContainer,
    MergeOptions, MetadataConflictPolicy, ObjectKind, ParameterValue, ProfileBins, RootFile,
    UnsupportedBranchPolicy, UnsupportedObjectPolicy, Variable, WorkspaceDiff,
};

#[cfg(feature = "remote")]
type CliSource = crate::AnySource;
#[cfg(not(feature = "remote"))]
type CliSource = crate::LocalFile;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_MAX_DEPTH: usize = 32;
const MAX_LIST_DIRS: usize = 4_096;
const DIFF_BATCH_ENTRIES: i64 = 65_536;
const MAX_STREAMED_DIFF_DEPTH: usize = 64;

#[derive(Debug)]
enum CliError {
    Usage(String),
    Runtime(String),
    BrokenPipe,
}

impl From<io::Error> for CliError {
    fn from(err: io::Error) -> Self {
        if err.kind() == io::ErrorKind::BrokenPipe {
            CliError::BrokenPipe
        } else {
            CliError::Runtime(err.to_string())
        }
    }
}

impl From<crate::Error> for CliError {
    fn from(err: crate::Error) -> Self {
        CliError::Runtime(err.to_string())
    }
}

type CliResult<T> = Result<T, CliError>;

/// Run the `hep-root` CLI with `args` (excluding `argv[0]`), writing normal output to `out` and
/// diagnostics to `err`, and return the process exit code (`0`, `1`, or `2`).
pub fn run(args: &[String], out: &mut impl Write, err: &mut impl Write) -> u8 {
    let mut diff_exit_mode = false;
    let result = dispatch(args, out, err, &mut diff_exit_mode).and_then(|code| {
        out.flush()?;
        Ok(code)
    });
    let (code, message) = match result {
        Ok(code) => return code,
        Err(CliError::BrokenPipe) => return 0,
        Err(CliError::Usage(message)) => (2, message),
        Err(CliError::Runtime(message)) => (if diff_exit_mode { 2 } else { 1 }, message),
    };
    let _ = out.flush();
    let _ = writeln!(err, "error: {message}");
    let _ = err.flush();
    code
}

/// Binary entrypoint invoking [`run`] on `std::env::args()` and real `stdout`/`stderr`.
pub fn main() -> ExitCode {
    let args: Result<Vec<String>, OsString> =
        env::args_os().skip(1).map(OsString::into_string).collect();
    match args {
        Ok(args) => {
            let mut out = BufWriter::new(io::stdout().lock());
            ExitCode::from(run(&args, &mut out, &mut io::stderr().lock()))
        }
        Err(arg) => {
            let _ = writeln!(io::stderr(), "error: argument {arg:?} is not valid Unicode");
            ExitCode::from(2)
        }
    }
}

fn dispatch(
    args: &[String],
    out: &mut impl Write,
    err: &mut impl Write,
    diff_exit_mode: &mut bool,
) -> CliResult<u8> {
    let Some((command, rest)) = args.split_first() else {
        let _ = err.write_all(MAIN_USAGE.as_bytes());
        let _ = err.flush();
        return Ok(2);
    };
    match (command.as_str(), rest.first()) {
        ("-V" | "--version", Some(extra)) => Err(CliError::Usage(format!(
            "unexpected argument '{extra}' after {command}"
        ))),
        ("-V" | "--version", None) => print_text(out, &format!("hep-root {VERSION}\n")),
        ("-h" | "--help", _) | ("help", None) => print_text(out, MAIN_USAGE),
        ("help", Some(topic)) => print_text(out, subcommand_usage(topic)?),
        ("ls", _) => cmd_ls(rest, out),
        ("fit", _) => cmd_fit(rest, out),
        ("eff", _) => cmd_eff(rest, out),
        ("diff", _) => cmd_diff(rest, out, diff_exit_mode),
        ("merge", _) => cmd_merge(rest, out),
        ("to-rntuple", _) => cmd_to_rntuple(rest, out),
        ("proxy", _) => cmd_proxy(rest, out),
        (other, _) => Err(unknown_subcommand(other)),
    }
}

fn print_text(out: &mut impl Write, text: &str) -> CliResult<u8> {
    out.write_all(text.as_bytes())?;
    Ok(0)
}

fn unknown_subcommand(name: &str) -> CliError {
    CliError::Usage(format!(
        "unknown subcommand '{name}' (run 'hep-root --help' for usage)"
    ))
}

fn subcommand_usage(command: &str) -> CliResult<&'static str> {
    Ok(match command {
        "ls" => LS_USAGE,
        "fit" => FIT_USAGE,
        "eff" => EFF_USAGE,
        "diff" => DIFF_USAGE,
        "merge" => MERGE_USAGE,
        "to-rntuple" => TO_RNTUPLE_USAGE,
        "proxy" => PROXY_USAGE,
        _ => return Err(unknown_subcommand(command)),
    })
}

const MAIN_USAGE: &str = "\
hep-root - Pure-Rust zero-ROOT CLI for ROOT files

USAGE:
    hep-root <COMMAND> [OPTIONS] [ARGS]
    hep-root --version | -V
    hep-root --help | -h

COMMANDS:
    ls          List keys, classes, sizes, and tree/RNTuple entry counts
    fit         Inspect RooFitResult status, parameters, pulls, and correlations
    eff         Display TEfficiency metadata and exact per-bin intervals
    diff        Compare two ROOT files (keys, histograms, profiles, efficiencies, trees, RNTuples, workspaces)
    merge       Merge multiple ROOT files (pure-Rust hadd with fast basket copy)
    to-rntuple  Convert TTree(s) to Format 1.0 ROOT::RNTuple
    proxy       Inspect the local RFC 3820 VOMS grid proxy certificate (--features remote)

Run 'hep-root <COMMAND> --help' for command-specific options.
";

const PROXY_USAGE: &str = "\
Inspect the local RFC 3820 VOMS grid proxy certificate

USAGE:
    hep-root proxy [PATH]

OPTIONS:
    -h, --help           Print help
";

const LS_USAGE: &str = "\
List keys in a ROOT file

USAGE:
    hep-root ls <file.root> [OPTIONS]

OPTIONS:
    --dir <path>         Start listing at subdirectory <path>
    --all-cycles         Show all key cycles instead of only the latest cycle
    -r, --recursive      Recurse into subdirectories (enabled by default)
    --no-recursive       List only the target directory without descending
    --max-depth <N>      Maximum subdirectory depth to descend (default: 32)
    -h, --help           Print help
";

const FIT_USAGE: &str = "\
Inspect RooFitResult object(s) in a ROOT file

USAGE:
    hep-root fit <fitDiagnostics.root> [key] [OPTIONS]

ARGS:
    <fitDiagnostics.root>  Input ROOT file
    [key]                  Optional key path (auto-discovers RooFitResult keys if omitted)

OPTIONS:
    --top <N>              Number of top pulls and correlations to display (default: 10)
    -h, --help             Print help
";

const EFF_USAGE: &str = "\
Display TEfficiency metadata and exact ROOT confidence intervals

USAGE:
    hep-root eff <file.root> [key] [OPTIONS]

ARGS:
    <file.root>            Input ROOT file
    [key]                  Optional key path (auto-discovers TEfficiency keys if omitted)

OPTIONS:
    --all-bins             Include underflow and overflow bins
    -h, --help             Print help
";

const DIFF_USAGE: &str = "\
Compare two ROOT files recursively

USAGE:
    hep-root diff <a.root> <b.root> [OPTIONS]

OPTIONS:
    --exit-code            Exit 0 if identical, 1 if differences found, 2 on error or incomplete comparison
    --tol <EPS>            Absolute floating-point tolerance (default: 0)
    -h, --help             Print help
";

const MERGE_USAGE: &str = "\
Merge multiple ROOT files into one output file

USAGE:
    hep-root merge <out.root> <in1.root> [<in2.root> ...] [OPTIONS]

OPTIONS:
    --compression <codec>         Output codec: none | zlib | lz4 | zstd (default: inherit from first input, like hadd -fk)
    --level <N>                   Compression level (zlib/lz4: 1..=9, zstd: 1..=22)
    --on-conflict <policy>        Metadata conflict policy for TObjString/TNamed: keep-first | error (default: keep-first)
    --skip-unsupported            Skip unsupported objects, trees, and RNTuples instead of failing
    --no-fast-copy                Disable fast raw compressed-basket copying for TTrees
    -T, --no-trees                Skip all TTrees during merge (like hadd -T)
    --include-tree <path>         Only merge TTrees matching <path> (repeatable or comma-separated)
    --exclude-tree <path>         Exclude TTrees matching <path> (repeatable or comma-separated)
    --large-file-threshold <B>    Byte offset for automatic 64-bit TFile upgrade (<= 2000000000)
    -h, --help                    Print help
";

const TO_RNTUPLE_USAGE: &str = "\
Convert TTree(s) to a Format 1.0 ROOT::RNTuple

USAGE:
    hep-root to-rntuple <in.root>:<tree> [<in2.root>:<tree> ...] <out.root>[:<name>] [OPTIONS]

OPTIONS:
    --compression <codec>         Output codec: none | zlib | lz4 | zstd (default: zstd)
    --level <N>                   Compression level (zlib/lz4: 1..=9, zstd: 1..=22)
    --cluster-entries <N>         Target entries per cluster, 0 = single cluster (default: 65536)
    --branches <a,b,c>            Comma-separated list of branch names/paths to convert
    --skip-unsupported            Skip unsupported leaf branches instead of failing
    --rvec                        Emit ROOT::VecOps::RVec<T> instead of std::vector<T>
    --large-file-threshold <B>    Byte offset for automatic 64-bit TFile upgrade (<= 2000000000)
    -h, --help                    Print help
";

// ============================================================================
// Argument parsing & shared formatting helpers
// ============================================================================

enum Arg<'a> {
    Help,
    /// Extract the option name from a token, stripping any inline `=value` suffix on long options.
    Option(&'a str),
    Positional(&'a str),
}

/// Stateful subcommand argument parser splitting flags/options (up to `--`) and positionals.
struct ArgParser<'a> {
    command: &'static str,
    args: slice::Iter<'a, String>,
    options_ended: bool,
    /// Current option token as typed, its normalized name, and any unconsumed inline `=value`.
    typed: &'a str,
    name: &'a str,
    inline_value: Option<&'a str>,
}

impl<'a> ArgParser<'a> {
    fn new(command: &'static str, args: &'a [String]) -> Self {
        ArgParser {
            command,
            args: args.iter(),
            options_ended: false,
            typed: "",
            name: "",
            inline_value: None,
        }
    }

    fn next_arg(&mut self) -> CliResult<Option<Arg<'a>>> {
        if self.inline_value.is_some() {
            // Reject `--flag=value` passed to a boolean flag that accepts no value.
            return Err(self.unknown_option(self.name));
        }
        let Some(arg) = self.args.next() else {
            return Ok(None);
        };
        if self.options_ended || !arg.starts_with('-') || arg == "-" {
            return Ok(Some(Arg::Positional(arg)));
        }
        match arg.as_str() {
            "--" => {
                self.options_ended = true;
                self.next_arg()
            }
            "-h" | "--help" => Ok(Some(Arg::Help)),
            _ => {
                self.typed = arg;
                (self.name, self.inline_value) = match arg.split_once('=') {
                    Some((name, value)) if arg.starts_with("--") => (name, Some(value)),
                    _ => (arg.as_str(), None),
                };
                Ok(Some(Arg::Option(self.name)))
            }
        }
    }

    /// Consume the current option's value (inline `=value` or the next argument token).
    fn value(&mut self) -> CliResult<&'a str> {
        self.inline_value
            .take()
            .or_else(|| self.args.next().map(String::as_str))
            .ok_or_else(|| CliError::Usage(format!("option '{}' requires a value", self.name)))
    }

    fn integer<T: FromStr>(&mut self) -> CliResult<T> {
        let raw = self.value()?;
        raw.parse()
            .map_err(|_| CliError::Usage(format!("invalid integer for {}: '{raw}'", self.name)))
    }

    fn large_file_threshold(&mut self) -> CliResult<u64> {
        let threshold = self.integer()?;
        if threshold > MAX_FILE_SIZE {
            return Err(CliError::Usage(format!(
                "{} {threshold} exceeds maximum 32-bit file threshold ({MAX_FILE_SIZE})",
                self.name
            )));
        }
        Ok(threshold)
    }

    fn tolerance(&mut self) -> CliResult<f64> {
        let (name, raw) = (self.name, self.value()?);
        let tolerance: f64 = raw
            .parse()
            .map_err(|_| CliError::Usage(format!("invalid number for {name}: '{raw}'")))?;
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err(CliError::Usage(format!(
                "{name} must be a finite non-negative number, got '{raw}'"
            )));
        }
        Ok(tolerance)
    }

    /// Append the current option's comma-separated values to `list`.
    fn comma_list(&mut self, item: &str, list: &mut Vec<String>) -> CliResult<()> {
        let raw = self.value()?;
        for piece in raw.split(',').map(str::trim) {
            if piece.is_empty() {
                return Err(CliError::Usage(format!(
                    "empty {item} in {} '{raw}'",
                    self.name
                )));
            }
            list.push(piece.to_string());
        }
        Ok(())
    }

    /// Parse `<file.root> [key]` arguments shared by `fit` and `eff`.
    fn file_and_key(
        &self,
        positionals: &[&'a str],
        file_arg: &str,
    ) -> CliResult<(&'a str, Option<&'a str>)> {
        match *positionals {
            [] => Err(self.usage_error(&format!("missing required argument {file_arg}"))),
            [file] => Ok((file, None)),
            [file, key] => Ok((file, Some(key))),
            [_, _, extra, ..] => Err(self.unexpected_positional(extra)),
        }
    }

    fn usage_error(&self, problem: &str) -> CliError {
        let command = self.command;
        CliError::Usage(format!(
            "{problem} for '{command}' (run 'hep-root {command} --help')"
        ))
    }

    fn unknown_option(&self, option: &str) -> CliError {
        self.usage_error(&format!("unknown option '{option}'"))
    }

    fn unexpected_positional(&self, arg: &str) -> CliError {
        CliError::Usage(format!(
            "unexpected positional argument '{arg}' for '{}'",
            self.command
        ))
    }
}

fn parse_compression_spec(
    codec: Option<&str>,
    level: Option<u32>,
    default_if_level_only: Option<&str>,
) -> CliResult<Option<Compression>> {
    let Some(name) = codec.or(level.and(default_if_level_only)) else {
        return match level {
            None => Ok(None),
            Some(_) => Err(CliError::Usage(
                "--level requires --compression (zlib, lz4, or zstd)".into(),
            )),
        };
    };
    let compression = match (name.to_ascii_lowercase().as_str(), level) {
        ("none", None | Some(0)) => Compression::None,
        ("none", Some(level)) => {
            return Err(CliError::Usage(format!(
                "--level {level} cannot be used with --compression none"
            )));
        }
        ("zlib", _) => Compression::Zlib(level.unwrap_or(6)),
        ("lz4", _) => Compression::Lz4(level.unwrap_or(1)),
        ("zstd", _) => Compression::Zstd(level.unwrap_or(3)),
        (other, _) => {
            return Err(CliError::Usage(format!(
                "unknown compression codec '{other}' (expected none, zlib, lz4, or zstd)"
            )));
        }
    };
    compression
        .setting()
        .map_err(|e| CliError::Usage(format!("invalid compression setting: {e}")))?;
    Ok(Some(compression))
}

fn open_root(path: &str) -> CliResult<RootFile<CliSource>> {
    #[cfg(not(feature = "remote"))]
    if crate::source::is_remote_url(path) {
        return Err(CliError::Runtime(format!(
            "cannot open remote URL '{path}': rebuild with `--features cli,remote` (or use `pip install hep-root`)"
        )));
    }
    let source = CliSource::open(path)
        .map_err(|e| CliError::Runtime(format!("cannot open '{path}': {e}")))?;
    RootFile::open(source).map_err(|e| CliError::Runtime(format!("cannot read '{path}': {e}")))
}

fn cmd_proxy(args: &[String], out: &mut impl Write) -> CliResult<u8> {
    if args.iter().any(|arg| arg == "-h" || arg == "--help") {
        return print_text(out, PROXY_USAGE);
    }
    if args.len() > 1 {
        return Err(CliError::Usage(
            "expected at most one optional proxy path for 'proxy'".into(),
        ));
    }
    #[cfg(feature = "remote")]
    {
        let status = crate::remote::inspect_proxy(args.first().map(String::as_str));
        writeln!(out, "state:    {}", status.state)?;
        writeln!(out, "usable:   {}", status.usable())?;
        for (label, value) in [
            ("path:", &status.path),
            ("identity:", &status.identity),
            ("vo:", &status.organisation),
            ("expires:", &status.expires),
            ("warning:", &status.warning),
        ] {
            if let Some(value) = value {
                writeln!(out, "{label:<10}{value}")?;
            }
        }
        writeln!(out, "message:  {}", status.message)?;
        Ok(if status.usable() { 0 } else { 1 })
    }
    #[cfg(not(feature = "remote"))]
    Err(CliError::Runtime(
        "'hep-root proxy' requires building with `--features cli,remote`".into(),
    ))
}

fn format_bytes(bytes: u64) -> String {
    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let size = bytes as f64;
    match bytes {
        0..KIB => format!("{bytes} B"),
        KIB..MIB => format!("{:.1} KiB", size / KIB as f64),
        MIB..GIB => format!("{:.1} MiB", size / MIB as f64),
        GIB.. => format!("{:.2} GiB", size / GIB as f64),
    }
}

fn format_root_version(version: u32) -> String {
    let (major, minor, patch) = (version / 10_000, version / 100 % 100, version % 100);
    format!("{major}.{minor:02}.{patch:02}")
}

/// Normalize `-0.0` to `0.0` for display.
fn clean_zero(x: f64) -> f64 {
    x + 0.0
}

fn format_num(x: f64) -> String {
    if !x.is_finite() {
        x.to_string()
    } else if x == 0.0 {
        "0".into()
    } else if !(1e-4..1e6).contains(&x.abs()) {
        format!("{x:.4e}")
    } else if (x - x.round()).abs() < 1e-12 {
        format!("{:.0}", x.round())
    } else {
        let fixed = format!("{x:.6}");
        fixed
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}

fn format_signed_num(x: f64) -> String {
    let sign = if x > 0.0 { "+" } else { "" };
    format!("{sign}{}", format_num(x))
}

/// Format a RooFit parameter bound (rendering sentinel `±1e30` bounds as unbounded).
fn format_bound(x: f64) -> String {
    if x <= -1e29 {
        "-inf".into()
    } else if x >= 1e29 {
        "+inf".into()
    } else {
        format_num(x)
    }
}

fn format_bounds(variable: &Variable) -> String {
    format!(
        "[{}, {}]",
        format_bound(variable.min),
        format_bound(variable.max)
    )
}

fn format_range(low: f64, high: f64) -> String {
    format!("[{}, {}]", format_num(low), format_num(high))
}

fn plural(count: usize) -> &'static str {
    if count == 1 {
        ""
    } else {
        "s"
    }
}

/// Truncate `text` to at most `max_chars` (`>= 3`) characters, appending `"..."` if truncated.
fn truncate_str(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let head: String = text.chars().take(max_chars - 3).collect();
    format!("{head}...")
}

#[derive(Clone, Copy, PartialEq)]
enum Align {
    Left,
    Right,
}
use Align::{Left, Right};

/// Render an aligned ASCII table (`rows` under `columns`, omitting trailing padding on a left-aligned last column).
fn print_table(
    out: &mut impl Write,
    columns: &[(&str, Align)],
    rows: &[Vec<String>],
) -> CliResult<()> {
    let header: Vec<String> = columns.iter().map(|(name, _)| name.to_string()).collect();
    let widths: Vec<usize> = (0..columns.len())
        .map(|i| {
            let cells = rows.iter().chain([&header]).map(|row| &row[i]);
            cells.map(|cell| cell.chars().count()).max().unwrap_or(0)
        })
        .collect();
    let rule: Vec<String> = widths.iter().map(|&width| "-".repeat(width)).collect();

    for row in [&header, &rule].into_iter().chain(rows) {
        for (i, (cell, &width)) in row.iter().zip(&widths).enumerate() {
            let gap = if i > 0 { "  " } else { "" };
            if columns[i].1 == Right {
                write!(out, "{gap}{cell:>width$}")?;
            } else if i + 1 < columns.len() {
                write!(out, "{gap}{cell:<width$}")?;
            } else {
                write!(out, "{gap}{cell}")?;
            }
        }
        writeln!(out)?;
    }
    Ok(())
}

/// Print a blank line, `heading`, and a table.
fn print_section(
    out: &mut impl Write,
    heading: &str,
    columns: &[(&str, Align)],
    rows: &[Vec<String>],
) -> CliResult<()> {
    writeln!(out, "\n{heading}")?;
    print_table(out, columns, rows)
}

fn join_root_path(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}/{name}")
    }
}

fn is_directory(key: &Key) -> bool {
    classify(&key.class_name) == ObjectKind::Directory
}

/// Reason a directory's keys were not descended into.
enum SkippedDir {
    TooDeep,
    LimitReached,
    AlreadyVisited,
    Unreadable(crate::Error),
}

/// Cycle-safe directory walker enforcing depth and total-directory limits.
struct DirWalker<'f> {
    file: &'f RootFile<CliSource>,
    max_depth: usize,
    visited: HashSet<u64>,
    opened: usize,
}

impl<'f> DirWalker<'f> {
    fn new(file: &'f RootFile<CliSource>, max_depth: usize) -> Self {
        DirWalker {
            file,
            max_depth,
            visited: HashSet::new(),
            opened: 0,
        }
    }

    fn open(&mut self, directory: &Key, depth: usize) -> Result<Vec<Key>, SkippedDir> {
        if depth >= self.max_depth {
            return Err(SkippedDir::TooDeep);
        }
        if self.opened >= MAX_LIST_DIRS {
            return Err(SkippedDir::LimitReached);
        }
        if !self.visited.insert(directory.seek_key) {
            return Err(SkippedDir::AlreadyVisited);
        }
        self.opened += 1;
        self.file
            .directory_keys(directory)
            .map_err(SkippedDir::Unreadable)
    }

    /// Walk the latest cycle of each key in `keys` depth-first, reporting skipped directories to `visit`.
    fn walk(
        &mut self,
        prefix: &str,
        keys: &[Key],
        depth: usize,
        visit: &mut impl FnMut(&str, &Key, Option<SkippedDir>) -> CliResult<()>,
    ) -> CliResult<()> {
        for key in latest_cycles(keys) {
            let path = join_root_path(prefix, &key.name);
            if !is_directory(key) {
                visit(&path, key, None)?;
                continue;
            }
            match self.open(key, depth) {
                Ok(subkeys) => {
                    visit(&path, key, None)?;
                    self.walk(&path, &subkeys, depth + 1, visit)?;
                }
                Err(skipped) => visit(&path, key, Some(skipped))?,
            }
        }
        Ok(())
    }
}

/// Read the single object at `key_path`, or every object matching `class_name`'s kind if `key_path` is `None`.
fn read_objects<T>(
    file_path: &str,
    key_path: Option<&str>,
    class_name: &str,
    read_at: impl Fn(&RootFile<CliSource>, &str) -> crate::Result<T>,
    read: impl Fn(&RootFile<CliSource>, &Key) -> crate::Result<T>,
) -> CliResult<Vec<(String, T)>> {
    let file = open_root(file_path)?;
    if let Some(path) = key_path {
        return Ok(vec![(
            path.trim_matches('/').to_string(),
            read_at(&file, path)?,
        )]);
    }
    let mut found: Vec<(String, Key)> = Vec::new();
    let mut walker = DirWalker::new(&file, DEFAULT_MAX_DEPTH);
    walker.walk("", file.keys(), 0, &mut |path, key, _| {
        if classify(&key.class_name) == classify(class_name) {
            found.push((path.to_string(), key.clone()));
        }
        Ok(())
    })?;
    if found.is_empty() {
        return Err(CliError::Runtime(format!(
            "no {class_name} keys found in '{file_path}'"
        )));
    }
    found
        .into_iter()
        .map(|(path, key)| Ok((path, read(&file, &key)?)))
        .collect()
}

/// Print an object header line (name, key path if different, and optional title).
fn print_identity(
    out: &mut impl Write,
    what: &str,
    (key_path, name, title): (&str, &str, &str),
    label_width: usize,
) -> CliResult<()> {
    if key_path == name {
        writeln!(out, "{what}: {name}")?;
    } else {
        writeln!(out, "{what}: {name} (key: {key_path})")?;
    }
    if !title.is_empty() && title != name {
        writeln!(out, "  {:<label_width$}{title}", "title:")?;
    }
    Ok(())
}

// ============================================================================
// Subcommand 1: ls
// ============================================================================

fn cmd_ls(args: &[String], out: &mut impl Write) -> CliResult<u8> {
    let mut file_path = None;
    let mut dir_path = "";
    let mut all_cycles = false;
    let mut recursive = true;
    let mut max_depth = DEFAULT_MAX_DEPTH;

    let mut parser = ArgParser::new("ls", args);
    while let Some(arg) = parser.next_arg()? {
        match arg {
            Arg::Help => return print_text(out, LS_USAGE),
            Arg::Option("-r" | "--recursive") => recursive = true,
            Arg::Option("--no-recursive") => recursive = false,
            Arg::Option("--all-cycles") => all_cycles = true,
            Arg::Option("--dir") => dir_path = parser.value()?.trim_matches('/'),
            Arg::Option("--max-depth") => max_depth = parser.integer()?,
            Arg::Option(other) => return Err(parser.unknown_option(other)),
            Arg::Positional(path) if file_path.is_none() => file_path = Some(path),
            Arg::Positional(extra) => return Err(parser.unexpected_positional(extra)),
        }
    }
    let file_path =
        file_path.ok_or_else(|| parser.usage_error("missing required argument <file.root>"))?;

    let file = open_root(file_path)?;
    let start_keys = file.directory_keys_at(dir_path)?;
    let mut listing = Listing {
        walker: DirWalker::new(&file, if recursive { max_depth } else { 0 }),
        all_cycles,
        unopened_dirs: 0,
        rows: Vec::new(),
    };
    listing.add_keys(dir_path, &start_keys);
    let Listing {
        unopened_dirs,
        rows,
        ..
    } = listing;

    let dir_note = if dir_path.is_empty() {
        String::new()
    } else {
        format!(", dir: /{dir_path}")
    };
    writeln!(
        out,
        "File: {file_path} (ROOT {}, {}, {} key{}{dir_note})",
        format_root_version(file.header().root_version()),
        format_bytes(file.source().len()),
        rows.len(),
        plural(rows.len())
    )?;
    if rows.is_empty() {
        writeln!(out, "(empty)")?;
    } else {
        let columns = [
            ("KEY", Left),
            ("CLASS", Left),
            ("SIZE", Right),
            ("DISK", Right),
            ("DETAILS", Left),
        ];
        print_table(out, &columns, &rows)?;
    }
    if unopened_dirs > 0 && recursive {
        writeln!(
            out,
            "Note: {unopened_dirs} subdirectory(ies) not opened (depth/directory limit)."
        )?;
    }
    Ok(0)
}

/// Accumulator for `ls` table rows.
struct Listing<'f> {
    walker: DirWalker<'f>,
    all_cycles: bool,
    unopened_dirs: usize,
    rows: Vec<Vec<String>>,
}

impl Listing<'_> {
    /// Select keys to display from a directory along with whether each is the latest cycle of its name.
    fn shown(&self, keys: &[Key]) -> vec::IntoIter<(Key, bool)> {
        let latest = latest_cycles(keys);
        let shown: Vec<(Key, bool)> = if self.all_cycles {
            let cycles: HashMap<&str, u16> =
                latest.iter().map(|k| (k.name.as_str(), k.cycle)).collect();
            keys.iter()
                .map(|key| (key.clone(), cycles[key.name.as_str()] == key.cycle))
                .collect()
        } else {
            latest.into_iter().map(|key| (key.clone(), true)).collect()
        };
        shown.into_iter()
    }

    /// Append rows for `keys` iteratively, placing each subdirectory's rows immediately after its entry.
    fn add_keys(&mut self, prefix: &str, keys: &[Key]) {
        let file = self.walker.file;
        // Explicit traversal stack (outermost first) to avoid stack overflow on deeply nested directories.
        let mut open_dirs = vec![(prefix.to_string(), self.shown(keys))];
        while let Some((prefix, keys)) = open_dirs.last_mut() {
            let Some((key, is_latest)) = keys.next() else {
                open_dirs.pop();
                continue;
            };
            let path = join_root_path(prefix, &key.name);
            let depth = open_dirs.len() - 1;
            let mut subkeys = None;
            let unreadable = |error| format!("(unreadable: {error})");
            let details = match classify(&key.class_name) {
                ObjectKind::Tree => {
                    let entries = if is_latest {
                        file.tree_entries(&path)
                    } else {
                        tree_entries_for_key(file, &key)
                    };
                    entries.map_or_else(unreadable, |n| format!("entries={n}"))
                }
                ObjectKind::RNTuple if key.class_name == "ROOT::RNTuple" => {
                    file.rntuple(&key).map_or_else(unreadable, |ntuple| {
                        format!(
                            "entries={}, clusters={}, fields={}",
                            ntuple.entries,
                            ntuple.clusters.len(),
                            ntuple.top_fields().len()
                        )
                    })
                }
                ObjectKind::RNTuple => "(pre-release RNTuple v0.x)".into(),
                ObjectKind::Directory if is_latest => match self.walker.open(&key, depth) {
                    Ok(opened) => {
                        let shown = self.shown(&opened);
                        let count = shown.len();
                        subkeys = Some(shown);
                        format!("keys={count}")
                    }
                    Err(SkippedDir::TooDeep) => {
                        self.unopened_dirs += 1;
                        String::new()
                    }
                    Err(SkippedDir::LimitReached) => {
                        self.unopened_dirs += 1;
                        "(dir limit reached)".into()
                    }
                    Err(SkippedDir::AlreadyVisited) => "(already visited)".into(),
                    Err(SkippedDir::Unreadable(error)) => format!("(unreadable dir: {error})"),
                },
                ObjectKind::Directory => String::new(),
                _ if key.title == key.name => String::new(),
                _ => truncate_str(&key.title, 48),
            };
            self.rows.push(vec![
                format!("{path};{}", key.cycle),
                key.class_name.clone(),
                format_bytes(key.obj_len.into()),
                format_bytes(key.nbytes.into()),
                details,
            ]);
            if let Some(subkeys) = subkeys {
                open_dirs.push((path, subkeys));
            }
        }
    }
}

/// Read the entry count of the tree behind `key` (supports older cycles directly).
fn tree_entries_for_key(file: &RootFile<CliSource>, key: &Key) -> crate::Result<i64> {
    let (object, origin) = file.read_object(key)?;
    let mut tree_start = 0;
    if key.class_name == "TTree" {
        if let Some(entries) = crate::tree::entries_from_start(&object) {
            return Ok(entries);
        }
    } else {
        // A `TNtuple` or `TNtupleD` streams its `TTree` base after its own version.
        let mut cursor = Cursor::new(&object, origin);
        cursor.version()?;
        tree_start = cursor.pos();
    }
    Ok(parse_tree(&object[tree_start..], origin + tree_start as u64)?.entries)
}

// ============================================================================
// Subcommand 2: fit
// ============================================================================

fn cmd_fit(args: &[String], out: &mut impl Write) -> CliResult<u8> {
    let mut positionals = Vec::new();
    let mut top_n = 10;

    let mut parser = ArgParser::new("fit", args);
    while let Some(arg) = parser.next_arg()? {
        match arg {
            Arg::Help => return print_text(out, FIT_USAGE),
            Arg::Option("-n" | "--top") => top_n = parser.integer()?,
            Arg::Option(other) => return Err(parser.unknown_option(other)),
            Arg::Positional(arg) => positionals.push(arg),
        }
    }
    let (file, key) = parser.file_and_key(&positionals, "<fitDiagnostics.root>")?;
    let (read_at, read) = (RootFile::fit_result_at, RootFile::fit_result);
    let fits = read_objects(file, key, "RooFitResult", read_at, read)?;
    for (index, (path, fit)) in fits.iter().enumerate() {
        if index > 0 {
            writeln!(out)?;
        }
        print_fit_result(out, path, fit, top_n)?;
    }
    Ok(0)
}

fn cov_qual_label(qual: i32) -> &'static str {
    match qual {
        3 => "full accurate",
        2 => "forced positive-definite",
        1 => "approximate",
        0 => "not calculated",
        -1 => "unknown",
        _ => "other",
    }
}

fn format_var_error(variable: &Variable) -> String {
    let symmetric = format_num(variable.error);
    let asymmetric = format!(
        "{}/+{}",
        format_num(variable.error_low),
        format_num(variable.error_high)
    );
    match (variable.has_error, variable.has_asym_error) {
        (true, true) => format!("±{symmetric} ({asymmetric})"),
        (true, false) => format!("±{symmetric}"),
        (false, true) => asymmetric,
        (false, false) => "-".into(),
    }
}

/// Compute a fitted parameter's pull `(final - initial) / initial_error` (falling back to final error).
struct Pull<'a> {
    parameter: &'a Variable,
    initial: f64,
    error: f64,
    value: f64,
}

impl<'a> Pull<'a> {
    fn new(parameter: &'a Variable, initial: Option<&Variable>) -> Option<Self> {
        let initial = initial?;
        let error = [initial, parameter]
            .into_iter()
            .find(|v| v.has_error && v.error > 0.0 && v.error.is_finite())?
            .error;
        let value = (parameter.value - initial.value) / error;
        value.is_finite().then_some(Pull {
            parameter,
            initial: initial.value,
            error,
            value,
        })
    }
}

fn by_name(variables: &[Variable]) -> HashMap<&str, &Variable> {
    variables.iter().map(|v| (v.name.as_str(), v)).collect()
}

fn print_fit_result(
    out: &mut impl Write,
    key_path: &str,
    fit: &FitResult,
    top_n: usize,
) -> CliResult<()> {
    print_identity(out, "FitResult", (key_path, &fit.name, &fit.title), 15)?;
    let status = if fit.status == 0 {
        "converged"
    } else {
        "non-zero"
    };
    let quality = fit.covariance_quality;
    writeln!(out, "  status:        {} ({status})", fit.status)?;
    writeln!(
        out,
        "  covQual:       {quality} ({})",
        cov_qual_label(quality)
    )?;
    writeln!(out, "  minNll:        {:.6}", fit.min_nll)?;
    writeln!(out, "  edm:           {:.6e}", fit.edm)?;
    writeln!(out, "  invalidNll:    {}", fit.invalid_nll)?;
    let history: Vec<String> = fit
        .status_history
        .iter()
        .map(|(label, code)| format!("{label}={code}"))
        .collect();
    let history = if history.is_empty() {
        "(none)".into()
    } else {
        history.join(", ")
    };
    writeln!(out, "  statusHistory: {history}")?;
    let (floating, constant) = (&fit.final_parameters, &fit.constant_parameters);
    writeln!(
        out,
        "  parameters:    {} floating, {} constant",
        floating.len(),
        constant.len()
    )?;

    let initial_by_name = by_name(&fit.initial_parameters);
    let mut pulls: Vec<Pull> = Vec::new();
    let mut rows = Vec::with_capacity(floating.len());
    for parameter in floating {
        let pull = Pull::new(
            parameter,
            initial_by_name.get(parameter.name.as_str()).copied(),
        );
        rows.push(vec![
            parameter.name.clone(),
            format_num(parameter.value),
            format_var_error(parameter),
            format_bounds(parameter),
            pull.as_ref()
                .map_or_else(|| "-".into(), |pull| format!("{:+.3}", pull.value)),
        ]);
        pulls.extend(pull);
    }
    let heading = format!("Final parameters ({}):", floating.len());
    if rows.is_empty() {
        writeln!(out, "\n{heading}\n  (none)")?;
    } else {
        let columns = [
            ("NAME", Left),
            ("VALUE", Right),
            ("ERROR", Left),
            ("RANGE", Left),
            ("PULL", Right),
        ];
        print_section(out, &heading, &columns, &rows)?;
    }

    if !constant.is_empty() {
        let rows: Vec<Vec<String>> = constant
            .iter()
            .map(|p| vec![p.name.clone(), format_num(p.value), format_bounds(p)])
            .collect();
        let heading = format!("Constant parameters ({}):", constant.len());
        let columns = [("NAME", Left), ("VALUE", Right), ("RANGE", Left)];
        print_section(out, &heading, &columns, &rows)?;
    }

    if top_n > 0 && !pulls.is_empty() {
        pulls.sort_by(|a, b| {
            let by_size = b.value.abs().total_cmp(&a.value.abs());
            by_size.then_with(|| a.parameter.name.cmp(&b.parameter.name))
        });
        let rows: Vec<Vec<String>> = pulls
            .iter()
            .take(top_n)
            .map(|pull| {
                vec![
                    pull.parameter.name.clone(),
                    format_num(pull.initial),
                    format_num(pull.parameter.value),
                    format_num(pull.error),
                    format!("{:+.3}", pull.value),
                ]
            })
            .collect();
        let heading = format!("Top pulls (top {} of {}):", rows.len(), pulls.len());
        let columns = [
            ("NAME", Left),
            ("INIT", Right),
            ("FINAL", Right),
            ("ERR", Right),
            ("PULL", Right),
        ];
        print_section(out, &heading, &columns, &rows)?;
    }

    // Off-diagonal correlations.
    let n = floating.len();
    if top_n > 0 && fit.correlation.len() == n * n {
        let mut correlations: Vec<(&str, &str, f64)> = (0..n)
            .flat_map(|row| (row + 1..n).map(move |column| (row, column)))
            .map(|(row, column)| {
                (
                    floating[row].name.as_str(),
                    floating[column].name.as_str(),
                    fit.correlation[row * n + column],
                )
            })
            .filter(|(_, _, correlation)| correlation.is_finite())
            .collect();
        correlations.sort_by(|a, b| {
            let by_size = b.2.abs().total_cmp(&a.2.abs());
            by_size.then_with(|| (a.0, a.1).cmp(&(b.0, b.1)))
        });
        let rows: Vec<Vec<String>> = correlations
            .iter()
            .take(top_n)
            .map(|&(a, b, correlation)| vec![a.into(), b.into(), format!("{correlation:+.4}")])
            .collect();
        if !rows.is_empty() {
            let heading = format!(
                "Top off-diagonal correlations (top {} of {}):",
                rows.len(),
                correlations.len()
            );
            let columns = [("PARAM A", Left), ("PARAM B", Left), ("CORR", Right)];
            print_section(out, &heading, &columns, &rows)?;
        }
    }
    Ok(())
}

// ============================================================================
// Subcommand 3: eff
// ============================================================================

fn cmd_eff(args: &[String], out: &mut impl Write) -> CliResult<u8> {
    let mut positionals = Vec::new();
    let mut all_bins = false;

    let mut parser = ArgParser::new("eff", args);
    while let Some(arg) = parser.next_arg()? {
        match arg {
            Arg::Help => return print_text(out, EFF_USAGE),
            // No option of `eff` takes a value, so an unknown one is reported with its `=value`.
            Arg::Option(_) if parser.typed == "--all-bins" => all_bins = true,
            Arg::Option(_) => return Err(parser.unknown_option(parser.typed)),
            Arg::Positional(arg) => positionals.push(arg),
        }
    }
    let (file, key) = parser.file_and_key(&positionals, "<file.root>")?;
    let (read_at, read) = (RootFile::efficiency_at, RootFile::efficiency);
    let efficiencies = read_objects(file, key, "TEfficiency", read_at, read)?;
    for (index, (path, efficiency)) in efficiencies.iter().enumerate() {
        if index > 0 {
            writeln!(out)?;
        }
        print_efficiency(out, path, efficiency, all_bins)?;
    }
    Ok(0)
}

fn efficiency_stat_name(stat: EfficiencyStatistic) -> &'static str {
    match stat {
        EfficiencyStatistic::ClopperPearson => "Clopper-Pearson (kFCP)",
        EfficiencyStatistic::Normal => "Normal (kFNormal)",
        EfficiencyStatistic::Wilson => "Wilson (kFWilson)",
        EfficiencyStatistic::AgrestiCoull => "Agresti-Coull (kFAC)",
        EfficiencyStatistic::FeldmanCousins => "Feldman-Cousins (kFFC)",
        EfficiencyStatistic::BayesianJeffrey => "Bayesian Jeffrey (kBJeffrey)",
        EfficiencyStatistic::BayesianUniform => "Bayesian Uniform (kBUniform)",
        EfficiencyStatistic::Bayesian => "Bayesian (kBBayesian)",
        EfficiencyStatistic::MidP => "Mid-P (kMidP)",
    }
}

/// The efficiency of `bin` and its lower and upper errors.
fn format_interval_cells(eff: &Efficiency, bin: usize) -> [String; 3] {
    let Ok(interval) = eff.interval(bin) else {
        return ["err".into(), "-".into(), "-".into()];
    };
    let signed = |sign: &str, x: f64| {
        if x.is_nan() {
            "NaN".to_string()
        } else {
            format!("{sign}{:.6}", clean_zero(x))
        }
    };
    [
        signed("", interval.efficiency),
        signed("-", interval.error_low),
        signed("+", interval.error_up),
    ]
}

fn print_efficiency(
    out: &mut impl Write,
    key_path: &str,
    eff: &Efficiency,
    all_bins: bool,
) -> CliResult<()> {
    print_identity(out, "Efficiency", (key_path, &eff.name, &eff.title), 18)?;
    writeln!(out, "  dimension:        {}D", eff.dimension())?;
    writeln!(
        out,
        "  statistic:        {}",
        efficiency_stat_name(eff.statistic)
    )?;
    writeln!(
        out,
        "  confidence_level: {:.6} ({:.2}%)",
        eff.confidence_level,
        eff.confidence_level * 100.0
    )?;
    writeln!(out, "  weighted:         {}", eff.uses_weights)?;
    if eff.is_bayesian {
        writeln!(
            out,
            "  bayesian:         true (prior=Beta({}, {}), mode={}, shortest={}, bin_prior={})",
            format_num(eff.beta_alpha),
            format_num(eff.beta_beta),
            eff.posterior_mode,
            eff.shortest_interval,
            eff.uses_bin_prior
        )?;
    }
    writeln!(out)?;

    let axis_bins = |bins: usize| {
        if all_bins {
            0..=bins + 1
        } else {
            1..=bins
        }
    };
    // Each cell to show: its global bin, and its range (one dimension) or its bin on each axis.
    let mut cells: Vec<(usize, String)> = Vec::new();
    match &eff.total {
        AnyHistogram::One(h) => {
            let edges = h.x_axis.bin_edges();
            cells.extend(axis_bins(h.bins).map(|bin| {
                let range = if bin == 0 {
                    "underflow".into()
                } else if bin > h.bins {
                    "overflow".into()
                } else {
                    let (low, high) = (edges[bin - 1], edges[bin]);
                    format!("[{}, {})", format_num(low), format_num(high))
                };
                (bin, range)
            }));
        }
        AnyHistogram::Two(h) => {
            for iy in axis_bins(h.y_axis.bins) {
                for ix in axis_bins(h.x_axis.bins) {
                    cells.extend(h.cell(ix, iy).map(|bin| (bin, format!("({ix}, {iy})"))));
                }
            }
        }
        AnyHistogram::Three(h) => {
            for iz in axis_bins(h.z_axis.bins) {
                for iy in axis_bins(h.y_axis.bins) {
                    for ix in axis_bins(h.x_axis.bins) {
                        let cell = h.cell(ix, iy, iz);
                        cells.extend(cell.map(|bin| (bin, format!("({ix}, {iy}, {iz})"))));
                    }
                }
            }
        }
    }

    let content = |histogram: &AnyHistogram, bin: usize| {
        format_num(histogram.contents().get(bin).copied().unwrap_or(0.0))
    };
    let rows: Vec<Vec<String>> = cells
        .into_iter()
        .map(|(bin, place)| {
            let [efficiency, low, high] = format_interval_cells(eff, bin);
            let (passed, total) = (content(&eff.passed, bin), content(&eff.total, bin));
            vec![bin.to_string(), place, passed, total, efficiency, low, high]
        })
        .collect();
    let place_heading = if eff.dimension() == 1 {
        "RANGE"
    } else {
        "COORD"
    };
    let columns = [
        ("BIN", Right),
        (place_heading, Left),
        ("PASSED", Right),
        ("TOTAL", Right),
        ("EFFICIENCY", Right),
        ("-ERR_LOW", Right),
        ("+ERR_HIGH", Right),
    ];
    print_table(out, &columns, &rows)
}

// ============================================================================
// Subcommand 4: diff
// ============================================================================

fn cmd_diff(args: &[String], out: &mut impl Write, diff_exit_mode: &mut bool) -> CliResult<u8> {
    let mut positionals = Vec::new();
    let mut tol = 0.0;

    let mut parser = ArgParser::new("diff", args);
    while let Some(arg) = parser.next_arg()? {
        match arg {
            Arg::Help => return print_text(out, DIFF_USAGE),
            Arg::Option("--exit-code") => *diff_exit_mode = true,
            Arg::Option("--tol") => tol = parser.tolerance()?,
            Arg::Option(other) => return Err(parser.unknown_option(other)),
            Arg::Positional(path) => positionals.push(path),
        }
    }
    let (path_a, path_b) = match positionals[..] {
        [a, b] => (a, b),
        [_, _, extra, ..] => return Err(parser.unexpected_positional(extra)),
        _ => return Err(parser.usage_error("expected <a.root> <b.root>")),
    };

    let file_a = open_root(path_a)?;
    let file_b = open_root(path_b)?;
    let (keys_a, unlisted_a) = collect_latest_keys(&file_a)?;
    let (keys_b, unlisted_b) = collect_latest_keys(&file_b)?;
    let mut diff_count = 0;
    let mut not_compared_count = 0;

    let paths: BTreeSet<&String> = keys_a.keys().chain(keys_b.keys()).collect();
    for path in paths {
        let (key_a, key_b) = match (keys_a.get(path), keys_b.get(path)) {
            (Some(key_a), Some(key_b)) => (key_a, key_b),
            (Some(key), None) | (None, Some(key)) => {
                let sign = if keys_a.contains_key(path) { '-' } else { '+' };
                writeln!(out, "{sign} {path} ({})", key.class_name)?;
                diff_count += 1;
                continue;
            }
            (None, None) => continue,
        };
        let (class_a, class_b) = (&key_a.class_name, &key_b.class_name);
        if class_a != class_b && !(is_directory(key_a) && is_directory(key_b)) {
            writeln!(out, "~ {path}: class changed {class_a} -> {class_b}")?;
            diff_count += 1;
            continue;
        }
        let mut comparison = Comparison::new(tol);
        comparison.objects((&file_a, key_a), (&file_b, key_b), path)?;
        let Comparison {
            diffs,
            not_compared,
            ..
        } = comparison;
        not_compared_count += not_compared.len();
        if !diffs.is_empty() {
            diff_count += 1;
            writeln!(out, "~ {path} ({class_a}):")?;
            for line in diffs {
                writeln!(out, "    {line}")?;
            }
            for reason in not_compared {
                writeln!(out, "    ? not compared: {reason}")?;
            }
        } else if let [reason] = &not_compared[..] {
            writeln!(out, "? {path} ({class_a}): not compared: {reason}")?;
        } else if !not_compared.is_empty() {
            writeln!(out, "? {path} ({class_a}): not compared:")?;
            for reason in not_compared {
                writeln!(out, "    ? {reason}")?;
            }
        }
    }

    // Track directories omitted by walk limits, preferring file 1's skip reason if both skipped.
    let mut unlisted = unlisted_b;
    unlisted.extend(unlisted_a);
    for (path, reason) in &unlisted {
        writeln!(out, "? {path} (TDirectory): not compared: {reason}")?;
    }
    not_compared_count += unlisted.len();

    let (diff_s, item_s) = (plural(diff_count), plural(not_compared_count));
    let code = if diff_count > 0 {
        writeln!(out, "Found {diff_count} difference{diff_s}.")?;
        if not_compared_count > 0 {
            writeln!(
                out,
                "Note: {not_compared_count} item{item_s} could not be compared."
            )?;
        }
        1
    } else if not_compared_count > 0 {
        writeln!(
            out,
            "Comparison incomplete: {not_compared_count} item{item_s} could not be compared (no differences found in compared items)."
        )?;
        2
    } else {
        writeln!(out, "No differences found.")?;
        0
    };
    Ok(if *diff_exit_mode { code } else { 0 })
}

/// Collect the latest cycle of every key by full path along with any skipped directory paths.
type CollectedKeys = (BTreeMap<String, Key>, BTreeMap<String, String>);

fn collect_latest_keys(file: &RootFile<CliSource>) -> CliResult<CollectedKeys> {
    let mut keys = BTreeMap::new();
    let mut unlisted = BTreeMap::new();
    let mut walker = DirWalker::new(file, DEFAULT_MAX_DEPTH);
    walker.walk("", file.keys(), 0, &mut |path, key, skipped| {
        keys.insert(path.to_string(), key.clone());
        let reason = match skipped {
            None => return Ok(()),
            Some(SkippedDir::Unreadable(error)) => return Err(error.into()),
            Some(SkippedDir::TooDeep) => {
                format!("directory exceeds max depth ({DEFAULT_MAX_DEPTH})")
            }
            Some(SkippedDir::LimitReached) => format!("directory limit ({MAX_LIST_DIRS}) reached"),
            Some(SkippedDir::AlreadyVisited) => "directory already visited (cycle)".into(),
        };
        unlisted.entry(path.to_string()).or_insert(reason);
        Ok(())
    })?;
    Ok((keys, unlisted))
}

/// Return whether `a` and `b` match within `tol` (treating `NaN == NaN`).
fn near(a: f64, b: f64, tol: f64) -> bool {
    a == b || (a - b).abs() <= tol || (a.is_nan() && b.is_nan())
}

fn all_near(a: &[f64], b: &[f64], tol: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(&x, &y)| near(x, y, tol))
}

/// Return the larger of `a` and `b`, propagating `NaN`.
fn max_or_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// Difference summary over compared values: count of mismatches and maximum floating-point delta.
#[derive(Default)]
struct Changes {
    count: usize,
    max_abs: Option<f64>,
    sum: f64,
}

impl Changes {
    fn between(pairs: impl Iterator<Item = (f64, f64)>, tol: f64) -> Self {
        let mut changes = Changes::default();
        for (old, new) in pairs.filter(|&(old, new)| !near(old, new, tol)) {
            changes.count += 1;
            changes.widen(Some((new - old).abs()));
            changes.sum += new - old;
        }
        changes
    }

    fn widen(&mut self, max_abs: Option<f64>) {
        self.max_abs = match (self.max_abs, max_abs) {
            (Some(a), Some(b)) => Some(max_or_nan(a, b)),
            (a, b) => a.or(b),
        };
    }

    fn merge(&mut self, other: Changes) {
        self.count += other.count;
        self.widen(other.max_abs);
    }

    fn max_note(&self) -> String {
        self.max_abs
            .map(|max| format!(", max |diff| = {}", format_num(max)))
            .unwrap_or_default()
    }

    /// Format as `"3/10 bins differ, max |diff| = 2"` (using `unit`), or `None` if identical.
    fn out_of(&self, total: usize, unit: &str) -> Option<String> {
        let count = self.count;
        (count > 0).then(|| format!("{count}/{total}{unit} differ{}", self.max_note()))
    }

    /// Format as `"3 values differ, max |diff| = 2"` (using `unit`), or `None` if identical.
    fn counted(&self, unit: &str) -> Option<String> {
        let (count, s) = (self.count, plural(self.count));
        (count > 0).then(|| format!("{count} {unit}{s} differ{}", self.max_note()))
    }
}

/// Collects human-readable differences between two same-class objects within floating-point tolerance `tol`.
struct Comparison {
    tol: f64,
    diffs: Vec<String>,
    /// Record an item that could not be compared along with the reason.
    not_compared: Vec<String>,
}

impl Comparison {
    fn new(tol: f64) -> Self {
        Comparison {
            tol,
            diffs: Vec::new(),
            not_compared: Vec::new(),
        }
    }

    fn objects(
        &mut self,
        (file_a, key_a): (&RootFile<CliSource>, &Key),
        (file_b, key_b): (&RootFile<CliSource>, &Key),
        path: &str,
    ) -> CliResult<()> {
        match classify(&key_a.class_name) {
            ObjectKind::Directory => {}
            ObjectKind::Histogram { .. } => {
                let (a, b) = (file_a.any_histogram(key_a)?, file_b.any_histogram(key_b)?);
                self.histograms("", &a, &b);
            }
            ObjectKind::Profile { dimension } => self.profiles(
                &AnyProfile::read(file_a, key_a, dimension)?,
                &AnyProfile::read(file_b, key_b, dimension)?,
            ),
            ObjectKind::Efficiency => {
                self.efficiencies(&file_a.efficiency(key_a)?, &file_b.efficiency(key_b)?);
            }
            ObjectKind::Parameter => {
                let (a, b) = (
                    file_a.parameter(key_a)?.value,
                    file_b.parameter(key_b)?.value,
                );
                let equal = match (a, b) {
                    (ParameterValue::Float(a), ParameterValue::Float(b)) => near(a, b, self.tol),
                    _ => a == b,
                };
                if !equal {
                    let (old, new) = (format_param_value(&a), format_param_value(&b));
                    self.diffs.push(format!("value: {old} -> {new}"));
                }
            }
            ObjectKind::ObjString => {
                let (a, b) = (file_a.obj_string(key_a)?, file_b.obj_string(key_b)?);
                self.quoted("value", &a.value, &b.value);
            }
            ObjectKind::Named => {
                let (a, b) = (file_a.named(key_a)?, file_b.named(key_b)?);
                self.quoted("name", &a.name, &b.name);
                self.quoted("title", &a.title, &b.title);
            }
            ObjectKind::Workspace => {
                let (a, b) = (file_a.workspace_at(path)?, file_b.workspace_at(path)?);
                format_workspace_diff(&a.diff(&b), &mut self.diffs);
            }
            ObjectKind::FitResult => {
                self.fit_results(&file_a.fit_result(key_a)?, &file_b.fit_result(key_b)?);
            }
            ObjectKind::Tree => self.trees(file_a, file_b, path, DIFF_BATCH_ENTRIES)?,
            ObjectKind::RNTuple if key_a.class_name == "ROOT::RNTuple" => {
                self.rntuples((file_a, key_a), (file_b, key_b))?;
            }
            ObjectKind::RNTuple => self.not_compared.push(format!(
                "pre-release RNTuple class {} cannot be compared",
                key_a.class_name
            )),
            ObjectKind::Graph => {
                let (a, b) = (file_a.graph(key_a)?, file_b.graph(key_b)?);
                self.changed("points", a.x.len(), b.x.len());
                if a.x.len() != b.x.len() {
                    return Ok(());
                }
                for (name, a, b) in [
                    ("x", &a.x, &b.x),
                    ("y", &a.y, &b.y),
                    ("ex_low", &a.ex_low, &b.ex_low),
                    ("ex_high", &a.ex_high, &b.ex_high),
                    ("ey_low", &a.ey_low, &b.ey_low),
                    ("ey_high", &a.ey_high, &b.ey_high),
                ] {
                    if a.len() != b.len() {
                        self.diffs
                            .push(format!("{name}: length {} -> {}", a.len(), b.len()));
                    } else {
                        self.slices(name, " points", a, b);
                    }
                }
            }
            _ => match (file_a.read_object(key_a), file_b.read_object(key_b)) {
                (Ok((a, _)), Ok((b, _))) if a == b => {}
                (Ok((a, _)), Ok((b, _))) => self.diffs.push(format!(
                    "raw object bytes differ ({} bytes vs {} bytes)",
                    a.len(),
                    b.len()
                )),
                (Err(error), _) => self
                    .not_compared
                    .push(format!("cannot read raw object in file A: {error}")),
                (_, Err(error)) => self
                    .not_compared
                    .push(format!("cannot read raw object in file B: {error}")),
            },
        }
        Ok(())
    }

    fn changed<T: PartialEq + Display>(&mut self, label: &str, old: T, new: T) {
        if old != new {
            self.diffs.push(format!("{label}: {old} -> {new}"));
        }
    }

    fn quoted(&mut self, label: &str, old: &str, new: &str) {
        if old != new {
            self.diffs.push(format!("{label}: {old:?} -> {new:?}"));
        }
    }

    fn number(&mut self, label: &str, old: f64, new: f64) {
        if !near(old, new, self.tol) {
            let (old, new) = (format_num(old), format_num(new));
            self.diffs.push(format!("{label}: {old} -> {new}"));
        }
    }

    fn entries(&mut self, prefix: &str, old: f64, new: f64) {
        if !near(old, new, self.tol) {
            self.diffs.push(format!(
                "{prefix}entries: {} -> {} (diff {})",
                format_num(old),
                format_num(new),
                format_signed_num(new - old)
            ));
        }
    }

    fn labelled(&mut self, label: &str, message: Option<String>) {
        self.diffs
            .extend(message.map(|message| format!("{label}: {message}")));
    }

    /// Compare two equal-length `f64` slices (length mismatches are handled by the caller).
    fn slice_changes(&self, old: &[f64], new: &[f64]) -> Changes {
        if old.len() != new.len() {
            return Changes::default();
        }
        Changes::between(old.iter().copied().zip(new.iter().copied()), self.tol)
    }

    fn slices(&mut self, label: &str, unit: &str, old: &[f64], new: &[f64]) {
        let changes = self.slice_changes(old, new);
        self.labelled(label, changes.out_of(old.len(), unit));
    }

    /// Like [`Self::slices`], also returning the sum of signed differences.
    fn summed_slices(&mut self, label: &str, old: &[f64], new: &[f64]) {
        let changes = self.slice_changes(old, new);
        let sum = format_signed_num(changes.sum);
        let message = changes.out_of(old.len(), "");
        self.labelled(label, message.map(|m| format!("{m}, sum diff = {sum}")));
    }

    fn axes(&mut self, prefix: &str, a: &AnyHistogram, b: &AnyHistogram) {
        let axes = a.axes().into_iter().zip(b.axes());
        for (name, (a, b)) in ["x", "y", "z"].iter().zip(axes).take(a.dimension()) {
            self.axis(&format!("{prefix}{name}-axis"), a, b);
        }
    }

    fn axis(&mut self, label: &str, a: &Axis, b: &Axis) {
        self.changed(&format!("{label} bins"), a.bins, b.bins);
        if a.bins != b.bins {
            return;
        }
        if !all_near(&a.bin_edges(), &b.bin_edges(), self.tol) {
            let (old, new) = (format_range(a.min, a.max), format_range(b.min, b.max));
            self.diffs.push(format!(
                "{label} edges differ: {old} ({} bins) -> {new} ({} bins)",
                a.bins, b.bins
            ));
        }
        let sorted_labels = |axis: &Axis| {
            let mut labels = axis.labels.clone();
            labels.sort_unstable();
            labels
        };
        if sorted_labels(a) != sorted_labels(b) {
            self.diffs.push(format!(
                "{label} labels differ ({} -> {} labels)",
                a.labels.len(),
                b.labels.len()
            ));
        }
    }

    fn histograms(&mut self, prefix: &str, a: &AnyHistogram, b: &AnyHistogram) {
        let (dim_a, dim_b) = (a.dimension(), b.dimension());
        if dim_a != dim_b {
            self.diffs
                .push(format!("{prefix}dimension: {dim_a}D -> {dim_b}D"));
            return;
        }
        self.axes(prefix, a, b);
        self.entries(prefix, a.entries(), b.entries());
        self.changed(
            &format!("{prefix}cell count"),
            a.contents().len(),
            b.contents().len(),
        );
        self.summed_slices(&format!("{prefix}bins"), a.contents(), b.contents());
        self.changed(
            &format!("{prefix}sumw2 presence"),
            !a.sumw2().is_empty(),
            !b.sumw2().is_empty(),
        );
        self.summed_slices(&format!("{prefix}sumw2"), a.sumw2(), b.sumw2());
    }

    fn profiles(&mut self, a: &AnyProfile, b: &AnyProfile) {
        self.axes("", &a.base, &b.base);
        let (bins_a, bins_b) = (&a.bins, &b.bins);
        if bins_a.error_mode != bins_b.error_mode {
            self.diffs.push(format!(
                "error_mode: {:?} -> {:?}",
                bins_a.error_mode, bins_b.error_mode
            ));
        }
        if !all_near(&a.range, &b.range, self.tol) {
            let ([low_a, high_a], [low_b, high_b]) = (a.range, b.range);
            self.diffs.push(format!(
                "value range: {} -> {}",
                format_range(low_a, high_a),
                format_range(low_b, high_b)
            ));
        }
        self.entries("", a.base.entries(), b.base.entries());
        self.summed_slices("bin_entries", &bins_a.bin_entries, &bins_b.bin_entries);
        self.summed_slices("sum_wy", &bins_a.sum_wy, &bins_b.sum_wy);
        let means = |bins: &ProfileBins| -> Vec<f64> {
            let cells = 0..bins.bin_entries.len();
            cells.map(|cell| bins.content(cell)).collect()
        };
        self.slices("bin means", "", &means(bins_a), &means(bins_b));
        self.slices("sum_wy2", "", &bins_a.sum_wy2, &bins_b.sum_wy2);
        self.changed(
            "bin_sumw2 presence",
            !bins_a.bin_sumw2.is_empty(),
            !bins_b.bin_sumw2.is_empty(),
        );
        self.slices("bin_sumw2", "", &bins_a.bin_sumw2, &bins_b.bin_sumw2);
    }

    fn efficiencies(&mut self, a: &Efficiency, b: &Efficiency) {
        let (dim_a, dim_b) = (a.dimension(), b.dimension());
        self.changed("dimension", format!("{dim_a}D"), format!("{dim_b}D"));
        self.changed(
            "statistic",
            efficiency_stat_name(a.statistic),
            efficiency_stat_name(b.statistic),
        );
        self.number("confidence_level", a.confidence_level, b.confidence_level);
        self.changed("weighted", a.uses_weights, b.uses_weights);
        self.changed("bayesian", a.is_bayesian, b.is_bayesian);
        self.changed("posterior_mode", a.posterior_mode, b.posterior_mode);
        self.changed(
            "shortest_interval",
            a.shortest_interval,
            b.shortest_interval,
        );
        self.changed("uses_bin_prior", a.uses_bin_prior, b.uses_bin_prior);
        if !near(a.beta_alpha, b.beta_alpha, self.tol) || !near(a.beta_beta, b.beta_beta, self.tol)
        {
            self.diffs.push(format!(
                "beta prior: ({}, {}) -> ({}, {})",
                format_num(a.beta_alpha),
                format_num(a.beta_beta),
                format_num(b.beta_alpha),
                format_num(b.beta_beta)
            ));
        }
        let (priors_a, priors_b) = (&a.beta_bin_parameters, &b.beta_bin_parameters);
        self.changed("beta_bin_parameters length", priors_a.len(), priors_b.len());
        if priors_a.len() == priors_b.len() {
            let mut changes = Changes::default();
            for (&(alpha_a, beta_a), &(alpha_b, beta_b)) in priors_a.iter().zip(priors_b) {
                if !near(alpha_a, alpha_b, self.tol) || !near(beta_a, beta_b, self.tol) {
                    let (alpha, beta) = ((alpha_b - alpha_a).abs(), (beta_b - beta_a).abs());
                    changes.count += 1;
                    changes.widen(Some(max_or_nan(alpha, beta)));
                }
            }
            let message = changes.out_of(priors_a.len(), " bins");
            self.labelled("beta_bin_parameters", message);
        }
        self.number("weight", a.weight, b.weight);
        self.histograms("passed.", &a.passed, &b.passed);
        self.histograms("total.", &a.total, &b.total);
    }

    fn fit_results(&mut self, a: &FitResult, b: &FitResult) {
        self.changed("status", a.status, b.status);
        self.changed("covQual", a.covariance_quality, b.covariance_quality);
        self.number("minNll", a.min_nll, b.min_nll);
        let (params_a, params_b) = (by_name(&a.final_parameters), by_name(&b.final_parameters));
        for param in &b.final_parameters {
            if !params_a.contains_key(param.name.as_str()) {
                let value = format_num(param.value);
                self.diffs.push(format!("+ param {} = {value}", param.name));
            }
        }
        for old in &a.final_parameters {
            let (name, old_value) = (&old.name, format_num(old.value));
            match params_b.get(name.as_str()) {
                None => self.diffs.push(format!("- param {name} = {old_value}")),
                Some(new)
                    if near(old.value, new.value, self.tol)
                        && near(old.error, new.error, self.tol) => {}
                Some(new) => self.diffs.push(format!(
                    "~ param {name}: {old_value} ({}) -> {} ({})",
                    format_var_error(old),
                    format_num(new.value),
                    format_var_error(new)
                )),
            }
        }
    }

    /// Record the diff result for `item` (branch or field), adding a difference if present.
    fn values(&mut self, item: &str, outcome: crate::Result<Option<String>>) {
        match outcome {
            Ok(None) => {}
            Ok(Some(message)) => self.diffs.push(format!("~ {item}: {message}")),
            Err(error) => self.not_compared.push(format!("{item}: {error}")),
        }
    }

    fn trees<A: ByteSource, B: ByteSource>(
        &mut self,
        file_a: &RootFile<A>,
        file_b: &RootFile<B>,
        path: &str,
        batch_entries: i64,
    ) -> CliResult<()> {
        let (tree_a, tree_b) = (file_a.tree_at(path)?, file_b.tree_at(path)?);
        self.changed("entries", tree_a.entries, tree_b.entries);

        // Branches of a class that is not read (`TBranchObject`, `TBranchRef`, ...).
        let (unread_a, unread_b) = (unread_branches(&tree_a), unread_branches(&tree_b));
        for (name, class) in unread_a.difference(&unread_b) {
            self.diffs.push(format!("- unread branch {name} ({class})"));
        }
        for (name, class) in unread_b.difference(&unread_a) {
            self.diffs.push(format!("+ unread branch {name} ({class})"));
        }
        for (name, class) in unread_a.intersection(&unread_b) {
            self.not_compared
                .push(format!("branch {name} ({class}): unread branch class"));
        }

        let branches_a = branches_by_path(&tree_a);
        let branches_b = branches_by_path(&tree_b);
        for path in branches_a.keys().filter(|&p| !branches_b.contains_key(p)) {
            self.diffs.push(format!("- branch {path}"));
        }
        for path in branches_b.keys().filter(|&p| !branches_a.contains_key(p)) {
            self.diffs.push(format!("+ branch {path}"));
        }

        let compare_values = tree_a.entries == tree_b.entries && tree_a.entries > 0;
        let mut numeric = Vec::new();
        let mut others = Vec::new();
        for (path, (branch_a, info_a)) in &branches_a {
            let Some((branch_b, info_b)) = branches_b.get(path) else {
                continue;
            };
            let item = format!("branch {path}");
            // Container-only parent branches have no independent baskets; their sub-branches are compared directly.
            let container = is_container(&tree_a, branch_a);
            if container != is_container(&tree_b, branch_b) {
                self.diffs
                    .push(format!("~ {item}: container/data layout changed"));
                continue;
            }
            if container {
                continue;
            }
            let (shape, type_a, type_b) = (&info_a.shape, &info_a.type_name, &info_b.type_name);
            if type_a != type_b
                || std::mem::discriminant(shape) != std::mem::discriminant(&info_b.shape)
            {
                self.diffs
                    .push(format!("~ {item}: type {type_a} -> {type_b}"));
                continue;
            }
            let pair = (*branch_a, *branch_b);
            match shape {
                Shape::Unreadable { reason } if !compare_values => {
                    self.not_compared.push(format!("{item}: {reason}"));
                }
                _ if !compare_values => {}
                Shape::Scalar
                | Shape::Fixed(_)
                | Shape::Jagged { .. }
                | Shape::JaggedFixed { .. }
                | Shape::Vector(_) => numeric.push((item, pair)),
                _ => others.push((item, pair, shape)),
            }
        }

        let trees = TreePair {
            files: (file_a, file_b),
            trees: (&tree_a, &tree_b),
            batch_entries,
            tol: self.tol,
        };
        let (items, pairs): (Vec<String>, Vec<BranchPair>) = numeric.into_iter().unzip();
        // Read all numeric branches in one coalesced pass; fall back per-branch on error to report the offending branch.
        let outcomes: Vec<_> = match trees.compare_numeric(&pairs) {
            Ok(outcomes) => outcomes.into_iter().map(Ok).collect(),
            Err(_) => pairs
                .iter()
                .map(|&pair| Ok(trees.compare_numeric(&[pair])?.pop().flatten()))
                .collect(),
        };
        for (item, outcome) in items.iter().zip(outcomes) {
            self.values(item, outcome);
        }
        for (item, pair, shape) in others {
            match shape {
                Shape::Unreadable { reason } => {
                    self.not_compared.push(format!("{item}: {reason}"));
                }
                Shape::NestedVector { .. } => self.values(&item, trees.compare_nested(pair)),
                _ => self.values(&item, trees.compare_entries(pair, shape)),
            }
        }
        Ok(())
    }

    fn rntuples(
        &mut self,
        (file_a, key_a): (&RootFile<CliSource>, &Key),
        (file_b, key_b): (&RootFile<CliSource>, &Key),
    ) -> CliResult<()> {
        let (ntuple_a, ntuple_b) = (file_a.rntuple(key_a)?, file_b.rntuple(key_b)?);
        let entries = ntuple_a.entries;
        self.changed("entries", entries, ntuple_b.entries);
        self.changed("clusters", ntuple_a.clusters.len(), ntuple_b.clusters.len());

        let fields_a: BTreeMap<String, &Field> = ntuple_a.walk().into_iter().collect();
        let fields_b: BTreeMap<String, &Field> = ntuple_b.walk().into_iter().collect();
        // Top-level fields with a schema mismatch anywhere in their subtree skip value comparison.
        let mut changed_roots: HashSet<&str> = HashSet::new();
        for (path, a) in &fields_a {
            let type_a = &a.type_name;
            let message = match fields_b.get(path) {
                None => format!("- field {path} ({type_a})"),
                Some(b)
                    if (type_a, a.structure, a.repetitions)
                        == (&b.type_name, b.structure, b.repetitions) =>
                {
                    continue;
                }
                Some(b) => format!("~ field {path}: type {type_a} -> {}", b.type_name),
            };
            self.diffs.push(message);
            changed_roots.insert(root_field(path));
        }
        for (path, b) in &fields_b {
            if !fields_a.contains_key(path) {
                self.diffs.push(format!("+ field {path} ({})", b.type_name));
                changed_roots.insert(root_field(path));
            }
        }

        if entries != ntuple_b.entries {
            return Ok(());
        }
        let tol = self.tol;
        let compare_field = |name: &str| -> crate::Result<Option<String>> {
            for (first, last) in batches(entries, DIFF_BATCH_ENTRIES as u64) {
                let a = file_a.read_field(&ntuple_a, name, first, last)?;
                let b = file_b.read_field(&ntuple_b, name, first, last)?;
                if let Err(message) = compare_field_data(&a, &b, tol) {
                    return Ok(Some(format!("{message} (entries {first}..{last})")));
                }
            }
            Ok(None)
        };
        for field in ntuple_a.top_fields() {
            let name = &field.name;
            if !changed_roots.contains(name.as_str()) && ntuple_b.field(name).is_some() {
                self.values(&format!("field {name}"), compare_field(name));
            }
        }
        Ok(())
    }
}

fn root_field(path: &str) -> &str {
    path.split_once('.').map_or(path, |(root, _)| root)
}

/// A profile of any dimension.
struct AnyProfile {
    base: AnyHistogram,
    bins: ProfileBins,
    /// The range of the profiled value that fills were kept in.
    range: [f64; 2],
}

impl AnyProfile {
    fn read(file: &RootFile<CliSource>, key: &Key, dimension: usize) -> crate::Result<Self> {
        let (base, bins, range) = match dimension {
            1 => {
                let p = file.profile(key)?;
                (AnyHistogram::One(p.histogram), p.bins, [p.y_min, p.y_max])
            }
            2 => {
                let p = file.profile2d(key)?;
                (AnyHistogram::Two(p.histogram), p.bins, [p.z_min, p.z_max])
            }
            _ => {
                let p = file.profile3d(key)?;
                (AnyHistogram::Three(p.histogram), p.bins, [p.t_min, p.t_max])
            }
        };
        Ok(AnyProfile { base, bins, range })
    }
}

fn format_param_value(value: &ParameterValue) -> String {
    match value {
        ParameterValue::Bool(v) => v.to_string(),
        ParameterValue::Int(v) => v.to_string(),
        ParameterValue::UInt(v) => v.to_string(),
        ParameterValue::Float(v) => format_num(*v),
    }
}

/// Format `"<label> <old> -> <new>"` when a scalar property differs.
fn part<T>(
    changed: bool,
    label: &str,
    (old, new): (&T, &T),
    show: impl Fn(&T) -> String,
) -> Option<String> {
    changed.then(|| format!("{label} {} -> {}", show(old), show(new)))
}

fn join_parts<const N: usize>(parts: [Option<String>; N], separator: &str) -> String {
    let parts: Vec<String> = parts.into_iter().flatten().collect();
    parts.join(separator)
}

fn format_workspace_diff(diff: &WorkspaceDiff, out: &mut Vec<String>) {
    let or_unknown = |value: Option<String>| value.unwrap_or_else(|| "?".into());

    for v in &diff.variables_added {
        out.push(format!(
            "+ variable {} = {} (range {})",
            v.name,
            format_num(v.value),
            format_bounds(v)
        ));
    }
    for v in &diff.variables_removed {
        out.push(format!("- variable {} = {}", v.name, format_num(v.value)));
    }
    for change in &diff.variables_changed {
        let pair = (&change.old, &change.new);
        let parts = [
            part(change.value_changed, "value", pair, |v| format_num(v.value)),
            part(change.error_changed, "error", pair, format_var_error),
            part(change.range_changed, "range", pair, format_bounds),
            part(change.constant_changed, "constant", pair, |v| {
                v.constant.to_string()
            }),
        ];
        let parts = join_parts(parts, ", ");
        out.push(format!("~ variable {}: {parts}", change.name));
    }

    for (sign, categories) in [
        ('+', &diff.categories_added),
        ('-', &diff.categories_removed),
    ] {
        out.extend(
            categories
                .iter()
                .map(|c| format!("{sign} category {} ({} states)", c.name, c.states.len())),
        );
    }
    for change in &diff.categories_changed {
        let pair = (&change.old, &change.new);
        let parts = [
            part(change.states_changed, "states", pair, |c| {
                format!("{:?}", c.states)
            }),
            part(change.index_changed, "index", pair, |c| c.index.to_string()),
        ];
        let parts = join_parts(parts, ", ");
        out.push(format!("~ category {}: {parts}", change.name));
    }

    for (sign, nodes) in [('+', &diff.nodes_added), ('-', &diff.nodes_removed)] {
        out.extend(
            nodes
                .iter()
                .map(|n| format!("{sign} node {} ({})", n.name, n.class_name)),
        );
    }
    for change in &diff.nodes_changed {
        out.push(format!(
            "~ node {}: class {} -> {}",
            change.name, change.old_class, change.new_class
        ));
    }

    let count = |entries: Option<u64>| or_unknown(entries.map(|n| n.to_string()));
    for (sign, datasets) in [('+', &diff.datasets_added), ('-', &diff.datasets_removed)] {
        out.extend(datasets.iter().map(|d| {
            let entries = count(d.entries);
            format!(
                "{sign} dataset {} ({}, entries={entries})",
                d.name, d.class_name
            )
        }));
    }
    for change in &diff.datasets_changed {
        let (old, new) = (&change.old, &change.new);
        let class_changed = old.class_name != new.class_name;
        let entries_changed = old.entries != new.entries;
        let sum_changed = old.sum_entries != new.sum_entries;
        let weight_changed = old.weight_variable != new.weight_variable;
        let parts = [
            part(class_changed, "class", (old, new), |d| d.class_name.clone()),
            part(entries_changed, "entries", (old, new), |d| count(d.entries)),
            part(sum_changed, "sum_entries", (old, new), |d| {
                or_unknown(d.sum_entries.map(format_num))
            }),
            part(weight_changed, "weight_var", (old, new), |d| {
                d.weight_variable.clone().unwrap_or("none".into())
            }),
        ];
        let mut parts = join_parts(parts, ", ");
        if parts.is_empty() {
            parts = "data contents changed".into();
        }
        out.push(format!("~ dataset {}: {parts}", change.name));
    }

    for (sign, snapshots) in [('+', &diff.snapshots_added), ('-', &diff.snapshots_removed)] {
        out.extend(snapshots.iter().map(|snapshot| {
            let members = snapshot.members.len();
            let s = plural(members);
            format!("{sign} snapshot {} ({members} member{s})", snapshot.name)
        }));
    }
    for change in &diff.snapshots_changed {
        let changed: Vec<String> = change
            .variables_changed
            .iter()
            .map(|v| {
                let (old, new) = (format_num(v.old.value), format_num(v.new.value));
                format!("{}: {old} -> {new}", v.name)
            })
            .collect();
        let list = |label: &str, items: &[String]| {
            (!items.is_empty()).then(|| format!("{label} [{}]", items.join(", ")))
        };
        let parts = [
            list("+members", &change.members_added),
            list("-members", &change.members_removed),
            list("changed", &changed),
        ];
        let parts = join_parts(parts, "; ");
        out.push(format!("~ snapshot {}: {parts}", change.name));
    }
}

// ---------------------------------------------------------------------------
// Value-level comparison helpers for TTrees, RNTuples, and StreamedObjects
// ---------------------------------------------------------------------------

/// Split `0..entries` into contiguous `(first, last)` chunks of at most `size` entries (`last` exclusive).
fn batches(entries: u64, size: u64) -> impl Iterator<Item = (u64, u64)> {
    (0..entries)
        .step_by(size as usize)
        .map(move |first| (first, first.saturating_add(size).min(entries)))
}

/// Compare little-endian values of `kind`, returning `None` if slice lengths differ.
fn compare_bytes(kind: Kind, a: &[u8], b: &[u8], tol: f64) -> Option<Changes> {
    let width = kind.size();
    if a.len() != b.len() || !a.len().is_multiple_of(width) {
        return None;
    }
    if a == b {
        return Some(Changes::default());
    }
    let pairs = a.chunks_exact(width).zip(b.chunks_exact(width));
    let f32_at = |bytes: &[u8]| f64::from(f32::from_le_bytes(bytes.try_into().unwrap()));
    let f64_at = |bytes: &[u8]| f64::from_le_bytes(bytes.try_into().unwrap());
    let count = match kind {
        Kind::F32 => {
            let pairs = pairs.map(|(x, y)| (f32_at(x), f32_at(y)));
            return Some(Changes::between(pairs, tol));
        }
        Kind::F64 => {
            let pairs = pairs.map(|(x, y)| (f64_at(x), f64_at(y)));
            return Some(Changes::between(pairs, tol));
        }
        Kind::Bool => pairs.filter(|(x, y)| (x[0] != 0) != (y[0] != 0)).count(),
        _ => pairs.filter(|(x, y)| x != y).count(),
    };
    Some(Changes {
        count,
        ..Changes::default()
    })
}

/// Compare two batches of values, or describe how their structure differs.
fn compare_values(a: &Values, b: &Values, tol: f64) -> Result<Changes, String> {
    if a.kind != b.kind {
        return Err(format!("kind {} -> {}", a.kind.name(), b.kind.name()));
    }
    if a.counts != b.counts {
        return Err("jagged entry counts differ".into());
    }
    compare_bytes(a.kind, &a.bytes, &b.bytes, tol)
        .ok_or_else(|| format!("value count {} -> {}", a.len(), b.len()))
}

fn streamed_objects_near(a: &StreamedObject, b: &StreamedObject, tol: f64) -> bool {
    let mut comparer = StreamedComparer {
        a,
        b,
        tol,
        seen_pointers: HashSet::new(),
    };
    comparer.objects(a.root(), b.root(), 0)
}

struct StreamedComparer<'a> {
    a: &'a StreamedObject,
    b: &'a StreamedObject,
    tol: f64,
    /// Pointer pairs already visited (prevents infinite recursion on cyclic object graphs).
    seen_pointers: HashSet<(usize, usize)>,
}

impl StreamedComparer<'_> {
    fn objects(&mut self, a: &Object, b: &Object, depth: usize) -> bool {
        depth <= MAX_STREAMED_DIFF_DEPTH
            && a.class == b.class
            && a.bases.len() == b.bases.len()
            && a.members.len() == b.members.len()
            && (a.bases.iter().zip(&b.bases)).all(|(a, b)| self.objects(a, b, depth + 1))
            && (a.members.iter().zip(&b.members))
                .all(|((name_a, a), (name_b, b))| name_a == name_b && self.values(a, b, depth + 1))
    }

    fn values(&mut self, a: &Value, b: &Value, depth: usize) -> bool {
        if depth > MAX_STREAMED_DIFF_DEPTH {
            return false;
        }
        match (a, b) {
            (Value::Float(a), Value::Float(b)) => near(*a, *b, self.tol),
            (Value::Doubles(a), Value::Doubles(b)) => all_near(a, b, self.tol),
            (Value::Array(a), Value::Array(b)) => {
                a.len() == b.len() && (a.iter().zip(b)).all(|(a, b)| self.values(a, b, depth + 1))
            }
            (Value::Object(a), Value::Object(b)) => self.objects(a, b, depth + 1),
            (&Value::Pointer(index_a), &Value::Pointer(index_b)) => {
                let (file_a, file_b) = (self.a, self.b);
                !self.seen_pointers.insert((index_a, index_b))
                    || match (
                        file_a.objects().get(index_a).and_then(Option::as_ref),
                        file_b.objects().get(index_b).and_then(Option::as_ref),
                    ) {
                        (Some(a), Some(b)) => self.objects(a, b, depth + 1),
                        (None, None) => true,
                        _ => false,
                    }
            }
            _ => a == b,
        }
    }
}

/// Compare the data of one RNTuple field, or describe the first difference.
fn compare_field_data(a: &FieldData, b: &FieldData, tol: f64) -> Result<(), String> {
    let message = match (a, b) {
        (FieldData::Values(a), FieldData::Values(b)) => {
            compare_values(a, b, tol)?.out_of(a.len(), " values")
        }
        (
            FieldData::Strings { offsets, bytes },
            FieldData::Strings {
                offsets: offsets_b,
                bytes: bytes_b,
            },
        ) => {
            let (len_a, len_b) = (offsets.len(), offsets_b.len());
            let strings = len_a.saturating_sub(1);
            if len_a != len_b {
                let strings_b = len_b.saturating_sub(1);
                return Err(format!("string count {strings} -> {strings_b}"));
            }
            if offsets == offsets_b && bytes == bytes_b {
                return Ok(());
            }
            let changed = (offsets.windows(2).zip(offsets_b.windows(2)))
                .filter(|(a, b)| {
                    bytes.get(a[0] as usize..a[1] as usize)
                        != bytes_b.get(b[0] as usize..b[1] as usize)
                })
                .count();
            (changed > 0).then(|| format!("{changed}/{strings} strings differ"))
        }
        (
            FieldData::Collection { offsets, items },
            FieldData::Collection {
                offsets: offsets_b,
                items: items_b,
            },
        ) => {
            if offsets != offsets_b {
                return Err("collection offsets differ".into());
            }
            return compare_field_data(items, items_b, tol);
        }
        (
            FieldData::Optional { valid, items },
            FieldData::Optional {
                valid: valid_b,
                items: items_b,
            },
        ) => {
            if valid != valid_b {
                return Err("optional validity differs".into());
            }
            return compare_field_data(items, items_b, tol);
        }
        (
            FieldData::Array { size, items },
            FieldData::Array {
                size: size_b,
                items: items_b,
            },
        ) => {
            if size != size_b {
                return Err(format!("array size {size} -> {size_b}"));
            }
            return compare_field_data(items, items_b, tol);
        }
        (
            FieldData::Record { len, fields },
            FieldData::Record {
                len: len_b,
                fields: fields_b,
            },
        ) => {
            if len != len_b {
                return Err(format!("record length {len} -> {len_b}"));
            }
            let (members, members_b) = (fields.len(), fields_b.len());
            if members != members_b {
                return Err(format!("record member count {members} -> {members_b}"));
            }
            for ((name, a), (name_b, b)) in fields.iter().zip(fields_b) {
                if name != name_b {
                    return Err(format!("record member {name} -> {name_b}"));
                }
                compare_field_data(a, b, tol)
                    .map_err(|message| format!("member {name}: {message}"))?;
            }
            None
        }
        (
            FieldData::Variant { tags, alternatives },
            FieldData::Variant {
                tags: tags_b,
                alternatives: alternatives_b,
            },
        ) => {
            if tags != tags_b {
                return Err("variant tags differ".into());
            }
            let (count, count_b) = (alternatives.len(), alternatives_b.len());
            if count != count_b {
                return Err(format!("variant alternatives {count} -> {count_b}"));
            }
            for (index, (a, b)) in alternatives.iter().zip(alternatives_b).enumerate() {
                compare_field_data(a, b, tol)
                    .map_err(|message| format!("alternative {index}: {message}"))?;
            }
            None
        }
        (FieldData::Streamed(a), FieldData::Streamed(b)) => {
            let (count, count_b) = (a.len(), b.len());
            if count != count_b {
                return Err(format!("streamed object count {count} -> {count_b}"));
            }
            let changed = count_unequal(a, b, |a, b| streamed_objects_near(a, b, tol));
            (changed > 0).then(|| format!("{changed}/{count} streamed objects differ"))
        }
        _ => Some("field data structure differs".into()),
    };
    message.map_or(Ok(()), Err)
}

fn count_unequal<T>(a: &[T], b: &[T], equal: impl Fn(&T, &T) -> bool) -> usize {
    a.iter().zip(b).filter(|(a, b)| !equal(a, b)).count()
}

/// Return whether `branch` is a container-only branch with sub-branches and no baskets of its own.
fn is_container(tree: &Tree, branch: &Branch) -> bool {
    let has_baskets = branch.write_basket > 0 || !branch.embedded_baskets.is_empty();
    !branch.branches.is_empty()
        && tree.entries > 0
        && (branch.entries < tree.entries || !has_baskets)
}

/// Collect `(name, class_name)` pairs for unreadable branches skipped during tree parsing.
fn unread_branches(tree: &Tree) -> BTreeSet<(&str, &str)> {
    let unread = tree.unread_branches.iter();
    unread
        .map(|branch| (branch.name.as_str(), branch.class_name.as_str()))
        .collect()
}

/// Map every branch in `tree` by its full slash-separated path so identically named sub-branches stay distinct.
fn branches_by_path(tree: &Tree) -> BTreeMap<String, (&Branch, columns::BranchInfo)> {
    let mut names: Vec<&str> = Vec::new();
    let branches = tree.walk().into_iter().zip(columns::inventory(tree));
    branches
        .map(|((depth, branch), info)| {
            names.truncate(depth);
            names.push(&branch.name);
            (names.join("/"), (branch, info))
        })
        .collect()
}

/// Paired branches at the same path from the two trees being compared.
type BranchPair<'t> = (&'t Branch, &'t Branch);

/// Lockstep value comparator for two trees with equal entry counts; returns `Ok(None)` when identical
/// or `Ok(Some(description))` on difference.
struct TreePair<'t, A: ByteSource, B: ByteSource> {
    files: (&'t RootFile<A>, &'t RootFile<B>),
    trees: (&'t Tree, &'t Tree),
    batch_entries: i64,
    tol: f64,
}

impl<A: ByteSource, B: ByteSource> TreePair<'_, A, B> {
    fn batches(&self) -> impl Iterator<Item = (i64, i64)> {
        batches(self.trees.0.entries as u64, self.batch_entries as u64)
            .map(|(first, last)| (first as i64, last as i64))
    }

    /// Compare numeric branches in lockstep.
    fn compare_numeric(&self, pairs: &[BranchPair]) -> crate::Result<Vec<Option<String>>> {
        if pairs.is_empty() {
            return Ok(Vec::new());
        }
        // An error describes a structural difference, after which a branch is not compared further.
        let mut results: Vec<Result<Changes, String>> =
            pairs.iter().map(|_| Ok(Changes::default())).collect();
        let (branches_a, branches_b): (Vec<&Branch>, Vec<&Branch>) = pairs.iter().copied().unzip();
        let (file_a, file_b) = self.files;
        let mut batches_a =
            file_a.iter_branches_fixed(self.trees.0, &branches_a, self.batch_entries)?;
        let mut batches_b =
            file_b.iter_branches_fixed(self.trees.1, &branches_b, self.batch_entries)?;
        while let (Some(batch_a), Some(batch_b)) = (batches_a.next(), batches_b.next()) {
            for (result, (a, b)) in results.iter_mut().zip(batch_a?.iter().zip(&batch_b?)) {
                if let Ok(changes) = result {
                    match compare_values(a, b, self.tol) {
                        Ok(batch) => changes.merge(batch),
                        Err(message) => *result = Err(message),
                    }
                }
            }
            if results.iter().all(Result::is_err) {
                break;
            }
        }
        let describe = |result: Result<Changes, String>| match result {
            Ok(changes) => changes.counted("value"),
            Err(message) => Some(message),
        };
        Ok(results.into_iter().map(describe).collect())
    }

    fn compare_nested(&self, (a, b): BranchPair) -> crate::Result<Option<String>> {
        let mut changes = Changes::default();
        for (first, last) in self.batches() {
            let a = self.files.0.read_nested_range(a, first, last)?;
            let b = self.files.1.read_nested_range(b, first, last)?;
            if a.kind != b.kind {
                let (old, new) = (a.kind.name(), b.kind.name());
                return Ok(Some(format!("nested kind {old} -> {new}")));
            }
            if a.offsets != b.offsets {
                return Ok(Some("nested vector offsets differ".into()));
            }
            match compare_bytes(a.kind, &a.bytes, &b.bytes, self.tol) {
                Some(batch) => changes.merge(batch),
                None => return Ok(Some("nested vector length differs".into())),
            }
        }
        Ok(changes.counted("nested value"))
    }

    /// Compare a branch of strings, string vectors or objects entry by entry.
    fn compare_entries(&self, (a, b): BranchPair, shape: &Shape) -> crate::Result<Option<String>> {
        let (file_a, file_b) = self.files;
        let mut changed = 0;
        for (first, last) in self.batches() {
            changed += match shape {
                Shape::String => count_unequal(
                    &file_a.read_strings(a, first, last)?,
                    &file_b.read_strings(b, first, last)?,
                    String::eq,
                ),
                Shape::VectorString => count_unequal(
                    &file_a.read_string_vectors(a, first, last)?,
                    &file_b.read_string_vectors(b, first, last)?,
                    Vec::eq,
                ),
                _ => count_unequal(
                    &file_a.read_object_range(a, first, last)?,
                    &file_b.read_object_range(b, first, last)?,
                    |a, b| streamed_objects_near(a, b, self.tol),
                ),
            };
        }
        let unit = match shape {
            Shape::String => "string",
            Shape::VectorString => "string-vector",
            _ => "object",
        };
        let entries = self.trees.0.entries;
        Ok((changed > 0).then(|| format!("{changed}/{entries} {unit} entries differ")))
    }
}

// ============================================================================
// Subcommand 5: merge
// ============================================================================

fn cmd_merge(args: &[String], out: &mut impl Write) -> CliResult<u8> {
    let mut positionals = Vec::new();
    let mut codec = None;
    let mut level = None;
    let mut opts = MergeOptions::default();

    let mut parser = ArgParser::new("merge", args);
    while let Some(arg) = parser.next_arg()? {
        match arg {
            Arg::Help => return print_text(out, MERGE_USAGE),
            Arg::Option("--no-fast-copy") => opts.fast_tree_copy = false,
            Arg::Option("--skip-unsupported") => {
                opts.unsupported_policy = UnsupportedObjectPolicy::Skip;
            }
            Arg::Option("-T" | "--no-trees") => opts.skip_trees = true,
            Arg::Option("--compression") => codec = Some(parser.value()?),
            Arg::Option("--level") => level = Some(parser.integer()?),
            Arg::Option("--on-conflict") => {
                opts.metadata_conflict = match parser.value()?.to_ascii_lowercase().as_str() {
                    "keep-first" | "keep_first" => MetadataConflictPolicy::KeepFirst,
                    "error" | "error-on-mismatch" | "error_on_mismatch" => {
                        MetadataConflictPolicy::ErrorOnMismatch
                    }
                    other => {
                        return Err(CliError::Usage(format!(
                            "invalid value '{other}' for --on-conflict (expected keep-first or error)"
                        )));
                    }
                };
            }
            Arg::Option("--include-tree") => parser.comma_list("value", &mut opts.include_trees)?,
            Arg::Option("--exclude-tree") => parser.comma_list("value", &mut opts.exclude_trees)?,
            Arg::Option("--large-file-threshold") => {
                opts.write.large_file_threshold = parser.large_file_threshold()?;
            }
            Arg::Option(other) => return Err(parser.unknown_option(other)),
            Arg::Positional(path) => positionals.push(path),
        }
    }
    if positionals.len() < 2 {
        let expected = "expected <out.root> <in1.root> [<in2.root> ...]";
        return Err(parser.usage_error(expected));
    }
    let (output, inputs) = (positionals[0], &positionals[1..]);
    if let Some(compression) = parse_compression_spec(codec, level, None)? {
        opts = opts.with_compression(compression);
    }

    let report = merge_files(inputs, output, &opts)?;
    writeln!(
        out,
        "Merged {} file{} -> {output}",
        report.files_merged,
        plural(report.files_merged)
    )?;
    writeln!(out, "  directories: {}", report.directories_created)?;
    writeln!(out, "  objects:     {}", report.objects_merged)?;
    writeln!(
        out,
        "  trees:       {} ({} fast-copied, {} re-encoded)",
        report.trees_merged, report.trees_fast_copied, report.trees_reencoded
    )?;
    writeln!(out, "  rntuples:    {}", report.rntuples_merged)?;
    if !report.objects_skipped.is_empty() {
        writeln!(out, "  skipped:     {}", report.objects_skipped.len())?;
    }
    Ok(0)
}

// ============================================================================
// Subcommand 6: to-rntuple
// ============================================================================

/// Whether the colon between `left` and `right` belongs to a Windows drive (`C:\...`).
fn is_windows_drive_split(left: &str, right: &str) -> bool {
    matches!(left.as_bytes(), [drive] if drive.is_ascii_alphabetic())
        && right.starts_with(['\\', '/'])
}

/// Split `<in.root>:<tree>` into the file and the tree path.
fn parse_input_tree_spec(spec: &str) -> CliResult<(&str, &str)> {
    let invalid = |reason: &str| CliError::Usage(format!("invalid input '{spec}': {reason}"));
    // Colons inside the `scheme://authority` of a URL do not separate a tree path.
    let path_start = match spec.split_once("://") {
        None => 0,
        Some((scheme, rest)) => {
            let authority = rest
                .find('/')
                .ok_or_else(|| invalid("missing :<tree> after remote URL"))?;
            scheme.len() + "://".len() + authority
        }
    };
    let colon = spec[path_start..]
        .rfind(':')
        .ok_or_else(|| invalid("expected <in.root>:<tree>"))?;
    let (file, tree) = (&spec[..path_start + colon], &spec[path_start + colon + 1..]);
    if path_start == 0 && is_windows_drive_split(file, tree) {
        Err(invalid("missing :<tree> after file path"))
    } else if file.is_empty() {
        Err(invalid("empty file path before ':'"))
    } else if tree.is_empty() {
        Err(invalid("empty tree path after ':'"))
    } else {
        Ok((file, tree))
    }
}

/// Split `<out.root>[:<name>]` into the file and the RNTuple name.
fn parse_output_ntuple_spec(spec: &str) -> CliResult<(&str, Option<&str>)> {
    let invalid = |reason: &str| CliError::Usage(format!("invalid output '{spec}': {reason}"));
    match spec.rsplit_once(':') {
        None if spec.is_empty() => Err(CliError::Usage("output path cannot be empty".into())),
        None => Ok((spec, None)),
        // The colon belongs to a Windows drive (C:\...) or to a directory name (/a:b/out.root).
        Some((file, name)) if is_windows_drive_split(file, name) || name.contains(['/', '\\']) => {
            Ok((spec, None))
        }
        Some(("", _)) => Err(invalid("empty output file path before ':'")),
        Some((_, "")) => Err(invalid("empty RNTuple name after ':'")),
        Some((file, name)) => Ok((file, Some(name))),
    }
}

fn cmd_to_rntuple(args: &[String], out: &mut impl Write) -> CliResult<u8> {
    let mut positionals = Vec::new();
    let mut codec = None;
    let mut level = None;
    let mut branches = Vec::new();
    let mut opts = ConvertOptions::default();

    let mut parser = ArgParser::new("to-rntuple", args);
    while let Some(arg) = parser.next_arg()? {
        match arg {
            Arg::Help => return print_text(out, TO_RNTUPLE_USAGE),
            Arg::Option("--skip-unsupported") => {
                opts.unsupported_policy = UnsupportedBranchPolicy::Skip;
            }
            Arg::Option("--rvec") => opts.jagged_container = JaggedContainer::RVec,
            Arg::Option("--compression") => codec = Some(parser.value()?),
            Arg::Option("--level") => level = Some(parser.integer()?),
            Arg::Option("--cluster-entries") => opts.cluster_entries = parser.integer()?,
            Arg::Option("--branches") => parser.comma_list("branch name", &mut branches)?,
            Arg::Option("--large-file-threshold") => {
                opts.write_options.large_file_threshold = parser.large_file_threshold()?;
            }
            Arg::Option(other) => return Err(parser.unknown_option(other)),
            Arg::Positional(spec) => positionals.push(spec),
        }
    }
    if positionals.len() < 2 {
        let expected = "expected <in.root>:<tree> [<in2.root>:<tree> ...] <out.root>[:<name>]";
        return Err(parser.usage_error(expected));
    }
    let (in_specs, out_spec) = (
        &positionals[..positionals.len() - 1],
        positionals[positionals.len() - 1],
    );
    let (out_path, out_name) = parse_output_ntuple_spec(out_spec)?;
    let inputs = in_specs.iter().map(|spec| parse_input_tree_spec(spec));
    let inputs = inputs.collect::<CliResult<Vec<_>>>()?;
    if let Some(compression) = parse_compression_spec(codec, level, Some("zstd"))? {
        opts = opts.with_compression(compression);
    }
    if !branches.is_empty() {
        opts.branches = Some(branches);
    }

    let (first_file, first_tree) = inputs[0];
    for (index, (file, tree)) in inputs.iter().enumerate() {
        if tree.trim_matches('/') != first_tree.trim_matches('/') {
            return Err(CliError::Usage(format!(
                "multi-file to-rntuple requires matching tree paths across inputs (input 1 uses '{first_tree}', input {} '{file}' uses '{tree}')",
                index + 1
            )));
        }
    }
    let report = if inputs.len() == 1 {
        let report = tree_to_rntuple_file(first_file, first_tree, out_path, out_name, &opts)?;
        writeln!(out, "Converted {first_file}:{first_tree} -> {out_spec}")?;
        report
    } else {
        let files: Vec<&str> = inputs.iter().map(|(file, _)| *file).collect();
        let report = chain_to_rntuple_file(&files, first_tree, out_path, out_name, &opts)?;
        let count = files.len();
        writeln!(
            out,
            "Converted {count} files (tree '{first_tree}') -> {out_spec}"
        )?;
        report
    };
    writeln!(out, "  entries:  {}", report.entries)?;
    writeln!(out, "  clusters: {}", report.clusters)?;
    writeln!(
        out,
        "  fields:   {} ({})",
        report.fields_converted.len(),
        summarize_list(&report.fields_converted, 12)
    )?;
    if !report.branches_skipped.is_empty() {
        writeln!(out, "  skipped:  {}", report.branches_skipped.len())?;
        for (branch, reason) in &report.branches_skipped {
            writeln!(out, "    - {branch}: {reason}")?;
        }
    }
    Ok(0)
}

/// Format at most `max_shown` items from `items`, summarizing any remaining count.
fn summarize_list(items: &[String], max_shown: usize) -> String {
    if items.is_empty() {
        return "none".into();
    }
    let shown = items[..items.len().min(max_shown)].join(", ");
    match items.len().saturating_sub(max_shown) {
        0 => shown,
        more => format!("{shown}, ... (+{more} more)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_input_tree_specs() {
        assert_eq!(
            parse_input_tree_spec("data.root:Events").unwrap(),
            ("data.root", "Events")
        );
        assert_eq!(
            parse_input_tree_spec("dir/sub/data.root:ntuple/Events").unwrap(),
            ("dir/sub/data.root", "ntuple/Events")
        );
        assert_eq!(
            parse_input_tree_spec(r"C:\data\run.root:Events").unwrap(),
            (r"C:\data\run.root", "Events")
        );
        assert_eq!(
            parse_input_tree_spec("/tmp/run:1/data.root:dir/Events").unwrap(),
            ("/tmp/run:1/data.root", "dir/Events")
        );
        assert_eq!(
            parse_input_tree_spec("root://cmseos.fnal.gov//store/data.root:Events").unwrap(),
            ("root://cmseos.fnal.gov//store/data.root", "Events")
        );
        assert_eq!(
            parse_input_tree_spec("root://cmseos.fnal.gov:1094//store/data.root:dir/Events")
                .unwrap(),
            ("root://cmseos.fnal.gov:1094//store/data.root", "dir/Events")
        );
        assert_eq!(
            parse_input_tree_spec("https://eoscms.cern.ch:443/eos/data.root:Events").unwrap(),
            ("https://eoscms.cern.ch:443/eos/data.root", "Events")
        );
        assert!(parse_input_tree_spec("root://cmseos.fnal.gov:1094//store/data.root").is_err());
        assert!(parse_input_tree_spec("https://eoscms.cern.ch:443/eos/data.root").is_err());
        assert!(parse_input_tree_spec("data.root").is_err());
        assert!(parse_input_tree_spec(r"C:\data\run.root").is_err());
        assert!(parse_input_tree_spec(":Events").is_err());
        assert!(parse_input_tree_spec("data.root:").is_err());
    }

    #[test]
    fn parse_output_ntuple_specs() {
        assert_eq!(
            parse_output_ntuple_spec("out.root").unwrap(),
            ("out.root", None)
        );
        assert_eq!(
            parse_output_ntuple_spec("out.root:Events").unwrap(),
            ("out.root", Some("Events"))
        );
        assert_eq!(
            parse_output_ntuple_spec(r"C:\tmp\out.root").unwrap(),
            (r"C:\tmp\out.root", None)
        );
        assert_eq!(
            parse_output_ntuple_spec(r"C:\tmp\out.root:MyEvents").unwrap(),
            (r"C:\tmp\out.root", Some("MyEvents"))
        );
        assert_eq!(
            parse_output_ntuple_spec("/tmp/run:1/out.root").unwrap(),
            ("/tmp/run:1/out.root", None)
        );
        assert_eq!(
            parse_output_ntuple_spec("/tmp/run:1/out.root:MyEvents").unwrap(),
            ("/tmp/run:1/out.root", Some("MyEvents"))
        );
        assert!(parse_output_ntuple_spec("out.root:").is_err());
        assert!(parse_output_ntuple_spec(":Events").is_err());
    }

    #[test]
    fn parse_compression_options() {
        assert_eq!(parse_compression_spec(None, None, None).unwrap(), None);
        assert_eq!(
            parse_compression_spec(Some("none"), None, None).unwrap(),
            Some(Compression::None)
        );
        assert_eq!(
            parse_compression_spec(Some("zlib"), None, None).unwrap(),
            Some(Compression::Zlib(6))
        );
        assert_eq!(
            parse_compression_spec(Some("lz4"), Some(4), None).unwrap(),
            Some(Compression::Lz4(4))
        );
        assert_eq!(
            parse_compression_spec(Some("zstd"), Some(9), None).unwrap(),
            Some(Compression::Zstd(9))
        );
        assert_eq!(
            parse_compression_spec(None, Some(5), Some("zstd")).unwrap(),
            Some(Compression::Zstd(5))
        );
        assert!(parse_compression_spec(None, Some(3), None).is_err());
        assert!(parse_compression_spec(Some("none"), Some(3), None).is_err());
        assert!(parse_compression_spec(Some("zlib"), Some(10), None).is_err());
        assert!(parse_compression_spec(Some("bogus"), None, None).is_err());
    }

    #[test]
    fn arg_parser_splits_options_values_and_positionals() {
        let args: Vec<String> = ["-n", "3", "--top=4", "-", "a=b", "--", "--top", "-h"]
            .map(String::from)
            .into();
        let mut parser = ArgParser::new("fit", &args);
        let mut seen = Vec::new();
        while let Some(arg) = parser.next_arg().unwrap() {
            seen.push(match arg {
                Arg::Help => "help".to_string(),
                Arg::Option(name) => format!("{name}={}", parser.integer::<usize>().unwrap()),
                Arg::Positional(value) => value.to_string(),
            });
        }
        assert_eq!(seen, ["-n=3", "--top=4", "-", "a=b", "--top", "-h"]);

        // A flag given a value it does not take is unknown, and reported once parsing goes on.
        let args = vec!["--exit-code=yes".to_string()];
        let mut parser = ArgParser::new("diff", &args);
        assert!(matches!(
            parser.next_arg(),
            Ok(Some(Arg::Option("--exit-code")))
        ));
        let Err(CliError::Usage(message)) = parser.next_arg() else {
            panic!("expected a usage error");
        };
        assert_eq!(
            message,
            "unknown option '--exit-code' for 'diff' (run 'hep-root diff --help')"
        );

        // An empty inline value is a value; a missing one is an error.
        let args = vec!["--dir=".to_string(), "--dir".to_string()];
        let mut parser = ArgParser::new("ls", &args);
        parser.next_arg().unwrap();
        assert_eq!(parser.value().unwrap(), "");
        parser.next_arg().unwrap();
        assert!(matches!(parser.value(), Err(CliError::Usage(_))));
    }

    #[test]
    fn number_formats_at_their_edges() {
        for (x, text) in [
            (0.0, "0"),
            (-0.0, "0"),
            (1e-4, "0.0001"),
            (9.99e-5, "9.9900e-5"),
            (-2.5, "-2.5"),
            (999_999.0, "999999"),
            (1e6, "1.0000e6"),
            (f64::NAN, "NaN"),
            (f64::NEG_INFINITY, "-inf"),
        ] {
            assert_eq!(format_num(x), text);
        }
        assert_eq!(format_signed_num(0.5), "+0.5");
        assert_eq!(format_signed_num(-0.0), "0");
        assert_eq!(format_signed_num(f64::NAN), "NaN");
        assert_eq!(format_bound(-1e30), "-inf");
        assert_eq!(format_bound(f64::INFINITY), "+inf");
        assert_eq!(format_bytes(1023), "1023 B");
        assert_eq!(format_bytes(1024), "1.0 KiB");
        assert_eq!(format_bytes(1 << 20), "1.0 MiB");
        assert_eq!(format_bytes(3 << 29), "1.50 GiB");
        assert_eq!(truncate_str("ééééé", 5), "ééééé");
        assert_eq!(truncate_str("éééééé", 5), "éé...");
    }

    #[test]
    fn near_and_changes_treat_nan_and_infinity_as_values() {
        let (nan, inf) = (f64::NAN, f64::INFINITY);
        assert!(near(nan, nan, 0.0) && near(inf, inf, 0.0) && near(0.0, -0.0, 0.0));
        assert!(!near(nan, 1.0, 1e300) && !near(inf, -inf, 1e300) && !near(inf, 1.0, 1e300));
        assert!(near(1.0, 1.5, 0.5) && !near(1.0, 1.5, 0.49));

        let bytes = |values: &[f64]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        let old = bytes(&[1.0, nan, 3.0, 4.0]);
        let compare = |new: &[f64], tol: f64| {
            let changes = compare_bytes(Kind::F64, &old, &bytes(new), tol)?;
            changes.out_of(4, " values")
        };
        assert_eq!(compare(&[1.0, nan, 3.0, 4.0], 0.0), None);
        assert_eq!(
            compare(&[1.5, nan, 1.0, 4.0], 0.5).unwrap(),
            "1/4 values differ, max |diff| = 2"
        );
        assert_eq!(
            compare(&[1.5, 2.0, 1.0, 4.0], 0.0).unwrap(),
            "3/4 values differ, max |diff| = NaN"
        );
        assert!(compare_bytes(Kind::F64, &old, &old[..24], 0.0).is_none());
        // Integers and booleans are compared exactly, whatever the tolerance.
        let changed = compare_bytes(Kind::I16, &[1, 0, 2, 0], &[1, 0, 3, 0], 9.0).unwrap();
        assert_eq!(changed.counted("value").unwrap(), "1 value differ");
        assert!(compare_bytes(Kind::Bool, &[1, 0], &[2, 0], 0.0)
            .unwrap()
            .counted("value")
            .is_none());
    }

    #[test]
    fn field_data_differences_are_described() {
        let ints = |values: &[i32]| {
            FieldData::Values(Values {
                kind: Kind::I32,
                bytes: values
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect(),
                counts: None,
            })
        };
        let strings = |texts: &[&str]| {
            let mut offsets = vec![0];
            let mut bytes = Vec::new();
            for text in texts {
                bytes.extend_from_slice(text.as_bytes());
                offsets.push(bytes.len() as u64);
            }
            FieldData::Strings { offsets, bytes }
        };
        let list = |offsets: &[u64], values: &[i32]| FieldData::Collection {
            offsets: offsets.to_vec(),
            items: Box::new(ints(values)),
        };
        let optional = |valid: &[bool], values: &[i32]| FieldData::Optional {
            valid: valid.to_vec(),
            items: Box::new(ints(values)),
        };
        let array = |size: usize| FieldData::Array {
            size,
            items: Box::new(ints(&[1, 2])),
        };
        let record = |len: usize, members: &[(&str, FieldData)]| FieldData::Record {
            len,
            fields: members
                .iter()
                .map(|(name, data)| (name.to_string(), data.clone()))
                .collect(),
        };
        let variant = |tags: &[u8], alternatives: Vec<FieldData>| FieldData::Variant {
            tags: tags.to_vec(),
            alternatives,
        };

        let cases = [
            (ints(&[1, 2]), ints(&[1, 3]), "1/2 values differ"),
            (ints(&[1, 2]), ints(&[1]), "value count 2 -> 1"),
            (
                strings(&["a", "bc"]),
                strings(&["ab", "c"]),
                "2/2 strings differ",
            ),
            (strings(&["a"]), strings(&[]), "string count 1 -> 0"),
            (
                list(&[0, 1, 2], &[1, 2]),
                list(&[0, 2, 2], &[1, 2]),
                "collection offsets differ",
            ),
            (
                list(&[0, 2], &[1, 2]),
                list(&[0, 2], &[2, 1]),
                "2/2 values differ",
            ),
            (
                record(1, &[("x", ints(&[1]))]),
                record(2, &[("x", ints(&[1]))]),
                "record length 1 -> 2",
            ),
            (
                record(1, &[("x", ints(&[1]))]),
                record(1, &[]),
                "record member count 1 -> 0",
            ),
            (
                record(1, &[("x", ints(&[1]))]),
                record(1, &[("y", ints(&[1]))]),
                "record member x -> y",
            ),
            (
                record(1, &[("x", ints(&[1])), ("y", strings(&["a"]))]),
                record(1, &[("x", ints(&[1])), ("y", strings(&["b"]))]),
                "member y: 1/1 strings differ",
            ),
            (
                variant(&[1], vec![ints(&[1])]),
                variant(&[0], vec![ints(&[1])]),
                "variant tags differ",
            ),
            (
                variant(&[1], vec![ints(&[1])]),
                variant(&[1], vec![]),
                "variant alternatives 1 -> 0",
            ),
            (
                variant(&[1, 2], vec![ints(&[1]), ints(&[5])]),
                variant(&[1, 2], vec![ints(&[1]), ints(&[6])]),
                "alternative 1: 1/1 values differ",
            ),
            (
                optional(&[true, false], &[1]),
                optional(&[false, true], &[1]),
                "optional validity differs",
            ),
            (
                optional(&[true], &[1]),
                optional(&[true], &[2]),
                "1/1 values differ",
            ),
            (array(2), array(1), "array size 2 -> 1"),
            (ints(&[1]), strings(&["1"]), "field data structure differs"),
        ];
        for (a, b, message) in &cases {
            assert_eq!(compare_field_data(a, a, 0.0), Ok(()));
            assert_eq!(compare_field_data(a, b, 0.0).unwrap_err(), *message);
        }
    }

    #[test]
    fn run_captures_streams_and_handles_flush_failure_in_diff_exit_mode() {
        struct FailFlushWriter(io::ErrorKind);
        impl Write for FailFlushWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Err(io::Error::new(self.0, "simulated flush failure"))
            }
        }

        // Empty args prints usage to err and exits 2.
        let mut out = Vec::new();
        let mut err = Vec::new();
        assert_eq!(run(&[], &mut out, &mut err), 2);
        assert!(out.is_empty());
        assert!(String::from_utf8(err).unwrap().contains("USAGE:"));

        // BrokenPipe on flush returns 0 cleanly.
        let mut err_bp = Vec::new();
        assert_eq!(
            run(
                &["--version".into()],
                &mut FailFlushWriter(io::ErrorKind::BrokenPipe),
                &mut err_bp
            ),
            0
        );
        assert!(err_bp.is_empty());

        // Non-BrokenPipe flush failure under `diff --exit-code` exits 2 (not 1!).
        let hist = format!(
            "{}/tests/vectors/histograms.root",
            env!("CARGO_MANIFEST_DIR")
        );
        let mut err_io = Vec::new();
        assert_eq!(
            run(
                &["diff".into(), hist.clone(), hist, "--exit-code".into()],
                &mut FailFlushWriter(io::ErrorKind::Other),
                &mut err_io,
            ),
            2
        );
        assert!(String::from_utf8(err_io)
            .unwrap()
            .contains("simulated flush failure"));
    }

    #[test]
    fn diff_tree_streams_numeric_branches_via_branch_batches_fetching_each_basket_once() {
        use crate::source::MemorySource;
        use crate::write::{Column, Directory, Options, Tree as WriteTree};

        let n = 12_000usize;
        let c0: Vec<f64> = (0..n)
            .map(|i| (i as f64) * 0.25 + ((i * 73) % 97) as f64)
            .collect();
        let c1: Vec<f32> = (0..n)
            .map(|i| (i as f32) * -0.5 + ((i * 31) % 89) as f32)
            .collect();
        let c2: Vec<i32> = (0..n)
            .map(|i| (i as i32).wrapping_mul(2654435761u32 as i32))
            .collect();
        let c3: Vec<u64> = (0..n)
            .map(|i| (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1))
            .collect();
        let c4: Vec<i64> = (0..n)
            .map(|i| -((i as i64).wrapping_mul(1442695040888963407)))
            .collect();
        let c5: Vec<u32> = (0..n)
            .map(|i| (i as u32).wrapping_mul(1664525).wrapping_add(1013904223))
            .collect();
        let c6: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                (0..(i % 4 + 1))
                    .map(|k| i as f32 + 0.125 * k as f32)
                    .collect()
            })
            .collect();
        let c7: Vec<Vec<i32>> = (0..n)
            .map(|i| {
                (0..(i % 3 + 1))
                    .map(|k| (i as i32) * 10 + k as i32)
                    .collect()
            })
            .collect();

        let make_file = |bump_c1: bool| -> Vec<u8> {
            let mut c1_use = c1.clone();
            if bump_c1 {
                c1_use[7_777] += 1.0;
            }
            let mut dir = Directory::new();
            dir.add_tree(WriteTree::new(
                "Events",
                vec![
                    ("c0".into(), Column::F64(c0.clone())),
                    ("c1".into(), Column::F32(c1_use)),
                    ("c2".into(), Column::I32(c2.clone())),
                    ("c3".into(), Column::U64(c3.clone())),
                    ("c4".into(), Column::I64(c4.clone())),
                    ("c5".into(), Column::U32(c5.clone())),
                    ("c6".into(), Column::vec_f32(c6.clone())),
                    ("c7".into(), Column::vec_i32(c7.clone())),
                ],
            ))
            .unwrap();
            let opts = Options {
                compression: Compression::Lz4(1),
                basket_size: 16_384,
                ..Options::default()
            };
            dir.to_bytes("diff_stream.root", &opts).unwrap()
        };

        let raw_a = make_file(false);
        let raw_b = make_file(true);
        let fa = RootFile::open(MemorySource(raw_a)).unwrap();
        let fb = RootFile::open(MemorySource(raw_b)).unwrap();
        let ta = fa.tree("Events").unwrap();
        let mut basket_spans = Vec::new();
        for b in &ta.branches {
            assert!(
                b.write_basket >= 3,
                "expected multiple baskets on {}",
                b.name
            );
            for i in 0..b.write_basket as usize {
                basket_spans.push((b.basket_seek[i] as u64, b.basket_bytes[i] as u64));
            }
        }
        let exact_basket_bytes: u64 = basket_spans.iter().map(|&(_, len)| len).sum();
        let tree_key = fa.tree_key("Events").unwrap();

        fa.trace_ranges(true);
        let before_bytes = fa.stats().bytes;
        let before_ranges = fa.stats().ranges.len();

        let mut comparison = Comparison::new(0.0);
        // Deliberately tiny unaligned batch size (100 entries across 8 branches > LRU cache 6)
        comparison.trees(&fa, &fb, "Events", 100).unwrap();
        let Comparison {
            diffs,
            not_compared,
            ..
        } = comparison;
        assert!(
            not_compared.is_empty(),
            "unexpected not_compared: {not_compared:?}"
        );
        assert_eq!(
            diffs.len(),
            1,
            "expected exactly one diff on c1, got {diffs:?}"
        );
        assert!(
            diffs[0].contains("branch c1") && diffs[0].contains("1 value differ"),
            "got {:?}",
            diffs[0]
        );

        let stats = fa.stats();
        let transferred = stats.bytes - before_bytes;
        let read_ranges = &stats.ranges[before_ranges..];
        for &(seek, len) in &basket_spans {
            let end = seek + len;
            let hits = read_ranges
                .iter()
                .filter(|r| r.offset <= seek && r.offset + r.length >= end)
                .count();
            assert_eq!(
                hits, 1,
                "diff fetched basket {seek}..{end} {hits} times (expected 1)"
            );
        }
        assert!(
            transferred <= exact_basket_bytes + u64::from(tree_key.nbytes) + 4096,
            "diff transferred {transferred} bytes vs exact basket sum {exact_basket_bytes}"
        );
    }
}
