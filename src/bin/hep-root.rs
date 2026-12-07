//! Zero-ROOT pure-Rust CLI for inspecting, diffing, merging, and converting ROOT files.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::env;
use std::fmt;
use std::io::{self, BufWriter, Write};
#[cfg(not(feature = "remote"))]
use std::path::Path;
use std::process::ExitCode;

use hep_root::file::{latest_cycles, Key};
use hep_root::tree::parse_tree;
use hep_root::write::Compression;
use hep_root::{
    chain_to_rntuple_file, classify, merge_files, tree_to_rntuple_file, AnyHistogram, Axis,
    ByteSource, ConvertOptions, Efficiency, EfficiencyStatistic, FitResult, JaggedContainer,
    MergeOptions, MetadataConflictPolicy, ObjectKind, ParameterValue, ProfileBins, RootFile,
    UnsupportedBranchPolicy, UnsupportedObjectPolicy, Variable, WorkspaceDiff,
};

#[cfg(feature = "remote")]
type CliSource = hep_root::AnySource;
#[cfg(not(feature = "remote"))]
type CliSource = hep_root::LocalFile;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_MAX_DEPTH: usize = 32;
const MAX_LIST_DIRS: usize = 4_096;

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

impl From<hep_root::Error> for CliError {
    fn from(err: hep_root::Error) -> Self {
        CliError::Runtime(err.to_string())
    }
}

type CliResult<T> = Result<T, CliError>;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    let mut diff_exit_mode = false;

    let res = dispatch(&args, &mut out, &mut diff_exit_mode);
    let flush_res = out.flush();

    match res {
        Ok(code) => {
            if let Err(err) = flush_res {
                if err.kind() != io::ErrorKind::BrokenPipe {
                    let _ = writeln!(io::stderr(), "error: {err}");
                    return ExitCode::from(1);
                }
            }
            code
        }
        Err(CliError::BrokenPipe) => ExitCode::SUCCESS,
        Err(CliError::Usage(msg)) => {
            let _ = out.flush();
            let _ = writeln!(io::stderr(), "error: {msg}");
            ExitCode::from(2)
        }
        Err(CliError::Runtime(msg)) => {
            let _ = out.flush();
            let _ = writeln!(io::stderr(), "error: {msg}");
            if diff_exit_mode {
                ExitCode::from(2)
            } else {
                ExitCode::from(1)
            }
        }
    }
}

fn dispatch(args: &[String], out: &mut impl Write, diff_exit_mode: &mut bool) -> CliResult<ExitCode> {
    let Some(first) = args.first().map(String::as_str) else {
        let _ = write!(io::stderr(), "{}", main_usage());
        return Ok(ExitCode::from(2));
    };

    match first {
        "-V" | "--version" => {
            if args.len() > 1 {
                return Err(CliError::Usage(format!(
                    "unexpected argument '{}' after {first}",
                    args[1]
                )));
            }
            writeln!(out, "hep-root {VERSION}")?;
            Ok(ExitCode::SUCCESS)
        }
        "-h" | "--help" => {
            write!(out, "{}", main_usage())?;
            Ok(ExitCode::SUCCESS)
        }
        "help" => {
            if let Some(sub) = args.get(1).map(String::as_str) {
                match subcommand_usage(sub) {
                    Some(text) => {
                        write!(out, "{text}")?;
                        Ok(ExitCode::SUCCESS)
                    }
                    None => Err(CliError::Usage(format!(
                        "unknown subcommand '{sub}' (run 'hep-root --help' for usage)"
                    ))),
                }
            } else {
                write!(out, "{}", main_usage())?;
                Ok(ExitCode::SUCCESS)
            }
        }
        "ls" => cmd_ls(&args[1..], out),
        "fit" => cmd_fit(&args[1..], out),
        "eff" => cmd_eff(&args[1..], out),
        "diff" => cmd_diff(&args[1..], out, diff_exit_mode),
        "merge" => cmd_merge(&args[1..], out),
        "to-rntuple" => cmd_to_rntuple(&args[1..], out),
        "proxy" => cmd_proxy(&args[1..], out),
        other => Err(CliError::Usage(format!(
            "unknown subcommand '{other}' (run 'hep-root --help' for usage)"
        ))),
    }
}

fn main_usage() -> &'static str {
    "\
hep-root - Pure-Rust zero-ROOT CLI for ROOT files

USAGE:
    hep-root <COMMAND> [OPTIONS] [ARGS]
    hep-root --version | -V
    hep-root --help | -h

COMMANDS:
    ls          List keys, classes, sizes, and tree/RNTuple entry counts
    fit         Inspect RooFitResult status, parameters, pulls, and correlations
    eff         Display TEfficiency metadata and exact per-bin intervals
    diff        Compare two ROOT files (keys, histograms, profiles, efficiencies, workspaces)
    merge       Merge multiple ROOT files (pure-Rust hadd with fast basket copy)
    to-rntuple  Convert TTree(s) to Format 1.0 ROOT::RNTuple
    proxy       Inspect the local RFC 3820 VOMS grid proxy certificate (--features remote)

Run 'hep-root <COMMAND> --help' for command-specific options.
"
}

fn subcommand_usage(cmd: &str) -> Option<&'static str> {
    Some(match cmd {
        "ls" => LS_USAGE,
        "fit" => FIT_USAGE,
        "eff" => EFF_USAGE,
        "diff" => DIFF_USAGE,
        "merge" => MERGE_USAGE,
        "to-rntuple" => TO_RNTUPLE_USAGE,
        "proxy" => PROXY_USAGE,
        _ => return None,
    })
}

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
    --exit-code            Exit with code 1 if differences are found (0 if identical)
    --tol <EPS>            Absolute floating-point tolerance (default: 0)
    -h, --help             Print help
";

const MERGE_USAGE: &str = "\
Merge multiple ROOT files into one output file

USAGE:
    hep-root merge <out.root> <in1.root> [<in2.root> ...] [OPTIONS]

OPTIONS:
    --compression <codec>         Output codec: none | zlib | lz4 | zstd
    --level <N>                   Compression level (zlib/lz4: 1..=9, zstd: 1..=22)
    --on-conflict <policy>        Metadata conflict policy: keep-first | error (default: keep-first)
    --skip-unsupported            Skip unsupported object classes instead of failing
    --no-fast-copy                Disable fast raw compressed-basket copying for TTrees
    --large-file-threshold <B>    Byte offset for automatic 64-bit TFile upgrade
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
    -h, --help                    Print help
";

// ============================================================================
// Argument parsing & shared formatting helpers
// ============================================================================

fn take_opt_value<'a>(
    args: &'a [String],
    idx: &mut usize,
    flag: &str,
    inline: Option<&'a str>,
) -> CliResult<&'a str> {
    if let Some(val) = inline {
        return Ok(val);
    }
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| CliError::Usage(format!("option '{flag}' requires a value")))
}

fn split_long_opt(arg: &str) -> (&str, Option<&str>) {
    match arg.split_once('=') {
        Some((flag, val)) => (flag, Some(val)),
        None => (arg, None),
    }
}

fn parse_u32_opt(flag: &str, raw: &str) -> CliResult<u32> {
    raw.parse::<u32>()
        .map_err(|_| CliError::Usage(format!("invalid integer for {flag}: '{raw}'")))
}

fn parse_u64_opt(flag: &str, raw: &str) -> CliResult<u64> {
    raw.parse::<u64>()
        .map_err(|_| CliError::Usage(format!("invalid integer for {flag}: '{raw}'")))
}

fn parse_usize_opt(flag: &str, raw: &str) -> CliResult<usize> {
    raw.parse::<usize>()
        .map_err(|_| CliError::Usage(format!("invalid integer for {flag}: '{raw}'")))
}

fn parse_f64_opt(flag: &str, raw: &str) -> CliResult<f64> {
    let val = raw
        .parse::<f64>()
        .map_err(|_| CliError::Usage(format!("invalid number for {flag}: '{raw}'")))?;
    if !val.is_finite() || val < 0.0 {
        return Err(CliError::Usage(format!(
            "{flag} must be a finite non-negative number, got '{raw}'"
        )));
    }
    Ok(val)
}

fn parse_compression_spec(
    codec: Option<&str>,
    level: Option<u32>,
    default_if_level_only: Option<&str>,
) -> CliResult<Option<Compression>> {
    let chosen = match codec {
        Some(c) => Some(c),
        None => match level {
            Some(_) => match default_if_level_only {
                Some(def) => Some(def),
                None => {
                    return Err(CliError::Usage(
                        "--level requires --compression (zlib, lz4, or zstd)".into(),
                    ));
                }
            },
            None => None,
        },
    };

    let Some(name) = chosen else {
        return Ok(None);
    };

    let comp = match name.to_ascii_lowercase().as_str() {
        "none" => {
            if let Some(lvl) = level {
                if lvl != 0 {
                    return Err(CliError::Usage(format!(
                        "--level {lvl} cannot be used with --compression none"
                    )));
                }
            }
            Compression::None
        }
        "zlib" => Compression::Zlib(level.unwrap_or(6)),
        "lz4" => Compression::Lz4(level.unwrap_or(1)),
        "zstd" => Compression::Zstd(level.unwrap_or(3)),
        other => {
            return Err(CliError::Usage(format!(
                "unknown compression codec '{other}' (expected none, zlib, lz4, or zstd)"
            )));
        }
    };

    comp.setting()
        .map_err(|e| CliError::Usage(format!("invalid compression setting: {e}")))?;
    Ok(Some(comp))
}

fn open_root(path: &str) -> CliResult<RootFile<CliSource>> {
    #[cfg(feature = "remote")]
    {
        let src = hep_root::AnySource::open(path)
            .map_err(|e| CliError::Runtime(format!("cannot open '{path}': {e}")))?;
        RootFile::open(src).map_err(|e| CliError::Runtime(format!("cannot read '{path}': {e}")))
    }
    #[cfg(not(feature = "remote"))]
    {
        if hep_root::source::is_remote_url(path) {
            return Err(CliError::Runtime(format!(
                "cannot open remote URL '{path}': rebuild with `--features cli,remote` (or use `pip install hep-root`)"
            )));
        }
        let local = hep_root::LocalFile::open(Path::new(path))
            .map_err(|e| CliError::Runtime(format!("cannot open '{path}': {e}")))?;
        RootFile::open(local).map_err(|e| CliError::Runtime(format!("cannot read '{path}': {e}")))
    }
}

fn cmd_proxy(args: &[String], out: &mut impl Write) -> CliResult<ExitCode> {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        writeln!(
            out,
            "USAGE:\n    hep-root proxy [PATH]\n\nInspect the local (or specified) RFC 3820 VOMS grid proxy certificate."
        )?;
        return Ok(ExitCode::SUCCESS);
    }
    if args.len() > 1 {
        return Err(CliError::Usage(
            "expected at most one optional proxy path for 'proxy'".into(),
        ));
    }
    #[cfg(feature = "remote")]
    {
        let st = hep_root::remote::inspect_proxy(args.first().map(String::as_str));
        writeln!(out, "state:    {}", st.state)?;
        writeln!(out, "usable:   {}", st.usable())?;
        if let Some(p) = &st.path {
            writeln!(out, "path:     {p}")?;
        }
        if let Some(id) = &st.identity {
            writeln!(out, "identity: {id}")?;
        }
        if let Some(vo) = &st.organisation {
            writeln!(out, "vo:       {vo}")?;
        }
        if let Some(exp) = &st.expires {
            writeln!(out, "expires:  {exp}")?;
        }
        if let Some(w) = &st.warning {
            writeln!(out, "warning:  {w}")?;
        }
        writeln!(out, "message:  {}", st.message)?;
        Ok(if st.usable() {
            ExitCode::SUCCESS
        } else {
            ExitCode::from(1)
        })
    }
    #[cfg(not(feature = "remote"))]
    {
        let _ = (args, out);
        Err(CliError::Runtime(
            "'hep-root proxy' requires building with `--features cli,remote`".into(),
        ))
    }
}

fn format_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    if bytes < 1024 {
        format!("{bytes} B")
    } else if (bytes as f64) < MIB {
        format!("{:.1} KiB", bytes as f64 / KIB)
    } else if (bytes as f64) < GIB {
        format!("{:.1} MiB", bytes as f64 / MIB)
    } else {
        format!("{:.2} GiB", bytes as f64 / GIB)
    }
}

fn format_root_version(v: u32) -> String {
    let major = v / 10_000;
    let minor = (v / 100) % 100;
    let patch = v % 100;
    format!("{major}.{minor:02}.{patch:02}")
}

fn clean_zero(x: f64) -> f64 {
    if x == 0.0 {
        0.0
    } else {
        x
    }
}

fn format_num(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x.is_sign_negative() {
            "-inf".into()
        } else {
            "inf".into()
        };
    }
    let x = clean_zero(x);
    let abs = x.abs();
    if abs == 0.0 {
        "0".into()
    } else if !(1e-4..1e6).contains(&abs) {
        format!("{x:.4e}")
    } else if (x - x.round()).abs() < 1e-12 && abs < 1e15 {
        format!("{:.0}", x.round())
    } else {
        let s = format!("{x:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

fn format_signed_num(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    let x = clean_zero(x);
    if x > 0.0 {
        format!("+{}", format_num(x))
    } else {
        format_num(x)
    }
}

fn format_bound(x: f64) -> String {
    if x.is_infinite() {
        if x.is_sign_negative() {
            "-inf".into()
        } else {
            "+inf".into()
        }
    } else if x <= -1e29 {
        "-inf".into()
    } else if x >= 1e29 {
        "+inf".into()
    } else {
        format_num(x)
    }
}

fn truncate_str(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() && max_chars >= 3 {
        let head: String = s.chars().take(max_chars - 3).collect();
        format!("{head}...")
    } else {
        collected
    }
}

fn print_table(
    out: &mut impl Write,
    headers: &[&str],
    rows: &[Vec<String>],
    right_align: &[bool],
) -> CliResult<()> {
    let ncols = headers.len();
    let mut widths: Vec<usize> = headers.iter().map(|h| h.chars().count()).collect();
    for row in rows {
        for (i, cell) in row.iter().enumerate().take(ncols) {
            widths[i] = widths[i].max(cell.chars().count());
        }
    }

    let write_row = |out: &mut dyn Write, cells: &[&str]| -> io::Result<()> {
        for (i, &cell) in cells.iter().enumerate() {
            if i > 0 {
                write!(out, "  ")?;
            }
            let is_last = i + 1 == ncols;
            let right = right_align.get(i).copied().unwrap_or(false);
            let w = widths[i];
            if right {
                write!(out, "{cell:>w$}")?;
            } else if is_last {
                write!(out, "{cell}")?;
            } else {
                write!(out, "{cell:<w$}")?;
            }
        }
        writeln!(out)
    };

    write_row(out, headers)?;
    let sep: Vec<String> = widths.iter().map(|&w| "-".repeat(w)).collect();
    let sep_refs: Vec<&str> = sep.iter().map(String::as_str).collect();
    write_row(out, &sep_refs)?;

    for row in rows {
        let refs: Vec<&str> = row.iter().map(String::as_str).collect();
        write_row(out, &refs)?;
    }
    Ok(())
}

fn join_root_path(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}/{name}")
    }
}

fn is_dir_class(class: &str) -> bool {
    matches!(class, "TDirectory" | "TDirectoryFile") || class.starts_with("TDirectory")
}

/// Discover all latest-cycle keys in the file matching `predicate` in deterministic depth-first order.
fn discover_keys(
    file: &RootFile<CliSource>,
    predicate: impl Fn(&Key) -> bool,
) -> CliResult<Vec<(String, Key)>> {
    let mut out = Vec::new();
    let mut visited_dirs: HashSet<u64> = HashSet::new();
    let mut dirs_opened = 0usize;

    #[allow(clippy::too_many_arguments)]
    fn walk(
        file: &RootFile<CliSource>,
        prefix: &str,
        keys: &[Key],
        depth: usize,
        visited_dirs: &mut HashSet<u64>,
        dirs_opened: &mut usize,
        predicate: &impl Fn(&Key) -> bool,
        out: &mut Vec<(String, Key)>,
    ) -> CliResult<()> {
        for key in latest_cycles(keys) {
            let path = join_root_path(prefix, &key.name);
            if predicate(key) {
                out.push((path.clone(), key.clone()));
            }
            if is_dir_class(&key.class_name)
                && depth < DEFAULT_MAX_DEPTH
                && *dirs_opened < MAX_LIST_DIRS
                && visited_dirs.insert(key.seek_key)
            {
                *dirs_opened += 1;
                if let Ok(subkeys) = file.directory_keys(key) {
                    walk(
                        file,
                        &path,
                        &subkeys,
                        depth + 1,
                        visited_dirs,
                        dirs_opened,
                        predicate,
                        out,
                    )?;
                }
            }
        }
        Ok(())
    }

    walk(
        file,
        "",
        file.keys(),
        0,
        &mut visited_dirs,
        &mut dirs_opened,
        &predicate,
        &mut out,
    )?;
    Ok(out)
}

// ============================================================================
// Subcommand 1: ls
// ============================================================================

struct LsRow {
    key_label: String,
    class_name: String,
    obj_len: u64,
    nbytes: u64,
    info: String,
}

fn cmd_ls(args: &[String], out: &mut impl Write) -> CliResult<ExitCode> {
    let mut file_path: Option<String> = None;
    let mut dir_path = String::new();
    let mut all_cycles = false;
    let mut recursive = true;
    let mut max_depth = DEFAULT_MAX_DEPTH;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if !after_dd {
            if arg == "--" {
                after_dd = true;
                i += 1;
                continue;
            }
            if arg == "-h" || arg == "--help" {
                write!(out, "{LS_USAGE}")?;
                return Ok(ExitCode::SUCCESS);
            }
            if arg == "-r" || arg == "--recursive" {
                recursive = true;
                i += 1;
                continue;
            }
            if arg == "--no-recursive" {
                recursive = false;
                i += 1;
                continue;
            }
            if arg == "--all-cycles" {
                all_cycles = true;
                i += 1;
                continue;
            }
            if arg.starts_with("--") {
                let (flag, inline) = split_long_opt(arg);
                match flag {
                    "--dir" => {
                        dir_path = take_opt_value(args, &mut i, flag, inline)?
                            .trim_matches('/')
                            .to_string();
                        i += 1;
                        continue;
                    }
                    "--max-depth" => {
                        let raw = take_opt_value(args, &mut i, flag, inline)?;
                        max_depth = parse_usize_opt(flag, raw)?;
                        i += 1;
                        continue;
                    }
                    _ => {
                        return Err(CliError::Usage(format!(
                            "unknown option '{flag}' for 'ls' (run 'hep-root ls --help')"
                        )));
                    }
                }
            }
            if arg.starts_with('-') && arg != "-" {
                return Err(CliError::Usage(format!(
                    "unknown option '{arg}' for 'ls' (run 'hep-root ls --help')"
                )));
            }
        }

        if file_path.is_none() {
            file_path = Some(arg.clone());
        } else {
            return Err(CliError::Usage(format!(
                "unexpected positional argument '{arg}' for 'ls'"
            )));
        }
        i += 1;
    }

    let Some(file_path) = file_path else {
        return Err(CliError::Usage(
            "missing required argument <file.root> for 'ls' (run 'hep-root ls --help')".into(),
        ));
    };

    let file = open_root(&file_path)?;
    let start_keys = file.directory_keys_at(&dir_path)?;

    let effective_depth = if recursive { max_depth } else { 0 };
    let mut rows: Vec<LsRow> = Vec::new();
    let mut visited_dirs: HashSet<u64> = HashSet::new();
    let mut dirs_opened = 0usize;
    let mut unopened_dirs = 0usize;

    #[allow(clippy::too_many_arguments)]
    fn collect_ls(
        file: &RootFile<CliSource>,
        prefix: &str,
        keys: &[Key],
        all_cycles: bool,
        depth: usize,
        max_depth: usize,
        visited_dirs: &mut HashSet<u64>,
        dirs_opened: &mut usize,
        unopened_dirs: &mut usize,
        rows: &mut Vec<LsRow>,
    ) {
        let latest = latest_cycles(keys);
        let latest_cycles_map: HashMap<&str, u16> = latest
            .iter()
            .map(|k| (k.name.as_str(), k.cycle))
            .collect();

        let iter_keys: Vec<&Key> = if all_cycles {
            keys.iter().collect()
        } else {
            latest
        };

        for key in iter_keys {
            let full_path = join_root_path(prefix, &key.name);
            let is_latest = latest_cycles_map.get(key.name.as_str()) == Some(&key.cycle);
            let mut subkeys_opt: Option<Vec<Key>> = None;

            let info = match classify(&key.class_name) {
                ObjectKind::Tree => {
                    let entries_res = if is_latest {
                        file.tree_entries(&full_path)
                    } else {
                        tree_entries_for_key(file, key)
                    };
                    match entries_res {
                        Ok(n) => format!("entries={n}"),
                        Err(e) => format!("(unreadable: {e})"),
                    }
                }
                ObjectKind::RNTuple => {
                    if key.class_name == "ROOT::RNTuple" {
                        match file.rntuple(key) {
                            Ok(nt) => format!(
                                "entries={}, clusters={}, fields={}",
                                nt.entries,
                                nt.clusters.len(),
                                nt.top_fields().len()
                            ),
                            Err(e) => format!("(unreadable: {e})"),
                        }
                    } else {
                        "(pre-release RNTuple v0.x)".into()
                    }
                }
                ObjectKind::Directory => {
                    if is_latest && depth < max_depth {
                        if *dirs_opened < MAX_LIST_DIRS {
                            if visited_dirs.insert(key.seek_key) {
                                *dirs_opened += 1;
                                match file.directory_keys(key) {
                                    Ok(sub) => {
                                        let count = if all_cycles {
                                            sub.len()
                                        } else {
                                            latest_cycles(&sub).len()
                                        };
                                        subkeys_opt = Some(sub);
                                        format!("keys={count}")
                                    }
                                    Err(e) => format!("(unreadable dir: {e})"),
                                }
                            } else {
                                "(already visited)".into()
                            }
                        } else {
                            *unopened_dirs += 1;
                            "(dir limit reached)".into()
                        }
                    } else if is_latest {
                        *unopened_dirs += 1;
                        String::new()
                    } else {
                        String::new()
                    }
                }
                _ => {
                    if !key.title.is_empty() && key.title != key.name {
                        truncate_str(&key.title, 48)
                    } else {
                        String::new()
                    }
                }
            };

            rows.push(LsRow {
                key_label: format!("{full_path};{}", key.cycle),
                class_name: key.class_name.clone(),
                obj_len: u64::from(key.obj_len),
                nbytes: u64::from(key.nbytes),
                info,
            });

            if let Some(sub) = subkeys_opt {
                collect_ls(
                    file,
                    &full_path,
                    &sub,
                    all_cycles,
                    depth + 1,
                    max_depth,
                    visited_dirs,
                    dirs_opened,
                    unopened_dirs,
                    rows,
                );
            }
        }
    }

    collect_ls(
        &file,
        &dir_path,
        &start_keys,
        all_cycles,
        0,
        effective_depth,
        &mut visited_dirs,
        &mut dirs_opened,
        &mut unopened_dirs,
        &mut rows,
    );

    let hdr = file.header();
    let dir_note = if dir_path.is_empty() {
        String::new()
    } else {
        format!(", dir: /{dir_path}")
    };
    writeln!(
        out,
        "File: {file_path} (ROOT {}, {}, {} key{}{dir_note})",
        format_root_version(hdr.root_version()),
        format_bytes(file.source().len()),
        rows.len(),
        if rows.len() == 1 { "" } else { "s" }
    )?;

    if rows.is_empty() {
        writeln!(out, "(empty)")?;
    } else {
        let table_rows: Vec<Vec<String>> = rows
            .iter()
            .map(|r| {
                vec![
                    r.key_label.clone(),
                    r.class_name.clone(),
                    format_bytes(r.obj_len),
                    format_bytes(r.nbytes),
                    r.info.clone(),
                ]
            })
            .collect();
        print_table(
            out,
            &["KEY", "CLASS", "SIZE", "DISK", "DETAILS"],
            &table_rows,
            &[false, false, true, true, false],
        )?;
    }

    if unopened_dirs > 0 && recursive {
        writeln!(
            out,
            "Note: {unopened_dirs} subdirectory(ies) not opened (depth/directory limit)."
        )?;
    }

    Ok(ExitCode::SUCCESS)
}

fn tree_entries_for_key(file: &RootFile<CliSource>, key: &Key) -> hep_root::Result<i64> {
    let (object, origin) = file.read_object(key)?;
    if key.class_name == "TTree" {
        if let Some(entries) = hep_root::tree::entries_from_start(&object) {
            return Ok(entries);
        }
        Ok(parse_tree(&object, origin)?.entries)
    } else {
        let mut c = hep_root::cursor::Cursor::new(&object, origin);
        c.version()?;
        let at = c.pos();
        Ok(parse_tree(&object[at..], origin + at as u64)?.entries)
    }
}

// ============================================================================
// Subcommand 2: fit
// ============================================================================

fn cmd_fit(args: &[String], out: &mut impl Write) -> CliResult<ExitCode> {
    let mut positionals: Vec<String> = Vec::new();
    let mut top_n: usize = 10;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if !after_dd {
            if arg == "--" {
                after_dd = true;
                i += 1;
                continue;
            }
            if arg == "-h" || arg == "--help" {
                write!(out, "{FIT_USAGE}")?;
                return Ok(ExitCode::SUCCESS);
            }
            if arg == "-n" {
                let raw = take_opt_value(args, &mut i, "-n", None)?;
                top_n = parse_usize_opt("-n", raw)?;
                i += 1;
                continue;
            }
            if arg.starts_with("--") {
                let (flag, inline) = split_long_opt(arg);
                match flag {
                    "--top" => {
                        let raw = take_opt_value(args, &mut i, flag, inline)?;
                        top_n = parse_usize_opt(flag, raw)?;
                        i += 1;
                        continue;
                    }
                    _ => {
                        return Err(CliError::Usage(format!(
                            "unknown option '{flag}' for 'fit' (run 'hep-root fit --help')"
                        )));
                    }
                }
            }
            if arg.starts_with('-') && arg != "-" {
                return Err(CliError::Usage(format!(
                    "unknown option '{arg}' for 'fit' (run 'hep-root fit --help')"
                )));
            }
        }
        positionals.push(arg.clone());
        i += 1;
    }

    if positionals.is_empty() {
        return Err(CliError::Usage(
            "missing required argument <fitDiagnostics.root> for 'fit' (run 'hep-root fit --help')"
                .into(),
        ));
    }
    if positionals.len() > 2 {
        return Err(CliError::Usage(format!(
            "unexpected positional argument '{}' for 'fit'",
            positionals[2]
        )));
    }

    let file_path = &positionals[0];
    let file = open_root(file_path)?;

    let targets: Vec<(String, FitResult)> = if let Some(key_path) = positionals.get(1) {
        let fit = file.fit_result_at(key_path)?;
        vec![(key_path.trim_matches('/').to_string(), fit)]
    } else {
        let found = discover_keys(&file, |k| classify(&k.class_name) == ObjectKind::FitResult)?;
        if found.is_empty() {
            return Err(CliError::Runtime(format!(
                "no RooFitResult keys found in '{file_path}'"
            )));
        }
        let mut results = Vec::with_capacity(found.len());
        for (path, key) in found {
            results.push((path, file.fit_result(&key)?));
        }
        results
    };

    for (idx, (path, fit)) in targets.iter().enumerate() {
        if idx > 0 {
            writeln!(out)?;
        }
        print_fit_result(out, path, fit, top_n)?;
    }

    Ok(ExitCode::SUCCESS)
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

fn format_var_error(v: &Variable) -> String {
    if v.has_asym_error {
        if v.has_error {
            format!(
                "±{} ({}/+{})",
                format_num(v.error),
                format_num(v.error_low),
                format_num(v.error_high)
            )
        } else {
            format!(
                "{}/+{}",
                format_num(v.error_low),
                format_num(v.error_high)
            )
        }
    } else if v.has_error {
        format!("±{}", format_num(v.error))
    } else {
        "-".into()
    }
}

fn compute_pull(final_var: &Variable, init_var: Option<&Variable>) -> Option<(f64, f64, f64)> {
    let init = init_var?;
    let denom = if init.has_error && init.error > 0.0 && init.error.is_finite() {
        init.error
    } else if final_var.has_error && final_var.error > 0.0 && final_var.error.is_finite() {
        final_var.error
    } else {
        return None;
    };
    let pull = (final_var.value - init.value) / denom;
    if pull.is_finite() {
        Some((init.value, denom, pull))
    } else {
        None
    }
}

fn print_fit_result(
    out: &mut impl Write,
    key_path: &str,
    fit: &FitResult,
    top_n: usize,
) -> CliResult<()> {
    if key_path == fit.name {
        writeln!(out, "FitResult: {}", fit.name)?;
    } else {
        writeln!(out, "FitResult: {} (key: {key_path})", fit.name)?;
    }
    if !fit.title.is_empty() && fit.title != fit.name {
        writeln!(out, "  title:         {}", fit.title)?;
    }
    writeln!(
        out,
        "  status:        {} ({})",
        fit.status,
        if fit.status == 0 { "converged" } else { "non-zero" }
    )?;
    writeln!(
        out,
        "  covQual:       {} ({})",
        fit.covariance_quality,
        cov_qual_label(fit.covariance_quality)
    )?;
    writeln!(out, "  minNll:        {:.6}", fit.min_nll)?;
    writeln!(out, "  edm:           {:.6e}", fit.edm)?;
    writeln!(out, "  invalidNll:    {}", fit.invalid_nll)?;

    if fit.status_history.is_empty() {
        writeln!(out, "  statusHistory: (none)")?;
    } else {
        let hist: Vec<String> = fit
            .status_history
            .iter()
            .map(|(label, code)| format!("{label}={code}"))
            .collect();
        writeln!(out, "  statusHistory: {}", hist.join(", "))?;
    }
    writeln!(
        out,
        "  parameters:    {} floating, {} constant",
        fit.final_parameters.len(),
        fit.constant_parameters.len()
    )?;

    let init_by_name: HashMap<&str, &Variable> = fit
        .initial_parameters
        .iter()
        .map(|v| (v.name.as_str(), v))
        .collect();

    // Final parameters table
    writeln!(out)?;
    writeln!(out, "Final parameters ({}):", fit.final_parameters.len())?;
    let mut pulls: Vec<(&str, f64, f64, f64, f64)> = Vec::new();
    if fit.final_parameters.is_empty() {
        writeln!(out, "  (none)")?;
    } else {
        let mut rows = Vec::with_capacity(fit.final_parameters.len());
        for p in &fit.final_parameters {
            let pull_str = match compute_pull(p, init_by_name.get(p.name.as_str()).copied()) {
                Some((init_val, err, pull)) => {
                    pulls.push((p.name.as_str(), init_val, p.value, err, pull));
                    format!("{pull:+.3}")
                }
                None => "-".into(),
            };
            rows.push(vec![
                p.name.clone(),
                format_num(p.value),
                format_var_error(p),
                format!("[{}, {}]", format_bound(p.min), format_bound(p.max)),
                pull_str,
            ]);
        }
        print_table(
            out,
            &["NAME", "VALUE", "ERROR", "RANGE", "PULL"],
            &rows,
            &[false, true, false, false, true],
        )?;
    }

    if !fit.constant_parameters.is_empty() {
        writeln!(out)?;
        writeln!(out, "Constant parameters ({}):", fit.constant_parameters.len())?;
        let mut rows = Vec::with_capacity(fit.constant_parameters.len());
        for p in &fit.constant_parameters {
            rows.push(vec![
                p.name.clone(),
                format_num(p.value),
                format!("[{}, {}]", format_bound(p.min), format_bound(p.max)),
            ]);
        }
        print_table(
            out,
            &["NAME", "VALUE", "RANGE"],
            &rows,
            &[false, true, false],
        )?;
    }

    // Top pulls sorted by |pull|
    if top_n > 0 && !pulls.is_empty() {
        pulls.sort_by(|a, b| {
            b.4.abs()
                .total_cmp(&a.4.abs())
                .then_with(|| a.0.cmp(b.0))
        });
        let shown = pulls.len().min(top_n);
        writeln!(out)?;
        writeln!(out, "Top pulls (top {shown} of {}):", pulls.len())?;
        let rows: Vec<Vec<String>> = pulls
            .iter()
            .take(shown)
            .map(|&(name, init_val, final_val, err, pull)| {
                vec![
                    name.to_string(),
                    format_num(init_val),
                    format_num(final_val),
                    format_num(err),
                    format!("{pull:+.3}"),
                ]
            })
            .collect();
        print_table(
            out,
            &["NAME", "INIT", "FINAL", "ERR", "PULL"],
            &rows,
            &[false, true, true, true, true],
        )?;
    }

    // Top off-diagonal correlations
    let n = fit.final_parameters.len();
    if top_n > 0 && n >= 2 && fit.correlation.len() == n * n {
        let mut corrs: Vec<(&str, &str, f64)> = Vec::new();
        for r in 0..n {
            for c in (r + 1)..n {
                let val = fit.correlation[r * n + c];
                if val.is_finite() {
                    corrs.push((
                        fit.final_parameters[r].name.as_str(),
                        fit.final_parameters[c].name.as_str(),
                        val,
                    ));
                }
            }
        }
        corrs.sort_by(|a, b| {
            b.2.abs()
                .total_cmp(&a.2.abs())
                .then_with(|| a.0.cmp(b.0))
                .then_with(|| a.1.cmp(b.1))
        });
        let shown = corrs.len().min(top_n);
        if shown > 0 {
            writeln!(out)?;
            writeln!(
                out,
                "Top off-diagonal correlations (top {shown} of {}):",
                corrs.len()
            )?;
            let rows: Vec<Vec<String>> = corrs
                .iter()
                .take(shown)
                .map(|&(a, b, corr)| vec![a.to_string(), b.to_string(), format!("{corr:+.4}")])
                .collect();
            print_table(
                out,
                &["PARAM A", "PARAM B", "CORR"],
                &rows,
                &[false, false, true],
            )?;
        }
    }

    Ok(())
}

// ============================================================================
// Subcommand 3: eff
// ============================================================================

fn cmd_eff(args: &[String], out: &mut impl Write) -> CliResult<ExitCode> {
    let mut positionals: Vec<String> = Vec::new();
    let mut all_bins = false;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if !after_dd {
            if arg == "--" {
                after_dd = true;
                i += 1;
                continue;
            }
            if arg == "-h" || arg == "--help" {
                write!(out, "{EFF_USAGE}")?;
                return Ok(ExitCode::SUCCESS);
            }
            if arg == "--all-bins" {
                all_bins = true;
                i += 1;
                continue;
            }
            if arg.starts_with('-') && arg != "-" {
                return Err(CliError::Usage(format!(
                    "unknown option '{arg}' for 'eff' (run 'hep-root eff --help')"
                )));
            }
        }
        positionals.push(arg.clone());
        i += 1;
    }

    if positionals.is_empty() {
        return Err(CliError::Usage(
            "missing required argument <file.root> for 'eff' (run 'hep-root eff --help')".into(),
        ));
    }
    if positionals.len() > 2 {
        return Err(CliError::Usage(format!(
            "unexpected positional argument '{}' for 'eff'",
            positionals[2]
        )));
    }

    let file_path = &positionals[0];
    let file = open_root(file_path)?;

    let targets: Vec<(String, Efficiency)> = if let Some(key_path) = positionals.get(1) {
        let eff = file.efficiency_at(key_path)?;
        vec![(key_path.trim_matches('/').to_string(), eff)]
    } else {
        let found = discover_keys(&file, |k| classify(&k.class_name) == ObjectKind::Efficiency)?;
        if found.is_empty() {
            return Err(CliError::Runtime(format!(
                "no TEfficiency keys found in '{file_path}'"
            )));
        }
        let mut results = Vec::with_capacity(found.len());
        for (path, key) in found {
            results.push((path, file.efficiency(&key)?));
        }
        results
    };

    for (idx, (path, eff)) in targets.iter().enumerate() {
        if idx > 0 {
            writeln!(out)?;
        }
        print_efficiency(out, path, eff, all_bins)?;
    }

    Ok(ExitCode::SUCCESS)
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

fn format_interval_cells(eff: &Efficiency, bin: usize) -> (String, String, String) {
    match eff.interval(bin) {
        Ok(iv) => {
            let e_str = if iv.efficiency.is_nan() {
                "NaN".into()
            } else {
                format!("{:.6}", clean_zero(iv.efficiency))
            };
            let lo_str = if iv.error_low.is_nan() {
                "NaN".into()
            } else {
                format!("-{:.6}", clean_zero(iv.error_low))
            };
            let hi_str = if iv.error_up.is_nan() {
                "NaN".into()
            } else {
                format!("+{:.6}", clean_zero(iv.error_up))
            };
            (e_str, lo_str, hi_str)
        }
        Err(_) => ("err".into(), "-".into(), "-".into()),
    }
}

fn print_efficiency(
    out: &mut impl Write,
    key_path: &str,
    eff: &Efficiency,
    all_bins: bool,
) -> CliResult<()> {
    if key_path == eff.name {
        writeln!(out, "Efficiency: {}", eff.name)?;
    } else {
        writeln!(out, "Efficiency: {} (key: {key_path})", eff.name)?;
    }
    if !eff.title.is_empty() && eff.title != eff.name {
        writeln!(out, "  title:            {}", eff.title)?;
    }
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

    let passed = eff.passed.contents();
    let total = eff.total.contents();

    match &eff.total {
        AnyHistogram::One(h) => {
            let edges = h.x_axis.bin_edges();
            let bin_range = if all_bins { 0..=h.bins + 1 } else { 1..=h.bins };
            let mut rows = Vec::new();
            for bin in bin_range {
                let range_str = if bin == 0 {
                    "underflow".into()
                } else if bin > h.bins {
                    "overflow".into()
                } else {
                    format!(
                        "[{}, {})",
                        format_num(edges[bin - 1]),
                        format_num(edges[bin])
                    )
                };
                let p = passed.get(bin).copied().unwrap_or(0.0);
                let t = total.get(bin).copied().unwrap_or(0.0);
                let (e_str, lo_str, hi_str) = format_interval_cells(eff, bin);
                rows.push(vec![
                    bin.to_string(),
                    range_str,
                    format_num(p),
                    format_num(t),
                    e_str,
                    lo_str,
                    hi_str,
                ]);
            }
            print_table(
                out,
                &[
                    "BIN",
                    "RANGE",
                    "PASSED",
                    "TOTAL",
                    "EFFICIENCY",
                    "-ERR_LOW",
                    "+ERR_HIGH",
                ],
                &rows,
                &[true, false, true, true, true, true, true],
            )?;
        }
        AnyHistogram::Two(h) => {
            let (nx, ny) = (h.x_axis.bins, h.y_axis.bins);
            let mut rows = Vec::new();
            let ix_range = if all_bins { 0..=nx + 1 } else { 1..=nx };
            let iy_range = if all_bins { 0..=ny + 1 } else { 1..=ny };
            for iy in iy_range {
                for ix in ix_range.clone() {
                    if let Some(bin) = h.cell(ix, iy) {
                        let p = passed.get(bin).copied().unwrap_or(0.0);
                        let t = total.get(bin).copied().unwrap_or(0.0);
                        let (e_str, lo_str, hi_str) = format_interval_cells(eff, bin);
                        rows.push(vec![
                            bin.to_string(),
                            format!("({ix}, {iy})"),
                            format_num(p),
                            format_num(t),
                            e_str,
                            lo_str,
                            hi_str,
                        ]);
                    }
                }
            }
            print_table(
                out,
                &[
                    "BIN",
                    "COORD",
                    "PASSED",
                    "TOTAL",
                    "EFFICIENCY",
                    "-ERR_LOW",
                    "+ERR_HIGH",
                ],
                &rows,
                &[true, false, true, true, true, true, true],
            )?;
        }
        AnyHistogram::Three(h) => {
            let (nx, ny, nz) = (h.x_axis.bins, h.y_axis.bins, h.z_axis.bins);
            let mut rows = Vec::new();
            let ix_range = if all_bins { 0..=nx + 1 } else { 1..=nx };
            let iy_range = if all_bins { 0..=ny + 1 } else { 1..=ny };
            let iz_range = if all_bins { 0..=nz + 1 } else { 1..=nz };
            for iz in iz_range {
                for iy in iy_range.clone() {
                    for ix in ix_range.clone() {
                        if let Some(bin) = h.cell(ix, iy, iz) {
                            let p = passed.get(bin).copied().unwrap_or(0.0);
                            let t = total.get(bin).copied().unwrap_or(0.0);
                            let (e_str, lo_str, hi_str) = format_interval_cells(eff, bin);
                            rows.push(vec![
                                bin.to_string(),
                                format!("({ix}, {iy}, {iz})"),
                                format_num(p),
                                format_num(t),
                                e_str,
                                lo_str,
                                hi_str,
                            ]);
                        }
                    }
                }
            }
            print_table(
                out,
                &[
                    "BIN",
                    "COORD",
                    "PASSED",
                    "TOTAL",
                    "EFFICIENCY",
                    "-ERR_LOW",
                    "+ERR_HIGH",
                ],
                &rows,
                &[true, false, true, true, true, true, true],
            )?;
        }
    }

    Ok(())
}

// ============================================================================
// Subcommand 4: diff
// ============================================================================

fn cmd_diff(
    args: &[String],
    out: &mut impl Write,
    diff_exit_mode: &mut bool,
) -> CliResult<ExitCode> {
    let mut positionals: Vec<String> = Vec::new();
    let mut exit_code = false;
    let mut tol = 0.0f64;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if !after_dd {
            if arg == "--" {
                after_dd = true;
                i += 1;
                continue;
            }
            if arg == "-h" || arg == "--help" {
                write!(out, "{DIFF_USAGE}")?;
                return Ok(ExitCode::SUCCESS);
            }
            if arg == "--exit-code" {
                exit_code = true;
                *diff_exit_mode = true;
                i += 1;
                continue;
            }
            if arg.starts_with("--") {
                let (flag, inline) = split_long_opt(arg);
                match flag {
                    "--tol" => {
                        let raw = take_opt_value(args, &mut i, flag, inline)?;
                        tol = parse_f64_opt(flag, raw)?;
                        i += 1;
                        continue;
                    }
                    _ => {
                        return Err(CliError::Usage(format!(
                            "unknown option '{flag}' for 'diff' (run 'hep-root diff --help')"
                        )));
                    }
                }
            }
            if arg.starts_with('-') && arg != "-" {
                return Err(CliError::Usage(format!(
                    "unknown option '{arg}' for 'diff' (run 'hep-root diff --help')"
                )));
            }
        }
        positionals.push(arg.clone());
        i += 1;
    }

    if positionals.len() < 2 {
        return Err(CliError::Usage(
            "expected <a.root> <b.root> for 'diff' (run 'hep-root diff --help')".into(),
        ));
    }
    if positionals.len() > 2 {
        return Err(CliError::Usage(format!(
            "unexpected positional argument '{}' for 'diff'",
            positionals[2]
        )));
    }

    let file_a = open_root(&positionals[0])?;
    let file_b = open_root(&positionals[1])?;

    let keys_a = collect_all_latest_keys(&file_a)?;
    let keys_b = collect_all_latest_keys(&file_b)?;

    let all_paths: BTreeSet<&str> = keys_a
        .keys()
        .chain(keys_b.keys())
        .map(String::as_str)
        .collect();

    let mut diff_count = 0usize;

    for path in all_paths {
        match (keys_a.get(path), keys_b.get(path)) {
            (Some(ka), None) => {
                writeln!(out, "- {path} ({})", ka.class_name)?;
                diff_count += 1;
            }
            (None, Some(kb)) => {
                writeln!(out, "+ {path} ({})", kb.class_name)?;
                diff_count += 1;
            }
            (Some(ka), Some(kb)) => {
                let same_class = ka.class_name == kb.class_name
                    || (is_dir_class(&ka.class_name) && is_dir_class(&kb.class_name));
                if !same_class {
                    writeln!(
                        out,
                        "~ {path}: class changed {} -> {}",
                        ka.class_name, kb.class_name
                    )?;
                    diff_count += 1;
                    continue;
                }
                let details = diff_matching_object(&file_a, &file_b, path, ka, kb, tol)?;
                if !details.is_empty() {
                    writeln!(out, "~ {path} ({}):", ka.class_name)?;
                    for line in details {
                        writeln!(out, "    {line}")?;
                    }
                    diff_count += 1;
                }
            }
            (None, None) => {}
        }
    }

    if diff_count == 0 {
        writeln!(out, "No differences found.")?;
        Ok(ExitCode::SUCCESS)
    } else {
        writeln!(
            out,
            "Found {diff_count} difference{}.",
            if diff_count == 1 { "" } else { "s" }
        )?;
        if exit_code {
            Ok(ExitCode::from(1))
        } else {
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn collect_all_latest_keys(file: &RootFile<CliSource>) -> CliResult<BTreeMap<String, Key>> {
    let mut map = BTreeMap::new();
    let mut visited: HashSet<u64> = HashSet::new();
    let mut dirs_opened = 0usize;

    fn walk(
        file: &RootFile<CliSource>,
        prefix: &str,
        keys: &[Key],
        depth: usize,
        visited: &mut HashSet<u64>,
        dirs_opened: &mut usize,
        out: &mut BTreeMap<String, Key>,
    ) -> CliResult<()> {
        for key in latest_cycles(keys) {
            let path = join_root_path(prefix, &key.name);
            out.insert(path.clone(), key.clone());
            if is_dir_class(&key.class_name)
                && depth < DEFAULT_MAX_DEPTH
                && *dirs_opened < MAX_LIST_DIRS
                && visited.insert(key.seek_key)
            {
                *dirs_opened += 1;
                let sub = file.directory_keys(key)?;
                walk(file, &path, &sub, depth + 1, visited, dirs_opened, out)?;
            }
        }
        Ok(())
    }

    walk(file, "", file.keys(), 0, &mut visited, &mut dirs_opened, &mut map)?;
    Ok(map)
}

fn f64_near(a: f64, b: f64, tol: f64) -> bool {
    if a.is_nan() && b.is_nan() {
        return true;
    }
    if a == b {
        return true;
    }
    if tol > 0.0 {
        (a - b).abs() <= tol
    } else {
        false
    }
}

fn diff_slice_stats(a: &[f64], b: &[f64], tol: f64) -> Option<(usize, f64, f64)> {
    if a.len() != b.len() {
        return None;
    }
    let mut changed = 0usize;
    let mut max_abs = 0.0f64;
    let mut sum_diff = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if !f64_near(x, y, tol) {
            changed += 1;
            let d = y - x;
            if d.is_nan() || max_abs.is_nan() {
                max_abs = f64::NAN;
            } else {
                max_abs = max_abs.max(d.abs());
            }
            sum_diff += d;
        }
    }
    Some((changed, max_abs, sum_diff))
}

fn diff_axis(label: &str, a: &Axis, b: &Axis, tol: f64, out: &mut Vec<String>) {
    if a.bins != b.bins {
        out.push(format!("{label}-axis bins: {} -> {}", a.bins, b.bins));
        return;
    }
    let edges_a = a.bin_edges();
    let edges_b = b.bin_edges();
    if edges_a.len() != edges_b.len()
        || edges_a
            .iter()
            .zip(&edges_b)
            .any(|(&x, &y)| !f64_near(x, y, tol))
    {
        out.push(format!(
            "{label}-axis edges differ: [{}, {}] ({} bins) -> [{}, {}] ({} bins)",
            format_num(a.min),
            format_num(a.max),
            a.bins,
            format_num(b.min),
            format_num(b.max),
            b.bins
        ));
    }
    if a.labels != b.labels {
        out.push(format!(
            "{label}-axis labels differ ({} -> {} labels)",
            a.labels.len(),
            b.labels.len()
        ));
    }
}

fn diff_any_histogram(prefix: &str, a: &AnyHistogram, b: &AnyHistogram, tol: f64, out: &mut Vec<String>) {
    if a.dimension() != b.dimension() {
        out.push(format!(
            "{prefix}dimension: {}D -> {}D",
            a.dimension(),
            b.dimension()
        ));
        return;
    }
    let dim = a.dimension();
    let axes_a = a.axes();
    let axes_b = b.axes();
    let names = ["x", "y", "z"];
    for d in 0..dim {
        let axis_label = format!("{prefix}{}", names[d]);
        diff_axis(&axis_label, axes_a[d], axes_b[d], tol, out);
    }

    if !f64_near(a.entries(), b.entries(), tol) {
        out.push(format!(
            "{prefix}entries: {} -> {} (diff {})",
            format_num(a.entries()),
            format_num(b.entries()),
            format_signed_num(b.entries() - a.entries())
        ));
    }

    match diff_slice_stats(a.contents(), b.contents(), tol) {
        None => {
            out.push(format!(
                "{prefix}cell count: {} -> {}",
                a.contents().len(),
                b.contents().len()
            ));
        }
        Some((changed, max_abs, sum_diff)) if changed > 0 => {
            out.push(format!(
                "{prefix}bins: {changed}/{} differ, max |diff| = {}, sum diff = {}",
                a.contents().len(),
                format_num(max_abs),
                format_signed_num(sum_diff)
            ));
        }
        _ => {}
    }

    let sa = a.sumw2();
    let sb = b.sumw2();
    if sa.is_empty() != sb.is_empty() {
        out.push(format!(
            "{prefix}sumw2 presence: {} -> {}",
            !sa.is_empty(),
            !sb.is_empty()
        ));
    } else if !sa.is_empty() {
        if let Some((changed, max_abs, sum_diff)) = diff_slice_stats(sa, sb, tol) {
            if changed > 0 {
                out.push(format!(
                    "{prefix}sumw2: {changed}/{} differ, max |diff| = {}, sum diff = {}",
                    sa.len(),
                    format_num(max_abs),
                    format_signed_num(sum_diff)
                ));
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn diff_profile_common(
    dim: usize,
    axes_a: [&Axis; 3],
    axes_b: [&Axis; 3],
    entries_a: f64,
    entries_b: f64,
    bins_a: &ProfileBins,
    bins_b: &ProfileBins,
    range_a: (f64, f64),
    range_b: (f64, f64),
    tol: f64,
    out: &mut Vec<String>,
) {
    let names = ["x", "y", "z"];
    for d in 0..dim {
        diff_axis(names[d], axes_a[d], axes_b[d], tol, out);
    }
    if bins_a.error_mode != bins_b.error_mode {
        out.push(format!(
            "error_mode: {:?} -> {:?}",
            bins_a.error_mode, bins_b.error_mode
        ));
    }
    if !f64_near(range_a.0, range_b.0, tol) || !f64_near(range_a.1, range_b.1, tol) {
        out.push(format!(
            "value range: [{}, {}] -> [{}, {}]",
            format_num(range_a.0),
            format_num(range_a.1),
            format_num(range_b.0),
            format_num(range_b.1)
        ));
    }
    if !f64_near(entries_a, entries_b, tol) {
        out.push(format!(
            "entries: {} -> {} (diff {})",
            format_num(entries_a),
            format_num(entries_b),
            format_signed_num(entries_b - entries_a)
        ));
    }
    if let Some((changed, max_abs, sum_diff)) =
        diff_slice_stats(&bins_a.bin_entries, &bins_b.bin_entries, tol)
    {
        if changed > 0 {
            out.push(format!(
                "bin_entries: {changed}/{} differ, max |diff| = {}, sum diff = {}",
                bins_a.bin_entries.len(),
                format_num(max_abs),
                format_signed_num(sum_diff)
            ));
        }
    }
    if let Some((changed, max_abs, sum_diff)) =
        diff_slice_stats(&bins_a.sum_wy, &bins_b.sum_wy, tol)
    {
        if changed > 0 {
            out.push(format!(
                "sum_wy: {changed}/{} differ, max |diff| = {}, sum diff = {}",
                bins_a.sum_wy.len(),
                format_num(max_abs),
                format_signed_num(sum_diff)
            ));
        }
    }
    if bins_a.bin_entries.len() == bins_b.bin_entries.len() {
        let means_a: Vec<f64> = (0..bins_a.bin_entries.len())
            .map(|c| bins_a.content(c))
            .collect();
        let means_b: Vec<f64> = (0..bins_b.bin_entries.len())
            .map(|c| bins_b.content(c))
            .collect();
        if let Some((changed, max_abs, _)) = diff_slice_stats(&means_a, &means_b, tol) {
            if changed > 0 {
                out.push(format!(
                    "bin means: {changed}/{} differ, max |diff| = {}",
                    means_a.len(),
                    format_num(max_abs)
                ));
            }
        }
    }
    if let Some((changed, max_abs, _)) = diff_slice_stats(&bins_a.sum_wy2, &bins_b.sum_wy2, tol) {
        if changed > 0 {
            out.push(format!(
                "sum_wy2: {changed}/{} differ, max |diff| = {}",
                bins_a.sum_wy2.len(),
                format_num(max_abs)
            ));
        }
    }
    if bins_a.bin_sumw2.is_empty() != bins_b.bin_sumw2.is_empty() {
        out.push(format!(
            "bin_sumw2 presence: {} -> {}",
            !bins_a.bin_sumw2.is_empty(),
            !bins_b.bin_sumw2.is_empty()
        ));
    } else if !bins_a.bin_sumw2.is_empty() {
        if let Some((changed, max_abs, _)) =
            diff_slice_stats(&bins_a.bin_sumw2, &bins_b.bin_sumw2, tol)
        {
            if changed > 0 {
                out.push(format!(
                    "bin_sumw2: {changed}/{} differ, max |diff| = {}",
                    bins_a.bin_sumw2.len(),
                    format_num(max_abs)
                ));
            }
        }
    }
}

fn diff_efficiency(a: &Efficiency, b: &Efficiency, tol: f64, out: &mut Vec<String>) {
    if a.dimension() != b.dimension() {
        out.push(format!("dimension: {}D -> {}D", a.dimension(), b.dimension()));
    }
    if a.statistic != b.statistic {
        out.push(format!(
            "statistic: {} -> {}",
            efficiency_stat_name(a.statistic),
            efficiency_stat_name(b.statistic)
        ));
    }
    if !f64_near(a.confidence_level, b.confidence_level, tol) {
        out.push(format!(
            "confidence_level: {} -> {}",
            format_num(a.confidence_level),
            format_num(b.confidence_level)
        ));
    }
    if a.uses_weights != b.uses_weights {
        out.push(format!("weighted: {} -> {}", a.uses_weights, b.uses_weights));
    }
    if a.is_bayesian != b.is_bayesian {
        out.push(format!("bayesian: {} -> {}", a.is_bayesian, b.is_bayesian));
    }
    if a.posterior_mode != b.posterior_mode {
        out.push(format!(
            "posterior_mode: {} -> {}",
            a.posterior_mode, b.posterior_mode
        ));
    }
    if a.shortest_interval != b.shortest_interval {
        out.push(format!(
            "shortest_interval: {} -> {}",
            a.shortest_interval, b.shortest_interval
        ));
    }
    if a.uses_bin_prior != b.uses_bin_prior {
        out.push(format!(
            "uses_bin_prior: {} -> {}",
            a.uses_bin_prior, b.uses_bin_prior
        ));
    }
    if !f64_near(a.beta_alpha, b.beta_alpha, tol) || !f64_near(a.beta_beta, b.beta_beta, tol) {
        out.push(format!(
            "beta prior: ({}, {}) -> ({}, {})",
            format_num(a.beta_alpha),
            format_num(a.beta_beta),
            format_num(b.beta_alpha),
            format_num(b.beta_beta)
        ));
    }
    if !f64_near(a.weight, b.weight, tol) {
        out.push(format!(
            "weight: {} -> {}",
            format_num(a.weight),
            format_num(b.weight)
        ));
    }
    diff_any_histogram("passed.", &a.passed, &b.passed, tol, out);
    diff_any_histogram("total.", &a.total, &b.total, tol, out);
}

fn format_param_value(v: &ParameterValue) -> String {
    match v {
        ParameterValue::Bool(b) => b.to_string(),
        ParameterValue::Int(i) => i.to_string(),
        ParameterValue::UInt(u) => u.to_string(),
        ParameterValue::Float(f) => format_num(*f),
        other => format!("{other:?}"),
    }
}

fn param_value_eq(a: &ParameterValue, b: &ParameterValue, tol: f64) -> bool {
    match (a, b) {
        (ParameterValue::Bool(x), ParameterValue::Bool(y)) => x == y,
        (ParameterValue::Int(x), ParameterValue::Int(y)) => x == y,
        (ParameterValue::UInt(x), ParameterValue::UInt(y)) => x == y,
        (ParameterValue::Float(x), ParameterValue::Float(y)) => f64_near(*x, *y, tol),
        _ => a == b,
    }
}

fn format_workspace_diff(diff: &WorkspaceDiff, out: &mut Vec<String>) {
    for v in &diff.variables_added {
        out.push(format!(
            "+ variable {} = {} (range [{}, {}])",
            v.name,
            format_num(v.value),
            format_bound(v.min),
            format_bound(v.max)
        ));
    }
    for v in &diff.variables_removed {
        out.push(format!(
            "- variable {} = {}",
            v.name,
            format_num(v.value)
        ));
    }
    for vd in &diff.variables_changed {
        let mut parts = Vec::new();
        if vd.value_changed {
            parts.push(format!(
                "value {} -> {}",
                format_num(vd.old.value),
                format_num(vd.new.value)
            ));
        }
        if vd.error_changed {
            parts.push(format!(
                "error {} -> {}",
                format_var_error(&vd.old),
                format_var_error(&vd.new)
            ));
        }
        if vd.range_changed {
            parts.push(format!(
                "range [{}, {}] -> [{}, {}]",
                format_bound(vd.old.min),
                format_bound(vd.old.max),
                format_bound(vd.new.min),
                format_bound(vd.new.max)
            ));
        }
        if vd.constant_changed {
            parts.push(format!(
                "constant {} -> {}",
                vd.old.constant, vd.new.constant
            ));
        }
        out.push(format!("~ variable {}: {}", vd.name, parts.join(", ")));
    }

    for c in &diff.categories_added {
        out.push(format!("+ category {} ({} states)", c.name, c.states.len()));
    }
    for c in &diff.categories_removed {
        out.push(format!("- category {} ({} states)", c.name, c.states.len()));
    }
    for cd in &diff.categories_changed {
        let mut parts = Vec::new();
        if cd.states_changed {
            parts.push(format!(
                "states {:?} -> {:?}",
                cd.old.states, cd.new.states
            ));
        }
        if cd.index_changed {
            parts.push(format!("index {} -> {}", cd.old.index, cd.new.index));
        }
        out.push(format!("~ category {}: {}", cd.name, parts.join(", ")));
    }

    for n in &diff.nodes_added {
        out.push(format!("+ node {} ({})", n.name, n.class_name));
    }
    for n in &diff.nodes_removed {
        out.push(format!("- node {} ({})", n.name, n.class_name));
    }
    for nd in &diff.nodes_changed {
        out.push(format!(
            "~ node {}: class {} -> {}",
            nd.name, nd.old_class, nd.new_class
        ));
    }

    let fmt_opt_u64 = |v: Option<u64>| v.map_or_else(|| "?".into(), |n| n.to_string());
    let fmt_opt_f64 = |v: Option<f64>| v.map_or_else(|| "?".into(), format_num);
    fn fmt_opt_str(v: &Option<String>) -> &str {
        v.as_deref().unwrap_or("none")
    }

    for d in &diff.datasets_added {
        out.push(format!(
            "+ dataset {} ({}, entries={})",
            d.name,
            d.class_name,
            fmt_opt_u64(d.entries)
        ));
    }
    for d in &diff.datasets_removed {
        out.push(format!(
            "- dataset {} ({}, entries={})",
            d.name,
            d.class_name,
            fmt_opt_u64(d.entries)
        ));
    }
    for dd in &diff.datasets_changed {
        let mut parts = Vec::new();
        if dd.old.class_name != dd.new.class_name {
            parts.push(format!("class {} -> {}", dd.old.class_name, dd.new.class_name));
        }
        if dd.old.entries != dd.new.entries {
            parts.push(format!(
                "entries {} -> {}",
                fmt_opt_u64(dd.old.entries),
                fmt_opt_u64(dd.new.entries)
            ));
        }
        if dd.old.sum_entries != dd.new.sum_entries {
            parts.push(format!(
                "sum_entries {} -> {}",
                fmt_opt_f64(dd.old.sum_entries),
                fmt_opt_f64(dd.new.sum_entries)
            ));
        }
        if dd.old.weight_variable != dd.new.weight_variable {
            parts.push(format!(
                "weight_var {} -> {}",
                fmt_opt_str(&dd.old.weight_variable),
                fmt_opt_str(&dd.new.weight_variable)
            ));
        }
        if parts.is_empty() {
            parts.push("data contents changed".into());
        }
        out.push(format!("~ dataset {}: {}", dd.name, parts.join(", ")));
    }

    for s in &diff.snapshots_added {
        out.push(format!(
            "+ snapshot {} ({} member{})",
            s.name,
            s.members.len(),
            if s.members.len() == 1 { "" } else { "s" }
        ));
    }
    for s in &diff.snapshots_removed {
        out.push(format!(
            "- snapshot {} ({} member{})",
            s.name,
            s.members.len(),
            if s.members.len() == 1 { "" } else { "s" }
        ));
    }
    for sd in &diff.snapshots_changed {
        let mut parts = Vec::new();
        if !sd.members_added.is_empty() {
            parts.push(format!("+members [{}]", sd.members_added.join(", ")));
        }
        if !sd.members_removed.is_empty() {
            parts.push(format!("-members [{}]", sd.members_removed.join(", ")));
        }
        if !sd.variables_changed.is_empty() {
            let names: Vec<String> = sd
                .variables_changed
                .iter()
                .map(|v| {
                    format!(
                        "{}: {} -> {}",
                        v.name,
                        format_num(v.old.value),
                        format_num(v.new.value)
                    )
                })
                .collect();
            parts.push(format!("changed [{}]", names.join(", ")));
        }
        out.push(format!("~ snapshot {}: {}", sd.name, parts.join("; ")));
    }
}

fn diff_matching_object(
    file_a: &RootFile<CliSource>,
    file_b: &RootFile<CliSource>,
    path: &str,
    ka: &Key,
    kb: &Key,
    tol: f64,
) -> CliResult<Vec<String>> {
    let mut diffs = Vec::new();
    match classify(&ka.class_name) {
        ObjectKind::Directory => {}
        ObjectKind::Histogram { .. } => {
            let ha = file_a.any_histogram(ka)?;
            let hb = file_b.any_histogram(kb)?;
            diff_any_histogram("", &ha, &hb, tol, &mut diffs);
        }
        ObjectKind::Profile { dimension: 1 } => {
            let pa = file_a.profile(ka)?;
            let pb = file_b.profile(kb)?;
            diff_profile_common(
                1,
                [&pa.histogram.x_axis, &pa.histogram.y_axis, &pa.histogram.z_axis],
                [&pb.histogram.x_axis, &pb.histogram.y_axis, &pb.histogram.z_axis],
                pa.histogram.entries,
                pb.histogram.entries,
                &pa.bins,
                &pb.bins,
                (pa.y_min, pa.y_max),
                (pb.y_min, pb.y_max),
                tol,
                &mut diffs,
            );
        }
        ObjectKind::Profile { dimension: 2 } => {
            let pa = file_a.profile2d(ka)?;
            let pb = file_b.profile2d(kb)?;
            diff_profile_common(
                2,
                [&pa.histogram.x_axis, &pa.histogram.y_axis, &pa.histogram.z_axis],
                [&pb.histogram.x_axis, &pb.histogram.y_axis, &pb.histogram.z_axis],
                pa.histogram.entries,
                pb.histogram.entries,
                &pa.bins,
                &pb.bins,
                (pa.z_min, pa.z_max),
                (pb.z_min, pb.z_max),
                tol,
                &mut diffs,
            );
        }
        ObjectKind::Profile { dimension: 3 } => {
            let pa = file_a.profile3d(ka)?;
            let pb = file_b.profile3d(kb)?;
            diff_profile_common(
                3,
                [&pa.histogram.x_axis, &pa.histogram.y_axis, &pa.histogram.z_axis],
                [&pb.histogram.x_axis, &pb.histogram.y_axis, &pb.histogram.z_axis],
                pa.histogram.entries,
                pb.histogram.entries,
                &pa.bins,
                &pb.bins,
                (pa.t_min, pa.t_max),
                (pb.t_min, pb.t_max),
                tol,
                &mut diffs,
            );
        }
        ObjectKind::Efficiency => {
            let ea = file_a.efficiency(ka)?;
            let eb = file_b.efficiency(kb)?;
            diff_efficiency(&ea, &eb, tol, &mut diffs);
        }
        ObjectKind::Parameter => {
            let pa = file_a.parameter(ka)?;
            let pb = file_b.parameter(kb)?;
            if !param_value_eq(&pa.value, &pb.value, tol) {
                diffs.push(format!(
                    "value: {} -> {}",
                    format_param_value(&pa.value),
                    format_param_value(&pb.value)
                ));
            }
        }
        ObjectKind::ObjString => {
            let sa = file_a.obj_string(ka)?;
            let sb = file_b.obj_string(kb)?;
            if sa.value != sb.value {
                diffs.push(format!("value: {:?} -> {:?}", sa.value, sb.value));
            }
        }
        ObjectKind::Named => {
            let na = file_a.named(ka)?;
            let nb = file_b.named(kb)?;
            if na.name != nb.name {
                diffs.push(format!("name: {:?} -> {:?}", na.name, nb.name));
            }
            if na.title != nb.title {
                diffs.push(format!("title: {:?} -> {:?}", na.title, nb.title));
            }
        }
        ObjectKind::Workspace => {
            let wa = file_a.workspace_at(path)?;
            let wb = file_b.workspace_at(path)?;
            let ws_diff = wa.diff(&wb);
            if !ws_diff.is_empty() {
                format_workspace_diff(&ws_diff, &mut diffs);
            }
        }
        ObjectKind::FitResult => {
            let fa = file_a.fit_result(ka)?;
            let fb = file_b.fit_result(kb)?;
            if fa.status != fb.status {
                diffs.push(format!("status: {} -> {}", fa.status, fb.status));
            }
            if fa.covariance_quality != fb.covariance_quality {
                diffs.push(format!(
                    "covQual: {} -> {}",
                    fa.covariance_quality, fb.covariance_quality
                ));
            }
            if !f64_near(fa.min_nll, fb.min_nll, tol) {
                diffs.push(format!(
                    "minNll: {} -> {}",
                    format_num(fa.min_nll),
                    format_num(fb.min_nll)
                ));
            }
            let map_b: HashMap<&str, &Variable> = fb
                .final_parameters
                .iter()
                .map(|v| (v.name.as_str(), v))
                .collect();
            let map_a: HashMap<&str, &Variable> = fa
                .final_parameters
                .iter()
                .map(|v| (v.name.as_str(), v))
                .collect();
            for v in &fb.final_parameters {
                if !map_a.contains_key(v.name.as_str()) {
                    diffs.push(format!("+ param {} = {}", v.name, format_num(v.value)));
                }
            }
            for va in &fa.final_parameters {
                match map_b.get(va.name.as_str()) {
                    None => diffs.push(format!("- param {} = {}", va.name, format_num(va.value))),
                    Some(vb) => {
                        if !f64_near(va.value, vb.value, tol) || !f64_near(va.error, vb.error, tol)
                        {
                            diffs.push(format!(
                                "~ param {}: {} ({}) -> {} ({})",
                                va.name,
                                format_num(va.value),
                                format_var_error(va),
                                format_num(vb.value),
                                format_var_error(vb)
                            ));
                        }
                    }
                }
            }
        }
        ObjectKind::Tree => {
            let ta = file_a.tree_at(path)?;
            let tb = file_b.tree_at(path)?;
            if ta.entries != tb.entries {
                diffs.push(format!("entries: {} -> {}", ta.entries, tb.entries));
            }
            let branches_a: BTreeSet<&str> = ta.walk().into_iter().map(|(_, b)| b.name.as_str()).collect();
            let branches_b: BTreeSet<&str> = tb.walk().into_iter().map(|(_, b)| b.name.as_str()).collect();
            for b in branches_a.difference(&branches_b) {
                diffs.push(format!("- branch {b}"));
            }
            for b in branches_b.difference(&branches_a) {
                diffs.push(format!("+ branch {b}"));
            }
        }
        ObjectKind::RNTuple if ka.class_name == "ROOT::RNTuple" => {
            let na = file_a.rntuple(ka)?;
            let nb = file_b.rntuple(kb)?;
            if na.entries != nb.entries {
                diffs.push(format!("entries: {} -> {}", na.entries, nb.entries));
            }
            if na.clusters.len() != nb.clusters.len() {
                diffs.push(format!(
                    "clusters: {} -> {}",
                    na.clusters.len(),
                    nb.clusters.len()
                ));
            }
            let fields_a: BTreeMap<String, &str> = na
                .walk()
                .into_iter()
                .map(|(p, f)| (p, f.type_name.as_str()))
                .collect();
            let fields_b: BTreeMap<String, &str> = nb
                .walk()
                .into_iter()
                .map(|(p, f)| (p, f.type_name.as_str()))
                .collect();
            for (f, ty) in &fields_a {
                match fields_b.get(f) {
                    None => diffs.push(format!("- field {f} ({ty})")),
                    Some(ty_b) if ty_b != ty => {
                        diffs.push(format!("~ field {f}: type {ty} -> {ty_b}"));
                    }
                    _ => {}
                }
            }
            for (f, ty) in &fields_b {
                if !fields_a.contains_key(f) {
                    diffs.push(format!("+ field {f} ({ty})"));
                }
            }
        }
        ObjectKind::Graph => {
            let ga = file_a.graph(ka)?;
            let gb = file_b.graph(kb)?;
            if ga.x.len() != gb.x.len() {
                diffs.push(format!("points: {} -> {}", ga.x.len(), gb.x.len()));
            } else {
                if let Some((c, m, _)) = diff_slice_stats(&ga.x, &gb.x, tol) {
                    if c > 0 {
                        diffs.push(format!(
                            "x: {c}/{} points differ, max |diff| = {}",
                            ga.x.len(),
                            format_num(m)
                        ));
                    }
                }
                if let Some((c, m, _)) = diff_slice_stats(&ga.y, &gb.y, tol) {
                    if c > 0 {
                        diffs.push(format!(
                            "y: {c}/{} points differ, max |diff| = {}",
                            ga.y.len(),
                            format_num(m)
                        ));
                    }
                }
            }
        }
        _ => {}
    }
    Ok(diffs)
}

// ============================================================================
// Subcommand 5: merge
// ============================================================================

fn cmd_merge(args: &[String], out: &mut impl Write) -> CliResult<ExitCode> {
    let mut positionals: Vec<String> = Vec::new();
    let mut codec: Option<String> = None;
    let mut level: Option<u32> = None;
    let mut on_conflict = MetadataConflictPolicy::KeepFirst;
    let mut unsupported_policy = UnsupportedObjectPolicy::Error;
    let mut fast_copy = true;
    let mut large_file_threshold: Option<u64> = None;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if !after_dd {
            if arg == "--" {
                after_dd = true;
                i += 1;
                continue;
            }
            if arg == "-h" || arg == "--help" {
                write!(out, "{MERGE_USAGE}")?;
                return Ok(ExitCode::SUCCESS);
            }
            if arg == "--no-fast-copy" {
                fast_copy = false;
                i += 1;
                continue;
            }
            if arg == "--skip-unsupported" {
                unsupported_policy = UnsupportedObjectPolicy::Skip;
                i += 1;
                continue;
            }
            if arg.starts_with("--") {
                let (flag, inline) = split_long_opt(arg);
                match flag {
                    "--compression" => {
                        codec = Some(take_opt_value(args, &mut i, flag, inline)?.to_string());
                        i += 1;
                        continue;
                    }
                    "--level" => {
                        let raw = take_opt_value(args, &mut i, flag, inline)?;
                        level = Some(parse_u32_opt(flag, raw)?);
                        i += 1;
                        continue;
                    }
                    "--on-conflict" => {
                        let raw = take_opt_value(args, &mut i, flag, inline)?;
                        on_conflict = match raw.to_ascii_lowercase().as_str() {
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
                        i += 1;
                        continue;
                    }
                    "--large-file-threshold" => {
                        let raw = take_opt_value(args, &mut i, flag, inline)?;
                        large_file_threshold = Some(parse_u64_opt(flag, raw)?);
                        i += 1;
                        continue;
                    }
                    _ => {
                        return Err(CliError::Usage(format!(
                            "unknown option '{flag}' for 'merge' (run 'hep-root merge --help')"
                        )));
                    }
                }
            }
            if arg.starts_with('-') && arg != "-" {
                return Err(CliError::Usage(format!(
                    "unknown option '{arg}' for 'merge' (run 'hep-root merge --help')"
                )));
            }
        }
        positionals.push(arg.clone());
        i += 1;
    }

    if positionals.len() < 2 {
        return Err(CliError::Usage(
            "expected <out.root> <in1.root> [<in2.root> ...] for 'merge' (run 'hep-root merge --help')"
                .into(),
        ));
    }

    let mut opts = MergeOptions::default()
        .with_metadata_conflict(on_conflict)
        .with_unsupported_policy(unsupported_policy)
        .with_fast_tree_copy(fast_copy);

    if let Some(comp) = parse_compression_spec(codec.as_deref(), level, None)? {
        opts = opts.with_compression(comp);
    }
    if let Some(threshold) = large_file_threshold {
        opts = opts.with_large_file_threshold(threshold);
    }

    let output = &positionals[0];
    let inputs = &positionals[1..];
    let report = merge_files(inputs, output, &opts)?;

    writeln!(
        out,
        "Merged {} file{} -> {output}",
        report.files_merged,
        if report.files_merged == 1 { "" } else { "s" }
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

    Ok(ExitCode::SUCCESS)
}

// ============================================================================
// Subcommand 6: to-rntuple
// ============================================================================

fn is_windows_drive_split(left: &str, right: &str) -> bool {
    left.len() == 1
        && left.as_bytes()[0].is_ascii_alphabetic()
        && (right.starts_with('\\') || right.starts_with('/'))
}

fn parse_input_tree_spec(spec: &str) -> Result<(String, String), String> {
    // For URLs (scheme://authority/path:tree), ignore colons inside `scheme://authority`.
    let search_start = if let Some(scheme_pos) = spec.find("://") {
        let after_scheme = scheme_pos + 3;
        match spec[after_scheme..].find('/') {
            Some(rel) => after_scheme + rel,
            None => {
                return Err(format!(
                    "invalid input '{spec}': missing :<tree> after remote URL"
                ));
            }
        }
    } else {
        0
    };
    let tail = &spec[search_start..];
    let Some((tail_left, tree)) = tail.rsplit_once(':') else {
        return Err(format!(
            "invalid input '{spec}': expected <in.root>:<tree>"
        ));
    };
    let split_idx = search_start + tail_left.len();
    let file = &spec[..split_idx];
    if search_start == 0 && is_windows_drive_split(file, tree) {
        return Err(format!(
            "invalid input '{spec}': missing :<tree> after file path"
        ));
    }
    if file.is_empty() {
        return Err(format!("invalid input '{spec}': empty file path before ':'"));
    }
    if tree.is_empty() {
        return Err(format!("invalid input '{spec}': empty tree path after ':'"));
    }
    Ok((file.to_string(), tree.to_string()))
}

fn parse_output_ntuple_spec(spec: &str) -> Result<(String, Option<String>), String> {
    let Some((left, right)) = spec.rsplit_once(':') else {
        if spec.is_empty() {
            return Err("output path cannot be empty".into());
        }
        return Ok((spec.to_string(), None));
    };
    // Colon belongs to a Windows drive letter (C:\...) or a directory component (/a:b/out.root).
    if is_windows_drive_split(left, right) || right.contains('/') || right.contains('\\') {
        return Ok((spec.to_string(), None));
    }
    if left.is_empty() {
        return Err(format!(
            "invalid output '{spec}': empty output file path before ':'"
        ));
    }
    if right.is_empty() {
        return Err(format!(
            "invalid output '{spec}': empty RNTuple name after ':'"
        ));
    }
    Ok((left.to_string(), Some(right.to_string())))
}

fn cmd_to_rntuple(args: &[String], out: &mut impl Write) -> CliResult<ExitCode> {
    let mut positionals: Vec<String> = Vec::new();
    let mut codec: Option<String> = None;
    let mut level: Option<u32> = None;
    let mut cluster_entries: Option<u64> = None;
    let mut branches: Vec<String> = Vec::new();
    let mut branches_specified = false;
    let mut skip_unsupported = false;
    let mut use_rvec = false;
    let mut after_dd = false;

    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if !after_dd {
            if arg == "--" {
                after_dd = true;
                i += 1;
                continue;
            }
            if arg == "-h" || arg == "--help" {
                write!(out, "{TO_RNTUPLE_USAGE}")?;
                return Ok(ExitCode::SUCCESS);
            }
            if arg == "--skip-unsupported" {
                skip_unsupported = true;
                i += 1;
                continue;
            }
            if arg == "--rvec" {
                use_rvec = true;
                i += 1;
                continue;
            }
            if arg.starts_with("--") {
                let (flag, inline) = split_long_opt(arg);
                match flag {
                    "--compression" => {
                        codec = Some(take_opt_value(args, &mut i, flag, inline)?.to_string());
                        i += 1;
                        continue;
                    }
                    "--level" => {
                        let raw = take_opt_value(args, &mut i, flag, inline)?;
                        level = Some(parse_u32_opt(flag, raw)?);
                        i += 1;
                        continue;
                    }
                    "--cluster-entries" => {
                        let raw = take_opt_value(args, &mut i, flag, inline)?;
                        cluster_entries = Some(parse_u64_opt(flag, raw)?);
                        i += 1;
                        continue;
                    }
                    "--branches" => {
                        let raw = take_opt_value(args, &mut i, flag, inline)?;
                        branches_specified = true;
                        for piece in raw.split(',') {
                            let trimmed = piece.trim();
                            if trimmed.is_empty() {
                                return Err(CliError::Usage(format!(
                                    "empty branch name in --branches '{raw}'"
                                )));
                            }
                            branches.push(trimmed.to_string());
                        }
                        i += 1;
                        continue;
                    }
                    _ => {
                        return Err(CliError::Usage(format!(
                            "unknown option '{flag}' for 'to-rntuple' (run 'hep-root to-rntuple --help')"
                        )));
                    }
                }
            }
            if arg.starts_with('-') && arg != "-" {
                return Err(CliError::Usage(format!(
                    "unknown option '{arg}' for 'to-rntuple' (run 'hep-root to-rntuple --help')"
                )));
            }
        }
        positionals.push(arg.clone());
        i += 1;
    }

    if positionals.len() < 2 {
        return Err(CliError::Usage(
            "expected <in.root>:<tree> [<in2.root>:<tree> ...] <out.root>[:<name>] for 'to-rntuple' (run 'hep-root to-rntuple --help')"
                .into(),
        ));
    }

    let (out_spec, in_specs) = positionals
        .split_last()
        .expect("positionals has at least 2 items");
    let (out_path, out_name) =
        parse_output_ntuple_spec(out_spec).map_err(CliError::Usage)?;

    let mut inputs: Vec<(String, String)> = Vec::with_capacity(in_specs.len());
    for spec in in_specs {
        inputs.push(parse_input_tree_spec(spec).map_err(CliError::Usage)?);
    }

    let mut opts = ConvertOptions::default();
    if let Some(comp) = parse_compression_spec(codec.as_deref(), level, Some("zstd"))? {
        opts = opts.with_compression(comp);
    }
    if let Some(ce) = cluster_entries {
        opts = opts.with_cluster_entries(ce);
    }
    if branches_specified {
        opts = opts.with_branches(branches);
    }
    if skip_unsupported {
        opts = opts.with_unsupported_policy(UnsupportedBranchPolicy::Skip);
    }
    if use_rvec {
        opts = opts.with_jagged_container(JaggedContainer::RVec);
    }

    let report = if inputs.len() == 1 {
        let (in_file, tree_path) = &inputs[0];
        tree_to_rntuple_file(in_file, tree_path, &out_path, out_name.as_deref(), &opts)?
    } else {
        let first_tree = inputs[0].1.trim_matches('/');
        for (idx, (path, tree)) in inputs.iter().enumerate().skip(1) {
            if tree.trim_matches('/') != first_tree {
                return Err(CliError::Usage(format!(
                    "multi-file to-rntuple requires matching tree paths across inputs (input 1 uses '{}', input {} '{}' uses '{}')",
                    inputs[0].1,
                    idx + 1,
                    path,
                    tree
                )));
            }
        }
        let paths: Vec<&str> = inputs.iter().map(|(p, _)| p.as_str()).collect();
        chain_to_rntuple_file(&paths, &inputs[0].1, &out_path, out_name.as_deref(), &opts)?
    };

    let target_label = match &out_name {
        Some(name) => format!("{out_path}:{name}"),
        None => out_path.clone(),
    };
    if inputs.len() == 1 {
        writeln!(
            out,
            "Converted {}:{} -> {target_label}",
            inputs[0].0, inputs[0].1
        )?;
    } else {
        writeln!(
            out,
            "Converted {} files (tree '{}') -> {target_label}",
            inputs.len(),
            inputs[0].1
        )?;
    }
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

    Ok(ExitCode::SUCCESS)
}

fn summarize_list(items: &[String], max_shown: usize) -> String {
    if items.is_empty() {
        return "none".into();
    }
    if items.len() <= max_shown {
        items.join(", ")
    } else {
        let head = items[..max_shown].join(", ");
        format!("{head}, ... (+{} more)", items.len() - max_shown)
    }
}

// Keep Display unused warning clean if needed.
impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CliError::Usage(m) | CliError::Runtime(m) => f.write_str(m),
            CliError::BrokenPipe => f.write_str("broken pipe"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_input_tree_specs() {
        assert_eq!(
            parse_input_tree_spec("data.root:Events").unwrap(),
            ("data.root".into(), "Events".into())
        );
        assert_eq!(
            parse_input_tree_spec("dir/sub/data.root:ntuple/Events").unwrap(),
            ("dir/sub/data.root".into(), "ntuple/Events".into())
        );
        assert_eq!(
            parse_input_tree_spec(r"C:\data\run.root:Events").unwrap(),
            (r"C:\data\run.root".into(), "Events".into())
        );
        assert_eq!(
            parse_input_tree_spec("/tmp/run:1/data.root:dir/Events").unwrap(),
            ("/tmp/run:1/data.root".into(), "dir/Events".into())
        );
        assert_eq!(
            parse_input_tree_spec("root://cmseos.fnal.gov//store/data.root:Events").unwrap(),
            ("root://cmseos.fnal.gov//store/data.root".into(), "Events".into())
        );
        assert_eq!(
            parse_input_tree_spec("root://cmseos.fnal.gov:1094//store/data.root:dir/Events").unwrap(),
            ("root://cmseos.fnal.gov:1094//store/data.root".into(), "dir/Events".into())
        );
        assert_eq!(
            parse_input_tree_spec("https://eoscms.cern.ch:443/eos/data.root:Events").unwrap(),
            ("https://eoscms.cern.ch:443/eos/data.root".into(), "Events".into())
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
            ("out.root".into(), None)
        );
        assert_eq!(
            parse_output_ntuple_spec("out.root:Events").unwrap(),
            ("out.root".into(), Some("Events".into()))
        );
        assert_eq!(
            parse_output_ntuple_spec(r"C:\tmp\out.root").unwrap(),
            (r"C:\tmp\out.root".into(), None)
        );
        assert_eq!(
            parse_output_ntuple_spec(r"C:\tmp\out.root:MyEvents").unwrap(),
            (r"C:\tmp\out.root".into(), Some("MyEvents".into()))
        );
        assert_eq!(
            parse_output_ntuple_spec("/tmp/run:1/out.root").unwrap(),
            ("/tmp/run:1/out.root".into(), None)
        );
        assert_eq!(
            parse_output_ntuple_spec("/tmp/run:1/out.root:MyEvents").unwrap(),
            ("/tmp/run:1/out.root".into(), Some("MyEvents".into()))
        );
        assert!(parse_output_ntuple_spec("out.root:").is_err());
        assert!(parse_output_ntuple_spec(":Events").is_err());
    }

    #[test]
    fn parse_compression_options() {
        assert_eq!(
            parse_compression_spec(None, None, None).unwrap(),
            None
        );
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
}
