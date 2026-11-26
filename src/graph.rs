//! Graphs (`TGraph`, `TGraphErrors`, `TGraphAsymmErrors`): points and their errors.
//!
//! A `TGraph` (version 5, what ROOT 6.38 writes, or version 4, what uproot writes) is its `TNamed`, line, fill and
//! marker attributes, `fNpoints`, `fX` and `fY` (each a byte that is 1 when the array is there, then `fNpoints`
//! doubles), `fFunctions` and `fHistogram` (object pointers, skipped by their byte counts), `fMinimum`, `fMaximum`
//! and, from version 5, `fOption`. A `TGraphErrors` (version 3) adds `fEX` and `fEY` after its `TGraph` base, a
//! `TGraphAsymmErrors` (version 3) `fEXlow`, `fEXhigh`, `fEYlow` and `fEYhigh`, each laid out as `fX`. Other
//! versions are refused with `Error::Unsupported`.

use crate::cursor::Cursor;
use crate::error::{Error, Result};
use crate::streamed::{count, counted_f64, counted_version, exact, skip_pointer, tnamed};

/// A `TGraph`, `TGraphErrors` or `TGraphAsymmErrors`, as written. Every vector has one value per point, except
/// the errors of a plain `TGraph`, which are empty.
#[derive(Debug, Clone, PartialEq)]
pub struct Graph {
    /// `TGraph`, `TGraphErrors` or `TGraphAsymmErrors`.
    pub class_name: String,
    pub name: String,
    pub title: String,
    /// `fX`, `fY`.
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// `fEXlow` of a `TGraphAsymmErrors`, `fEX` of a `TGraphErrors`.
    pub ex_low: Vec<f64>,
    /// `fEXhigh` of a `TGraphAsymmErrors`, `fEX` of a `TGraphErrors`.
    pub ex_high: Vec<f64>,
    /// `fEYlow` of a `TGraphAsymmErrors`, `fEY` of a `TGraphErrors`.
    pub ey_low: Vec<f64>,
    /// `fEYhigh` of a `TGraphAsymmErrors`, `fEY` of a `TGraphErrors`.
    pub ey_high: Vec<f64>,
    /// `fMinimum`, `fMaximum`: the y range set for drawing (-1111 when not set).
    pub minimum: f64,
    pub maximum: f64,
}

/// Whether a key's class is a graph this module reads.
pub fn is_graph(class: &str) -> bool {
    matches!(class, "TGraph" | "TGraphErrors" | "TGraphAsymmErrors")
}

/// One `Double_t* [fNpoints]` member; an array that is absent is an error unless there are no points.
fn points(c: &mut Cursor, n: usize, what: &str) -> Result<Vec<f64>> {
    match counted_f64(c, n, what)? {
        Some(v) => Ok(v),
        None if n == 0 => Ok(Vec::new()),
        None => Err(c.error(format!("{what} missing for {n} points"))),
    }
}

/// The `TGraph` record at the cursor, as a `Graph` of class `class` without errors.
fn tgraph(c: &mut Cursor, class: &str) -> Result<Graph> {
    let (version, end) = counted_version(c, "TGraph")?;
    if !(4..=5).contains(&version) {
        return Err(Error::Unsupported(format!("TGraph class version {version}")));
    }
    let (name, title, _) = tnamed(c)?;
    c.skip_versioned("TAttLine")?;
    c.skip_versioned("TAttFill")?;
    c.skip_versioned("TAttMarker")?;
    let n = count(c, "TGraph::fNpoints")?;
    let x = points(c, n, "TGraph::fX")?;
    let y = points(c, n, "TGraph::fY")?;
    skip_pointer(c)?;
    skip_pointer(c)?;
    let minimum = c.f64()?;
    let maximum = c.f64()?;
    if version >= 5 {
        let _option = c.string()?;
    }
    exact(c, end, "TGraph", version)?;
    let none = Vec::new;
    Ok(Graph { class_name: class.to_string(), name, title, x, y, ex_low: none(), ex_high: none(), ey_low: none(), ey_high: none(), minimum, maximum })
}

/// The graph in a key's object bytes (`RootFile::read_object`); `class` is the key's class name.
pub fn parse_graph(class: &str, object: &[u8], origin: u64) -> Result<Graph> {
    let mut c = Cursor::new(object, origin);
    if !is_graph(class) {
        return Err(c.error(format!("{class} is not a TGraph, TGraphErrors or TGraphAsymmErrors")));
    }
    let outer = if class == "TGraph" {
        None
    } else {
        let (version, end) = counted_version(&mut c, class)?;
        if version != 3 {
            return Err(Error::Unsupported(format!("{class} class version {version}")));
        }
        Some((version, end))
    };
    let mut g = tgraph(&mut c, class)?;
    let n = g.x.len();
    if class == "TGraphErrors" {
        g.ex_low = points(&mut c, n, "TGraphErrors::fEX")?;
        g.ey_low = points(&mut c, n, "TGraphErrors::fEY")?;
        g.ex_high = g.ex_low.clone();
        g.ey_high = g.ey_low.clone();
    } else if class == "TGraphAsymmErrors" {
        g.ex_low = points(&mut c, n, "TGraphAsymmErrors::fEXlow")?;
        g.ex_high = points(&mut c, n, "TGraphAsymmErrors::fEXhigh")?;
        g.ey_low = points(&mut c, n, "TGraphAsymmErrors::fEYlow")?;
        g.ey_high = points(&mut c, n, "TGraphAsymmErrors::fEYhigh")?;
    }
    if let Some((version, end)) = outer {
        exact(&mut c, end, class, version)?;
    }
    Ok(g)
}
