//! `TGraph`, `TGraphErrors` and `TGraphAsymmErrors` records, as ROOT 6 streams them: `TGraph` version 5 (its
//! `TNamed`, line, fill and marker attributes, `fNpoints`, `fX` and `fY`, `fFunctions` as an empty `TList`, no
//! `fHistogram`, `fMinimum`, `fMaximum` and `fOption`), inside a `TGraphErrors` (version 3, then `fEX` and `fEY`)
//! or a `TGraphAsymmErrors` (version 3, then `fEXlow`, `fEXhigh`, `fEYlow` and `fEYhigh`).

use super::buf::{Buf, Classes, MUST_CLEANUP};
use super::record::{Label, StoredObject};
use super::{check_key, check_name, WriteError, MAX_OBJECT_SIZE};

/// Which class a graph is written as.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GraphClass {
    /// `TGraph`: points without errors.
    TGraph,
    /// `TGraphErrors`: one error in x and one in y per point.
    TGraphErrors,
    /// `TGraphAsymmErrors`: low and high errors in x and in y per point.
    TGraphAsymmErrors,
}

impl GraphClass {
    /// The class name written in the key.
    pub fn name(self) -> &'static str {
        match self {
            GraphClass::TGraph => "TGraph",
            GraphClass::TGraphErrors => "TGraphErrors",
            GraphClass::TGraphAsymmErrors => "TGraphAsymmErrors",
        }
    }
}

/// `TGraph::kClipFrame`, which the `TGraph` constructors set.
const CLIP_FRAME: u32 = 1 << 10;

/// A graph to write, laid out as the reader's [`crate::Graph`]: one value per point in `x` and `y`, and in each
/// error vector for a `TGraphAsymmErrors`. A `TGraphErrors` has one error per point in x and one in y, held in both
/// `ex_low` and `ex_high` (and `ey_low` and `ey_high`), which must be equal; a `TGraph` has no errors (the four
/// vectors empty). Values are written as given, non-finite ones included.
///
/// Written as ROOT writes a graph it has not drawn and its directory holds: ROOT's default attributes, the `TObject`
/// bits `kMustCleanup` and `kClipFrame`, an empty list of functions, no histogram (`fHistogram`, which holds the axis
/// titles of a drawn graph) and no drawing option.
///
/// Made with [`Graph::new`], [`Graph::with_errors`] or [`Graph::with_asymmetric_errors`] (or from a graph read),
/// then changed field by field: the type may gain fields.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Graph {
    pub class: GraphClass,
    /// The key and object name: not empty, without `/`.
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
    /// `fMinimum`, `fMaximum`: the y range for drawing, -1111 when not set.
    pub minimum: f64,
    pub maximum: f64,
}

impl Graph {
    fn with(
        class: GraphClass,
        name: String,
        title: String,
        x: Vec<f64>,
        y: Vec<f64>,
        errors: [Vec<f64>; 4],
    ) -> Self {
        let [ex_low, ex_high, ey_low, ey_high] = errors;
        Graph {
            class,
            name,
            title,
            x,
            y,
            ex_low,
            ex_high,
            ey_low,
            ey_high,
            minimum: -1111.0,
            maximum: -1111.0,
        }
    }

    /// A `TGraph` of these points.
    pub fn new(
        name: impl Into<String>,
        title: impl Into<String>,
        x: Vec<f64>,
        y: Vec<f64>,
    ) -> Self {
        Self::with(
            GraphClass::TGraph,
            name.into(),
            title.into(),
            x,
            y,
            Default::default(),
        )
    }

    /// A `TGraphErrors` of these points and their errors in x and y.
    pub fn with_errors(
        name: impl Into<String>,
        title: impl Into<String>,
        x: Vec<f64>,
        y: Vec<f64>,
        ex: Vec<f64>,
        ey: Vec<f64>,
    ) -> Self {
        Self::with(
            GraphClass::TGraphErrors,
            name.into(),
            title.into(),
            x,
            y,
            [ex.clone(), ex, ey.clone(), ey],
        )
    }

    /// A `TGraphAsymmErrors` of these points and their low and high errors in x and y.
    #[allow(clippy::too_many_arguments)]
    pub fn with_asymmetric_errors(
        name: impl Into<String>,
        title: impl Into<String>,
        x: Vec<f64>,
        y: Vec<f64>,
        ex_low: Vec<f64>,
        ex_high: Vec<f64>,
        ey_low: Vec<f64>,
        ey_high: Vec<f64>,
    ) -> Self {
        Self::with(
            GraphClass::TGraphAsymmErrors,
            name.into(),
            title.into(),
            x,
            y,
            [ex_low, ex_high, ey_low, ey_high],
        )
    }

    /// The `TGraph` base, version 5.
    fn tgraph(&self, b: &mut Buf, classes: &mut Classes) {
        b.versioned(5, |b| {
            b.tnamed(&self.name, &self.title, MUST_CLEANUP | CLIP_FRAME);
            b.versioned(2, |b| {
                b.i16(1).i16(1).i16(1); // TAttLine: colour, style, width
            });
            b.versioned(2, |b| {
                b.i16(0).i16(1000); // TAttFill: colour, style
            });
            b.versioned(3, |b| {
                b.i16(1).i16(1).f32(1.0); // TAttMarker: colour, style, size
            });
            b.i32(self.x.len() as i32);
            points(b, &self.x);
            points(b, &self.y);
            classes.object(b, "TList", |b, _| {
                b.versioned(5, |b| {
                    b.tobject(0).string("").i32(0); // fFunctions: an empty TList
                });
            });
            b.u32(0); // fHistogram
            b.f64(self.minimum).f64(self.maximum);
            b.string(""); // fOption
        });
    }
}

impl StoredObject for Graph {
    fn what(&self) -> &'static str {
        "graph"
    }

    fn label(&self) -> Label<'_> {
        Label {
            class: self.class.name(),
            name: &self.name,
            title: &self.title,
        }
    }

    fn check(&self) -> Result<(), WriteError> {
        let what = format!("graph {:?}", self.name);
        check_name(&self.name, "graph")?;
        check_key(self.class.name(), &self.name, &self.title)?;
        let n = self.x.len();
        if self.y.len() != n {
            return Err(WriteError::Invalid(format!(
                "{what}: {n} x values and {} y values",
                self.y.len()
            )));
        }
        if n > i32::MAX as usize {
            return Err(WriteError::Invalid(format!(
                "{what}: {n} points do not fit a TGraph"
            )));
        }
        let errors = [
            ("ex_low", &self.ex_low),
            ("ex_high", &self.ex_high),
            ("ey_low", &self.ey_low),
            ("ey_high", &self.ey_high),
        ];
        for (field, e) in errors {
            let expected = if self.class == GraphClass::TGraph {
                0
            } else {
                n
            };
            if e.len() != expected {
                return Err(WriteError::Invalid(format!(
                    "{what}: {} values in {field}; a {} with {n} points has {expected}",
                    e.len(),
                    self.class.name()
                )));
            }
        }
        if self.class == GraphClass::TGraphErrors {
            // NaN errors are compared by their bits, so a NaN is written as given
            let same =
                |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
            if !same(&self.ex_low, &self.ex_high) || !same(&self.ey_low, &self.ey_high) {
                return Err(WriteError::Invalid(format!(
                    "{what}: a TGraphErrors has one error per point in x and one in y, but ex_low and ex_high (or ey_low and ey_high) differ; write a TGraphAsymmErrors"
                )));
            }
        }
        let arrays = if self.class == GraphClass::TGraphAsymmErrors {
            6
        } else if self.class == GraphClass::TGraphErrors {
            4
        } else {
            2
        };
        let size = n as u64 * 8 * arrays + (self.name.len() + self.title.len()) as u64 + 1024;
        if size > MAX_OBJECT_SIZE as u64 {
            return Err(WriteError::Invalid(format!("{what}: its record would take about {size} bytes; an object holds at most {MAX_OBJECT_SIZE}")));
        }
        Ok(())
    }

    fn record(&self, key_len: usize) -> Vec<u8> {
        let mut classes = Classes::new(key_len);
        let mut b = Buf::default();
        match self.class {
            GraphClass::TGraph => self.tgraph(&mut b, &mut classes),
            GraphClass::TGraphErrors => {
                b.versioned(3, |b| {
                    self.tgraph(b, &mut classes);
                    points(b, &self.ex_low);
                    points(b, &self.ey_low);
                });
            }
            GraphClass::TGraphAsymmErrors => {
                b.versioned(3, |b| {
                    self.tgraph(b, &mut classes);
                    for e in [&self.ex_low, &self.ex_high, &self.ey_low, &self.ey_high] {
                        points(b, e);
                    }
                });
            }
        }
        b.0
    }

    fn classes(&self) -> Vec<(&'static str, i32)> {
        let mut classes = vec![("TGraph", 5), ("TNamed", 1), ("TObject", 1), ("TList", 5)];
        if self.class != GraphClass::TGraph {
            classes.push((self.class.name(), 3));
        }
        classes
    }
}

/// A `Double_t* [fNpoints]` member: 1 and the values, or 0 alone for no points (the arrays of a graph made empty).
fn points(b: &mut Buf, v: &[f64]) {
    if v.is_empty() {
        b.u8(0);
        return;
    }
    b.u8(1);
    for x in v {
        b.f64(*x);
    }
}

impl From<&crate::graph::Graph> for Graph {
    /// The graph as read, to write back: its class, name, title, points, errors, `fMinimum` and `fMaximum`. Read
    /// back, it equals the graph read (`tests/write.rs` checks this on every graph of `objects.root`).
    ///
    /// Not carried: the drawing attributes (ROOT's defaults are written), the `TObject` bits (written with
    /// `kMustCleanup` and `kClipFrame`, as ROOT writes a graph its directory holds), and what the reader does not
    /// keep: the functions fitted to it, its histogram (`fHistogram`: axis titles and ranges of a drawn graph) and
    /// its drawing option.
    fn from(g: &crate::graph::Graph) -> Self {
        let class = match g.class_name.as_str() {
            "TGraphErrors" => GraphClass::TGraphErrors,
            "TGraphAsymmErrors" => GraphClass::TGraphAsymmErrors,
            _ => GraphClass::TGraph,
        };
        let errors = if class == GraphClass::TGraph {
            Default::default()
        } else {
            [
                g.ex_low.clone(),
                g.ex_high.clone(),
                g.ey_low.clone(),
                g.ey_high.clone(),
            ]
        };
        let mut w = Graph::with(
            class,
            g.name.clone(),
            g.title.clone(),
            g.x.clone(),
            g.y.clone(),
            errors,
        );
        w.minimum = g.minimum;
        w.maximum = g.maximum;
        w
    }
}
