use std::fmt;

/// Every failure names where in the file (or stream) it happened, so a
/// malformed basket is diagnosable without a debugger and never a panic.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("malformed ROOT data at byte {offset}: {message}")]
    Format { offset: u64, message: String },
    #[error("unsupported ROOT layout: {0}")]
    Unsupported(String),
    #[error("decompression failed ({algorithm}): {message}")]
    Compression { algorithm: String, message: String },
    #[error("entry {entry} is outside the tree ({entries} entries)")]
    EntryOutOfRange { entry: i64, entries: i64 },
    #[error("no basket holds entry {entry} of branch {branch}")]
    NoBasket { branch: String, entry: i64 },
    #[error("branch not found: {0}")]
    BranchNotFound(String),
    #[error("object not found: {0}")]
    KeyNotFound(String),
    #[error("remote source error: {0}")]
    Remote(String),
    #[error("source changed during reading: {0}")]
    SourceChanged(String),
    #[error("efficiency interval not computed: {0}")]
    Interval(String),
}

pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    pub fn format(offset: u64, message: impl fmt::Display) -> Self {
        Error::Format {
            offset,
            message: message.to_string(),
        }
    }

    /// Prefix `Format` and `Unsupported` errors with `place`, leaving other variants unchanged.
    pub(crate) fn within(self, place: impl fmt::Display) -> Self {
        match self {
            Error::Format { offset, message } => {
                Error::format(offset, format_args!("{place}: {message}"))
            }
            Error::Unsupported(message) => Error::Unsupported(format!("{place}: {message}")),
            other => other,
        }
    }
}
