//! `libtpu.lock`: the known releases and the pin, and its parser.
//!
//! The file is a small subset of TOML (top-level keys, `[[release]]` tables,
//! strings, integers and one-line arrays), one `key = value` per line so that
//! `scripts/libtpu-fetch.sh` can read it with grep. The parser takes only that
//! subset and rejects unknown keys, so a typo fails the tests instead of
//! dropping a field.

use std::sync::OnceLock;

use crate::error::{Error, Result};

/// The text of the repository's `libtpu.lock`, embedded at build time.
pub const LOCK_TEXT: &str = include_str!("../../../libtpu.lock");

/// What is known of a release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// Kernels and models were checked on a TPU with it.
    Validated,
    /// Only its hashes are known.
    Unvalidated,
    /// Known to be wrong: always refused.
    Broken,
}

impl Status {
    fn parse(text: &str) -> Option<Self> {
        match text {
            "validated" => Some(Self::Validated),
            "unvalidated" => Some(Self::Unvalidated),
            "broken" => Some(Self::Broken),
            _ => None,
        }
    }

    /// The lock's spelling of the status.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Validated => "validated",
            Self::Unvalidated => "unvalidated",
            Self::Broken => "broken",
        }
    }
}

/// One `[[release]]` row of the lock.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Release {
    /// The PyPI version, such as `0.0.50`.
    pub version: String,
    /// What is known of it.
    pub status: Status,
    /// sha256 of `libtpu/libtpu.so` (the same in every wheel of the release).
    pub so_sha256: [u8; 32],
    /// Size of `libtpu.so` in bytes.
    pub so_size: u64,
    /// `(major, minor)` PJRT C API version it reports, where measured.
    pub pjrt_api: Option<(i32, i32)>,
    /// URL of one of its wheels, for `scripts/libtpu-fetch.sh`.
    pub wheel: Option<String>,
    /// sha256 of that wheel.
    pub wheel_sha256: Option<[u8; 32]>,
    /// Examples run on a TPU with this release.
    pub evidence: Vec<String>,
    /// What those runs found.
    pub notes: Vec<String>,
}

/// The parsed lock.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Lock {
    /// The release used when nothing else is asked for.
    pub pinned: String,
    /// The JAX version of `.venv-jax` (verifier and goldens).
    pub jax: String,
    /// The `stable_mosaic.version` kernels are exported with.
    pub mosaic_version: i64,
    /// Every known release.
    pub releases: Vec<Release>,
}

impl Lock {
    /// The lock embedded in this build (`libtpu.lock` at the root of the
    /// repository), parsed once.
    pub fn embedded() -> Result<&'static Lock> {
        static LOCK: OnceLock<Result<Lock, (usize, String)>> = OnceLock::new();
        let parsed = LOCK.get_or_init(|| {
            Lock::parse(LOCK_TEXT).map_err(|error| match error {
                Error::Lock { line, message } => (line, message),
                other => (0, other.to_string()),
            })
        });
        match parsed {
            Ok(lock) => Ok(lock),
            Err((line, message)) => Err(lock_error(*line, message.clone())),
        }
    }

    /// The row of `version`, if the lock has one.
    pub fn release(&self, version: &str) -> Option<&Release> {
        self.releases.iter().find(|r| r.version == version)
    }

    /// The row whose `libtpu.so` has this sha256.
    pub fn by_sha256(&self, sha256: &[u8; 32]) -> Option<&Release> {
        self.releases.iter().find(|r| &r.so_sha256 == sha256)
    }

    /// Parses the text of a lock.
    pub fn parse(text: &str) -> Result<Lock> {
        let mut top = Fields::default();
        let mut rows: Vec<(usize, Fields)> = Vec::new();
        for (index, raw) in text.lines().enumerate() {
            let line = index + 1;
            let content = strip_comment(raw).trim();
            if content.is_empty() {
                continue;
            }
            if content == "[[release]]" {
                rows.push((line, Fields::default()));
                continue;
            }
            if content.starts_with('[') {
                return Err(lock_error(line, format!("unknown table {content}")));
            }
            let Some((key, value)) = content.split_once('=') else {
                return Err(lock_error(line, format!("expected `key = value`, got {content}")));
            };
            let key = key.trim();
            let value = Value::parse(value.trim()).map_err(|m| lock_error(line, m))?;
            let fields = match rows.last_mut() {
                Some((_, fields)) => fields,
                None => &mut top,
            };
            if fields.0.iter().any(|(k, _, _)| k == key) {
                return Err(lock_error(line, format!("{key} given twice")));
            }
            fields.0.push((key.to_owned(), value, line));
        }
        let lock = Lock {
            pinned: top.string("pinned", 0)?,
            jax: top.string("jax", 0)?,
            mosaic_version: top.int("mosaic_version", 0)?,
            releases: rows
                .into_iter()
                .map(|(line, mut fields)| {
                    let release = Release {
                        version: fields.string("version", line)?,
                        status: {
                            let text = fields.string("status", line)?;
                            Status::parse(&text)
                                .ok_or_else(|| lock_error(line, format!("unknown status {text}")))?
                        },
                        so_sha256: parse_hex(&fields.string("so_sha256", line)?)
                            .ok_or_else(|| lock_error(line, "so_sha256 is not 64 hex digits"))?,
                        so_size: u64::try_from(fields.int("so_size", line)?)
                            .map_err(|_| lock_error(line, "negative so_size"))?,
                        pjrt_api: match fields.take("pjrt_api") {
                            None => None,
                            Some((Value::Ints(v), _)) if v.len() == 2 => {
                                let part = |x: i64| {
                                    i32::try_from(x).map_err(|_| lock_error(line, "pjrt_api range"))
                                };
                                Some((part(v[0])?, part(v[1])?))
                            }
                            Some((_, at)) => {
                                return Err(lock_error(at, "pjrt_api is [major, minor]"));
                            }
                        },
                        wheel: fields.optional_string("wheel")?,
                        wheel_sha256: match fields.optional_string("wheel_sha256")? {
                            None => None,
                            Some(text) => Some(parse_hex(&text).ok_or_else(|| {
                                lock_error(line, "wheel_sha256 is not 64 hex digits")
                            })?),
                        },
                        evidence: fields.strings("evidence")?,
                        notes: fields.strings("notes")?,
                    };
                    fields.finish()?;
                    Ok(release)
                })
                .collect::<Result<Vec<_>>>()?,
        };
        top.finish()?;
        for (i, release) in lock.releases.iter().enumerate() {
            if lock.releases[..i].iter().any(|r| r.version == release.version) {
                return Err(lock_error(0, format!("release {} listed twice", release.version)));
            }
            if lock.releases[..i].iter().any(|r| r.so_sha256 == release.so_sha256) {
                return Err(lock_error(0, format!("{} has the hash of another", release.version)));
            }
        }
        if lock.release(&lock.pinned).is_none() {
            return Err(lock_error(0, format!("the pinned {} has no [[release]]", lock.pinned)));
        }
        Ok(lock)
    }
}

/// A value of the TOML subset.
#[derive(Debug)]
enum Value {
    String(String),
    Int(i64),
    Strings(Vec<String>),
    Ints(Vec<i64>),
}

impl Value {
    fn parse(text: &str) -> std::result::Result<Self, String> {
        if let Some(inner) = text.strip_prefix('[') {
            let inner = inner.strip_suffix(']').ok_or("an array ends on its line")?.trim();
            if inner.is_empty() {
                return Ok(Value::Strings(Vec::new()));
            }
            let items = split_items(inner)?;
            if items.iter().all(|i| i.starts_with('"')) {
                return items
                    .iter()
                    .map(|i| parse_string(i))
                    .collect::<Result<_, _>>()
                    .map(Value::Strings);
            }
            return items
                .iter()
                .map(|i| i.parse::<i64>().map_err(|_| format!("bad integer {i}")))
                .collect::<Result<_, _>>()
                .map(Value::Ints);
        }
        if text.starts_with('"') {
            return parse_string(text).map(Value::String);
        }
        text.parse::<i64>().map(Value::Int).map_err(|_| format!("bad value {text}"))
    }
}

/// Splits the items of a one-line array at the commas outside strings.
fn split_items(inner: &str) -> std::result::Result<Vec<&str>, String> {
    let mut items = Vec::new();
    let mut start = 0;
    let mut quoted = false;
    for (i, c) in inner.char_indices() {
        match c {
            '"' => quoted = !quoted,
            ',' if !quoted => {
                items.push(inner[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let last = inner[start..].trim();
    if !last.is_empty() {
        items.push(last);
    }
    if items.iter().any(|i| i.is_empty()) {
        return Err("empty array item".to_owned());
    }
    Ok(items)
}

/// A basic string without escapes: the lock never needs them.
fn parse_string(text: &str) -> std::result::Result<String, String> {
    let inner = text
        .strip_prefix('"')
        .and_then(|t| t.strip_suffix('"'))
        .ok_or_else(|| format!("bad string {text}"))?;
    if inner.contains(['"', '\\']) {
        return Err(format!("escapes are not supported: {text}"));
    }
    Ok(inner.to_owned())
}

/// The line without its comment (a `#` outside a string).
fn strip_comment(line: &str) -> &str {
    let mut quoted = false;
    for (i, c) in line.char_indices() {
        match c {
            '"' => quoted = !quoted,
            '#' if !quoted => return &line[..i],
            _ => {}
        }
    }
    line
}

/// The keys of one table, with the line each was on.
#[derive(Default)]
struct Fields(Vec<(String, Value, usize)>);

impl Fields {
    fn take(&mut self, key: &str) -> Option<(Value, usize)> {
        let index = self.0.iter().position(|(k, _, _)| k == key)?;
        let (_, value, line) = self.0.remove(index);
        Some((value, line))
    }

    fn string(&mut self, key: &str, table: usize) -> Result<String> {
        self.optional_string(key)?.ok_or_else(|| lock_error(table, format!("{key} is missing")))
    }

    fn optional_string(&mut self, key: &str) -> Result<Option<String>> {
        match self.take(key) {
            None => Ok(None),
            Some((Value::String(s), _)) => Ok(Some(s)),
            Some((_, line)) => Err(lock_error(line, format!("{key} is a string"))),
        }
    }

    fn int(&mut self, key: &str, table: usize) -> Result<i64> {
        match self.take(key) {
            None => Err(lock_error(table, format!("{key} is missing"))),
            Some((Value::Int(i), _)) => Ok(i),
            Some((_, line)) => Err(lock_error(line, format!("{key} is an integer"))),
        }
    }

    fn strings(&mut self, key: &str) -> Result<Vec<String>> {
        match self.take(key) {
            None => Ok(Vec::new()),
            Some((Value::Strings(s), _)) => Ok(s),
            Some((_, line)) => Err(lock_error(line, format!("{key} is an array of strings"))),
        }
    }

    fn finish(self) -> Result<()> {
        match self.0.first() {
            None => Ok(()),
            Some((key, _, line)) => Err(lock_error(*line, format!("unknown key {key}"))),
        }
    }
}

fn lock_error(line: usize, message: impl Into<String>) -> Error {
    Error::Lock { line, message: message.into() }
}

/// 64 hex digits to 32 bytes.
pub(crate) fn parse_hex(text: &str) -> Option<[u8; 32]> {
    let bytes = text.as_bytes();
    if bytes.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, pair) in bytes.chunks(2).enumerate() {
        let digit = |b: u8| (b as char).to_digit(16);
        out[i] = u8::try_from(digit(pair[0])? * 16 + digit(pair[1])?).ok()?;
    }
    Some(out)
}

/// 32 bytes as 64 lowercase hex digits.
pub fn hex(bytes: &[u8; 32]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = r##"
pinned = "1.0" # a comment
jax = "0.1"
mosaic_version = 17
[[release]]
version = "1.0"
status = "validated"
so_sha256 = "00000000000000000000000000000000000000000000000000000000000000ff"
so_size = 12
pjrt_api = [0, 116]
notes = ["a, with a comma", "# not a comment"]
"##;

    #[test]
    fn the_embedded_lock_parses_and_pins_a_validated_release() {
        let lock = Lock::embedded().unwrap();
        let pinned = lock.release(&lock.pinned).unwrap();
        assert_eq!(pinned.status, Status::Validated);
        assert!(pinned.wheel.is_some() && pinned.wheel_sha256.is_some());
        // One validated pin; the other rows are evidence, not support.
        assert_eq!(lock.releases.iter().filter(|r| r.status == Status::Validated).count(), 1);
        for release in &lock.releases {
            assert!(release.wheel.as_deref().is_some_and(|w| w.ends_with(".whl")));
            assert!(release.wheel_sha256.is_some(), "{}", release.version);
        }
    }

    #[test]
    fn the_subset_parses() {
        let lock = Lock::parse(MINIMAL).unwrap();
        assert_eq!(lock.pinned, "1.0");
        assert_eq!(lock.mosaic_version, 17);
        let release = &lock.releases[0];
        assert_eq!(release.so_sha256[31], 0xff);
        assert_eq!(release.pjrt_api, Some((0, 116)));
        assert_eq!(release.notes, ["a, with a comma", "# not a comment"]);
        assert!(release.evidence.is_empty() && release.wheel.is_none());
    }

    #[test]
    fn mistakes_are_reported_with_their_line() {
        let typo = MINIMAL.replace("so_size", "sosize");
        assert!(
            matches!(Lock::parse(&typo), Err(Error::Lock { line: 5, message }) if message == "so_size is missing")
        );
        let extra = MINIMAL.replace("so_size = 12", "so_size = 12\nsosize = 12");
        assert!(
            matches!(Lock::parse(&extra), Err(Error::Lock { line: 10, message }) if message == "unknown key sosize")
        );
        let status = MINIMAL.replace("\"validated\"", "\"fine\"");
        assert!(matches!(Lock::parse(&status), Err(Error::Lock { .. })));
        let short = MINIMAL.replace("ff\"", "f\"");
        assert!(matches!(Lock::parse(&short), Err(Error::Lock { .. })));
        let unpinned = MINIMAL.replace("pinned = \"1.0\"", "pinned = \"2.0\"");
        assert!(matches!(Lock::parse(&unpinned), Err(Error::Lock { .. })));
        let twice = format!("{MINIMAL}{}", &MINIMAL[MINIMAL.find("[[release]]").unwrap()..]);
        assert!(matches!(Lock::parse(&twice), Err(Error::Lock { .. })));
    }

    #[test]
    fn hex_round_trips() {
        let bytes: [u8; 32] = std::array::from_fn(|i| (i * 9) as u8);
        assert_eq!(parse_hex(&hex(&bytes)), Some(bytes));
        assert_eq!(parse_hex("zz"), None);
    }
}
