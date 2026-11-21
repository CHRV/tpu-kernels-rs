//! Whether to load what was found (`TPU_LIBTPU_POLICY`), and whether its PJRT
//! C API can be used.

use crate::error::{Error, Result};
use crate::identify::Libtpu;
use crate::lock::{Lock, Status};
use crate::resolve::{Env, TPU_LIBTPU_POLICY};

/// What to do with a file that is not the validated pin.
///
/// | Loaded | `warn` | `strict` | `off` |
/// |---|---|---|---|
/// | a `validated` release | load | load | load |
/// | `unvalidated`, or a build the lock does not know | a warning | refused | load |
/// | not the hash its location promises | refused | refused | load |
/// | a `broken` release | refused | refused | refused |
///
/// An incompatible PJRT C API ([`check_api`]) is refused whatever the policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Policy {
    /// Load, with one line on stderr for anything not validated.
    #[default]
    Warn,
    /// Load validated releases only.
    Strict,
    /// Load anything but a broken release, silently.
    Off,
}

impl Policy {
    /// Reads `TPU_LIBTPU_POLICY` (unset: [`Policy::Warn`]).
    pub fn from_env(env: &Env) -> Result<Self> {
        match env.text(TPU_LIBTPU_POLICY).as_deref() {
            None | Some("warn") => Ok(Self::Warn),
            Some("strict") => Ok(Self::Strict),
            Some("off") => Ok(Self::Off),
            Some(other) => Err(Error::BadVariable {
                variable: TPU_LIBTPU_POLICY,
                value: other.to_owned(),
                expected: "warn, strict or off",
            }),
        }
    }

    /// Applies the policy to `libtpu`, before it is loaded: `Ok(Some(line))`
    /// is a warning to print, `Ok(None)` loads silently.
    pub fn check(self, libtpu: &Libtpu, lock: &Lock) -> Result<Option<String>> {
        if let Some(release) = &libtpu.release
            && release.status == Status::Broken
        {
            return Err(Error::Broken {
                path: libtpu.path.clone(),
                version: release.version.clone(),
                notes: release.notes.join("; "),
            });
        }
        if self == Self::Off {
            return Ok(None);
        }
        if let Some(detail) = &libtpu.mismatch {
            return Err(Error::HashMismatch { path: libtpu.path.clone(), detail: detail.clone() });
        }
        if libtpu.release.as_ref().is_some_and(|r| r.status == Status::Validated) {
            return Ok(None);
        }
        let described = libtpu.describe();
        match self {
            Self::Strict => Err(Error::NotValidated(described)),
            _ => Ok(Some(format!(
                "warning: loading {described}; the validated pin is {} \
                 (TPU_LIBTPU_POLICY=strict refuses others, =off hides this line)",
                lock.pinned
            ))),
        }
    }
}

/// The oldest minor version of the PJRT C API XLA accepts from a plugin of
/// its major version (`xla/pjrt/pjrt_api.cc`).
pub const MIN_PJRT_MINOR: i32 = 29;

/// XLA's rule for a plugin's PJRT C API `api`, against the header `header`
/// this build was made from: the same major and a minor of at least
/// [`MIN_PJRT_MINOR`]; or, with `ENABLE_PJRT_COMPATIBILITY` false, exactly
/// the header's version.
pub fn check_api(libtpu: &Libtpu, api: (i32, i32), header: (u32, u32), env: &Env) -> Result<()> {
    let header = (i64::from(header.0), i64::from(header.1));
    let found = (i64::from(api.0), i64::from(api.1));
    let detail = if compatibility_enabled(env) {
        if found.0 != header.0 {
            Some(format!("this build needs major {}", header.0))
        } else if found.1 < i64::from(MIN_PJRT_MINOR) {
            Some(format!("this build needs minor {MIN_PJRT_MINOR} or newer"))
        } else {
            None
        }
    } else if found != header {
        Some(format!(
            "ENABLE_PJRT_COMPATIBILITY is false, so this build needs exactly {}.{}",
            header.0, header.1
        ))
    } else {
        None
    };
    match detail {
        None => Ok(()),
        Some(detail) => Err(Error::IncompatibleApi {
            path: libtpu.path.clone(),
            major: api.0,
            minor: api.1,
            detail,
        }),
    }
}

/// `ENABLE_PJRT_COMPATIBILITY` as XLA reads it: unset is true, an
/// unparsable value false.
fn compatibility_enabled(env: &Env) -> bool {
    match env.text("ENABLE_PJRT_COMPATIBILITY") {
        None => true,
        Some(value) => {
            matches!(value.to_ascii_lowercase().as_str(), "true" | "t" | "yes" | "y" | "1")
        }
    }
}
