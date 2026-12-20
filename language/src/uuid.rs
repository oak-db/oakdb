//! How a `UUID` is written: `parse` reads one, and `format` writes one. A `UUID` is a `u128`, its
//! first byte the most significant, so `UUID`s order by their bytes.

/// Parses 32 hex digits, ignoring any dashes. `None` if `text` isn't that.
#[must_use]
pub fn parse(text: &str) -> Option<u128> {
    let digits = text.replace('-', "");
    // `from_str_radix` takes a leading `+` too.
    if digits.len() != 32 || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u128::from_str_radix(&digits, 16).ok()
}

/// `uuid` in lowercase, with dashes: `0190a5c2-7b3e-7cc1-9f01-3a5d5e0c1b2a`.
#[must_use]
pub fn format(uuid: u128) -> String {
    let d = format!("{uuid:032x}");
    format!("{}-{}-{}-{}-{}", &d[..8], &d[8..12], &d[12..16], &d[16..20], &d[20..])
}
