//! 32 bytes as 64 lowercase hexadecimal digits.

use core::fmt;

/// The text is not a salt or a commitment.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HexError;

impl fmt::Display for HexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("expected 32 bytes as 64 lowercase hexadecimal digits")
    }
}

impl core::error::Error for HexError {}

pub fn write(f: &mut fmt::Formatter<'_>, bytes: &[u8; 32]) -> fmt::Result {
    bytes.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
}

pub fn read(text: &str) -> Result<[u8; 32], HexError> {
    let digit = |byte: u8| match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        _ => Err(HexError),
    };
    let digits: &[u8; 64] = text.as_bytes().try_into().map_err(|_| HexError)?;
    let (pairs, _) = digits.as_chunks();
    let mut bytes = [0; 32];
    for (byte, &[high, low]) in bytes.iter_mut().zip(pairs) {
        *byte = digit(high)? << 4 | digit(low)?;
    }
    Ok(bytes)
}
