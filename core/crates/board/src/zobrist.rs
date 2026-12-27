//! Zobrist keys, derived at compile time.

use crate::code::Code;
use crate::piece::{PieceType, Side};
use crate::point::Point;
use crate::splitmix::splitmix64;

/// `[point][code]`. An empty point keys to zero, so a move that captures and one that does not
/// update the key in the same way. Dark pieces key by side alone, since their role follows
/// from the point.
static KEYS: [[u64; Code::COUNT]; Point::COUNT] = {
    let mut state = 0x4A69_6551_6921_2026;
    let mut keys = [[0; Code::COUNT]; Point::COUNT];
    let mut point = 0;
    while point < Point::COUNT {
        let mut s = 0;
        while s < Side::ALL.len() {
            let dark = splitmix64(&mut state);
            let mut t = 0;
            while t < PieceType::COUNT {
                let (side, piece_type) = (Side::ALL[s], PieceType::ALL[t]);
                keys[point][Code::revealed(side, piece_type).index()] = splitmix64(&mut state);
                keys[point][Code::dark(side, piece_type).index()] = dark;
                t += 1;
            }
            s += 1;
        }
        point += 1;
    }
    keys
};

/// Part of the key when Black is to move.
pub(crate) const BLACK_TO_MOVE: u64 = 0x9D39_247E_3377_6D41;

/// The part of the key that comes from what a point holds.
#[inline(always)]
pub(crate) fn key(code: Code, point: Point) -> u64 {
    KEYS[point.index()][code.index()]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn keys_tell_everything_apart_but_the_roles_of_dark_pieces() {
        let mut seen = HashSet::from([0, BLACK_TO_MOVE]);
        for point in Point::all() {
            assert_eq!(key(Code::EMPTY, point), 0);
            for side in Side::ALL {
                let dark = key(Code::dark(side, PieceType::Horse), point);
                assert!(seen.insert(dark));
                for piece_type in PieceType::ALL {
                    assert!(seen.insert(key(Code::revealed(side, piece_type), point)));
                    assert_eq!(key(Code::dark(side, piece_type), point), dark);
                }
            }
        }
    }
}
