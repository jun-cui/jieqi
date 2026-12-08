//! Layout numbers (spec 6, section 7).

use jieqi_board::{Board, PieceType, Point, Side};
use jieqi_game::{Layout, Pool, Position};

/// The number of arrangements of one side's 15 identities.
pub const ARRANGEMENTS: u32 = 340_540_200;

/// The layout numbers of a layout of the starting position: for each side, the index of its
/// identities in board order among all arrangements of them, in lexicographic order with
/// `A < E < H < R < C < S`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LayoutNumbers {
    /// Black's number.
    pub black: u32,
    /// Red's number.
    pub red: u32,
}

impl LayoutNumbers {
    /// The numbers of `layout`, if it is one of the starting position.
    pub fn of(layout: &Layout) -> Option<LayoutNumbers> {
        let start = Position::start();
        layout.validate(&start).ok()?;
        let number = |side| {
            let points = Point::board_order();
            let dark = points.filter(|&point| start.board().side(side).contains(point));
            index(&dark.filter_map(|point| layout.identity(point)).collect::<Vec<_>>())
        };
        Some(LayoutNumbers { black: number(Side::Black), red: number(Side::Red) })
    }

    /// The layout with these numbers, if both are less than [`ARRANGEMENTS`].
    pub fn layout(self) -> Option<Layout> {
        let identities = [arrangement(self.black)?, arrangement(self.red)?].concat();
        Layout::new(&Board::start(), identities).ok()
    }
}

/// The number of arrangements of the identities in a pool.
fn arrangements(pool: Pool) -> u32 {
    let mut result = 1u64;
    let mut placed = 0;
    // Multiplied in one binomial coefficient per type, which keeps every step a whole number.
    for (_, count) in pool.iter() {
        for i in 1..=u64::from(count) {
            placed += 1;
            result = result * placed / i;
        }
    }
    result as u32
}

/// The number of arrangements of a pool that start with `identity`.
fn starting_with(identity: PieceType, mut pool: Pool) -> u32 {
    if !pool.contains(identity) {
        return 0;
    }
    pool.remove(identity);
    arrangements(pool)
}

fn index(identities: &[PieceType]) -> u32 {
    let mut pool: Pool = identities.iter().copied().collect();
    let mut index = 0;
    for &identity in identities {
        // Every arrangement with a lesser identity here comes before.
        let lesser = PieceType::IDENTITIES.into_iter().take_while(|&t| t != identity);
        index += lesser.map(|t| starting_with(t, pool)).sum::<u32>();
        pool.remove(identity);
    }
    index
}

fn arrangement(mut index: u32) -> Option<Vec<PieceType>> {
    if index >= ARRANGEMENTS {
        return None;
    }
    let mut pool = Pool::FULL;
    let mut identities = Vec::with_capacity(15);
    while !pool.is_empty() {
        let next = PieceType::IDENTITIES.into_iter().find(|&identity| {
            let count = starting_with(identity, pool);
            let found = index < count;
            if !found {
                index -= count;
            }
            found
        });
        let identity = next.expect("an index of an arrangement");
        pool.remove(identity);
        identities.push(identity);
    }
    Some(identities)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbers(letters: &str) -> Option<LayoutNumbers> {
        LayoutNumbers::of(&Layout::parse(letters, &Board::start()).unwrap())
    }

    #[test]
    fn numbers_count_in_lexicographic_order() {
        assert_eq!(arrangements(Pool::FULL), ARRANGEMENTS);
        for (letters, black, red) in [
            ("aaeehhrrccsssssAAEEHHRRCCSSSSS", 0, 0),
            ("sssssccrrhheeaaSSSSSCCRRHHEEAA", ARRANGEMENTS - 1, ARRANGEMENTS - 1),
            ("rheaaehrccsssssSSSSSCCRHEAAEHR", 150_186_960, 340_539_990),
            ("scsascassheerhrSESHASSSRCAECRH", 303_884_221, 255_867_725),
        ] {
            let expected = LayoutNumbers { black, red };
            assert_eq!(numbers(letters), Some(expected));
            let layout = expected.layout().unwrap();
            assert_eq!(layout.letters(&Board::start()), letters);
        }
        assert_eq!(numbers(&format!("{}{}", "s".repeat(15), "S".repeat(15))), None);
        assert_eq!(LayoutNumbers { black: ARRANGEMENTS, red: 0 }.layout(), None);
        assert_eq!(LayoutNumbers { black: 0, red: ARRANGEMENTS }.layout(), None);
    }

    #[test]
    fn numbers_round_trip() {
        for i in 0..500 {
            let spread = |step: u64| (i * step % u64::from(ARRANGEMENTS)) as u32;
            let numbers = LayoutNumbers { black: spread(271_828_183), red: spread(314_159_265) };
            assert_eq!(LayoutNumbers::of(&numbers.layout().unwrap()), Some(numbers));
        }
    }
}
