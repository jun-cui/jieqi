//! What the tests share: reproducible random numbers, and a reference for the movement rules
//! that is deliberately naive.
#![allow(dead_code)]

use jieqi_core::{Board, Layout, Move, Piece, PieceType, Point, Pool, Side};

/// Reproducible random numbers (SplitMix64).
pub struct Random(pub u64);

impl Random {
    /// A number less than `n`.
    pub fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ z >> 31) % n as u64) as usize
    }

    /// One of `items`.
    pub fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }

    /// The identities of a side, in random order.
    pub fn identities(&mut self) -> Vec<PieceType> {
        let mut identities: Vec<PieceType> = Pool::FULL
            .iter()
            .flat_map(|(identity, count)| std::iter::repeat_n(identity, count as usize))
            .collect();
        for i in (1..identities.len()).rev() {
            identities.swap(i, self.below(i + 1));
        }
        identities
    }

    /// A layout of the starting position.
    pub fn layout(&mut self) -> Layout {
        let identities = [self.identities(), self.identities()].concat();
        Layout::new(&Board::start(), identities).expect("30 identities")
    }

    /// A random selection of pieces on random points, if that makes a valid board. Those on
    /// dark starting points may be dark. There are up to `most` pieces of each side besides its
    /// General.
    pub fn scatter(&mut self, most: usize) -> Option<Board> {
        let mut pieces = [None; Point::COUNT];
        for (side, row) in [(Side::Red, 0), (Side::Black, 7)] {
            let point = Point::new(3 + self.below(3), row + self.below(3)).unwrap();
            pieces[point.index()] = Some(Piece::Revealed(side, PieceType::General));
        }
        for side in Side::ALL {
            let count = self.below(most + 1);
            for identity in self.identities().into_iter().take(count) {
                let point = Point::from_index(self.below(Point::COUNT)).unwrap();
                let dark = point.dark_role(side).is_some() && self.below(2) == 0;
                if pieces[point.index()].is_none() {
                    pieces[point.index()] = Some(match dark {
                        true => Piece::Dark(side),
                        false => Piece::Revealed(side, identity),
                    });
                }
            }
        }
        Board::new(&pieces, self.pick(&Side::ALL)).ok()
    }
}

const ORTHOGONAL: [(i32, i32); 4] = [(0, 1), (0, -1), (1, 0), (-1, 0)];
const DIAGONAL: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

/// The column and the row of a point.
pub fn xy(point: Point) -> (i32, i32) {
    (point.column() as i32, point.row() as i32)
}

/// The point with this column and row.
pub fn point((c, r): (i32, i32)) -> Point {
    Point::new(c as usize, r as usize).expect("on the board")
}

fn on_board(c: i32, r: i32) -> bool {
    (0..9).contains(&c) && (0..10).contains(&r)
}

fn in_palace(side: Side, c: i32, r: i32) -> bool {
    let rows = if side == Side::Red { 0..=2 } else { 7..=9 };
    (3..=5).contains(&c) && rows.contains(&r)
}

/// Whether a row is on a side's own half of the board.
pub fn on_own_side(side: Side, r: i32) -> bool {
    if side == Side::Red { r <= 4 } else { r >= 5 }
}

/// A piece on a board of the [`Reference`].
#[derive(Clone, Copy, PartialEq)]
pub struct Standing {
    pub side: Side,
    pub moves_as: PieceType,
    pub dark: bool,
}

/// A board that follows the rules as they are written, and knows nothing of bitboards or of
/// pieces that shield the General: what stands on each point, by row and column.
///
/// A move is legal if, after making it, no opposing piece can reach the General and the Generals
/// do not face each other.
#[derive(Clone, Copy)]
pub struct Reference(pub [[Option<Standing>; 9]; 10]);

impl Reference {
    pub fn new(board: &Board) -> Reference {
        let mut points = [[None; 9]; 10];
        for point in Point::all() {
            points[point.row()][point.column()] = board.piece(point).map(|piece| match piece {
                Piece::Revealed(side, moves_as) => Standing { side, moves_as, dark: false },
                Piece::Dark(side) => {
                    let (owner, role) = point.role().expect("a starting point");
                    assert_eq!(owner, side);
                    Standing { side, moves_as: role, dark: true }
                }
            });
        }
        Reference(points)
    }

    pub fn at(&self, c: i32, r: i32) -> Option<Standing> {
        if on_board(c, r) { self.0[r as usize][c as usize] } else { None }
    }

    /// The column and the row of every piece, and the piece.
    pub fn pieces(&self) -> impl Iterator<Item = (i32, i32, Standing)> + '_ {
        let points = (0..10).flat_map(|r| (0..9).map(move |c| (c, r)));
        points.filter_map(|(c, r)| self.at(c, r).map(|piece| (c, r, piece)))
    }

    /// Where the piece on a point may go under the movement rules.
    pub fn moves_from(&self, c: i32, r: i32) -> Vec<(i32, i32)> {
        let piece = self.at(c, r).expect("a piece");
        let mut moves = Vec::new();
        let mut land = |c: i32, r: i32| {
            if on_board(c, r) && self.at(c, r).is_none_or(|other| other.side != piece.side) {
                moves.push((c, r));
            }
        };
        match piece.moves_as {
            PieceType::General => {
                for (dc, dr) in ORTHOGONAL {
                    if in_palace(piece.side, c + dc, r + dr) {
                        land(c + dc, r + dr);
                    }
                }
            }
            PieceType::Advisor => {
                for (dc, dr) in DIAGONAL {
                    if !piece.dark || in_palace(piece.side, c + dc, r + dr) {
                        land(c + dc, r + dr);
                    }
                }
            }
            PieceType::Elephant => {
                for (dc, dr) in DIAGONAL {
                    let eye_free = on_board(c + dc, r + dr) && self.at(c + dc, r + dr).is_none();
                    if eye_free && (!piece.dark || on_own_side(piece.side, r + 2 * dr)) {
                        land(c + 2 * dc, r + 2 * dr);
                    }
                }
            }
            PieceType::Horse => {
                for (dc, dr) in ORTHOGONAL {
                    if on_board(c + dc, r + dr) && self.at(c + dc, r + dr).is_none() {
                        // One more point ahead, and one to either side.
                        land(c + 2 * dc + dr, r + 2 * dr + dc);
                        land(c + 2 * dc - dr, r + 2 * dr - dc);
                    }
                }
            }
            PieceType::Chariot | PieceType::Cannon => {
                for (dc, dr) in ORTHOGONAL {
                    let (mut c, mut r) = (c + dc, r + dr);
                    while on_board(c, r) && self.at(c, r).is_none() {
                        land(c, r);
                        (c, r) = (c + dc, r + dr);
                    }
                    if piece.moves_as == PieceType::Cannon {
                        // Jump the screen and look for the next piece.
                        (c, r) = (c + dc, r + dr);
                        while on_board(c, r) && self.at(c, r).is_none() {
                            (c, r) = (c + dc, r + dr);
                        }
                    }
                    land(c, r);
                }
            }
            PieceType::Soldier => {
                land(c, if piece.side == Side::Red { r + 1 } else { r - 1 });
                if !on_own_side(piece.side, r) {
                    land(c - 1, r);
                    land(c + 1, r);
                }
            }
        }
        moves
    }

    pub fn general(&self, side: Side) -> (i32, i32) {
        let is_general = |p: &Standing| p.side == side && p.moves_as == PieceType::General;
        let (c, r, _) = self.pieces().find(|(_, _, piece)| is_general(piece)).expect("a General");
        (c, r)
    }

    pub fn is_under_jiang(&self, side: Side) -> bool {
        let (own, other) = (self.general(side), self.general(side.opponent()));
        let mut between = own.1.min(other.1) + 1..own.1.max(other.1);
        let facing = own.0 == other.0 && between.all(|r| self.at(own.0, r).is_none());
        let mut enemies = self.pieces().filter(|(_, _, piece)| piece.side != side);
        facing || enemies.any(|(c, r, _)| self.moves_from(c, r).contains(&own))
    }

    pub fn after(&self, from: (i32, i32), to: (i32, i32)) -> Reference {
        let mut after = *self;
        after.0[to.1 as usize][to.0 as usize] = self.at(from.0, from.1);
        after.0[from.1 as usize][from.0 as usize] = None;
        after
    }

    /// Whether a side may capture on a point, other than that of a General, as far as the
    /// safety of its own General is concerned.
    pub fn is_safe(&self, from: (i32, i32), to: (i32, i32)) -> bool {
        let side = self.at(from.0, from.1).expect("a piece").side;
        !self.after(from, to).is_under_jiang(side)
    }

    pub fn legal_moves(&self, side: Side) -> Vec<Move> {
        let mut moves = Vec::new();
        for (c, r, _) in self.pieces().filter(|(_, _, piece)| piece.side == side) {
            for to in self.moves_from(c, r) {
                if self.is_safe((c, r), to) {
                    moves.push(Move::new(point((c, r)), point(to)));
                }
            }
        }
        moves.sort_by_key(|mv| mv.bits());
        moves
    }
}
