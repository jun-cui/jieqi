//! Threat inputs: which piece attacks which.
//!
//! Besides where every piece stands, the network is told every attack of one piece on another:
//! how the attacker moves and whose it is, and what the attacked piece is (its identity, or that
//! it is dark), whose it is and where it stands. A piece attacks a point if it could capture
//! there under the movement rules (rules 3 to 5), so the same list holds the threats against a
//! side's pieces and what defends them. A dark piece attacks as its role, the type of its
//! starting point, and a dark piece in the Advisor role only inside the palace.
//!
//! Generals are left out as attacked pieces: no position the network is trained on or asked
//! about has the side to move under jiang (the search answers jiang itself), and the other
//! General can never be attacked. They count as attackers.
//!
//! A first layer that only adds up which piece stands where cannot tell whether a line between
//! a Chariot and its target is open, or whether exactly one piece stands between a Cannon and
//! its target: each depends on several points at once. These inputs say so directly.
//!
//! A move changes few attacks: those of the piece that moves and the one it captures, those on
//! the two points, and those of Chariots, Cannons, Horses and Elephants whose lines, legs or
//! eyes run through them. [`ThreatDelta::compute`] finds exactly those, so that the first layer
//! can be updated move by move like the rest of it.

use jieqi_core::attacks::{
    advisor_attacks, cannon_attacks, chariot_attacks, elephant_attacks, far_side, general_attacks,
    horse_attackers, horse_attacks, palace, soldier_attackers, soldier_attacks,
};
use jieqi_core::{Bitboard, Board, Move, Piece, PieceType, Point, Side};

use super::features::{DARK_SLOT, Orientation};

/// Kinds of attacked pieces: Advisor, Elephant, Horse, Chariot, Cannon, Soldier, dark.
pub const VICTIM_KINDS: usize = 7;
/// Attacker roles: the seven piece types.
const ROLES: usize = PieceType::COUNT;

/// The points an attacked piece of `kind` can stand on when the attacker moves as `role`: a dark
/// piece on one of the 15 starting points of its side, anything a General attacks on one of the
/// nine points of the General's palace, anything else anywhere.
const fn slots(role: usize, kind: usize) -> usize {
    if kind == 6 {
        15
    } else if role == 0 {
        9
    } else {
        Point::COUNT
    }
}

/// Where the features of each attacker (own or opposing, role), attacked piece (own or
/// opposing, kind) start, and how many there are in all.
const LAYOUT: ([[[[u16; VICTIM_KINDS]; 2]; ROLES]; 2], usize) = {
    let mut base = [[[[0u16; VICTIM_KINDS]; 2]; ROLES]; 2];
    let mut next = 0;
    let mut a = 0;
    while a < 2 {
        let mut r = 0;
        while r < ROLES {
            let mut v = 0;
            while v < 2 {
                let mut k = 0;
                while k < VICTIM_KINDS {
                    base[a][r][v][k] = next as u16;
                    next += slots(r, k);
                    k += 1;
                }
                v += 1;
            }
            r += 1;
        }
        a += 1;
    }
    (base, next)
};
static BASE: [[[[u16; VICTIM_KINDS]; 2]; ROLES]; 2] = LAYOUT.0;

/// The number of threat features: for an own or opposing attacker of one of seven roles and an
/// own or opposing attacked piece of one of seven kinds, one for each point it can stand on.
pub const THREAT_FEATURES: usize = LAYOUT.1;

/// The number of a palace point within its palace, in the view's points (both palaces alike).
#[inline(always)]
const fn palace_slot(point: usize) -> usize {
    let (row, column) = (point / 9, point % 9);
    let row = if row >= 7 { row - 7 } else { row };
    row * 3 + column.saturating_sub(3)
}

/// No position has more attacks than this. A side has at most 15 pieces besides its General,
/// at most four of which move as Horses (two revealed, two dark), which attack at most eight
/// pieces each; every other piece attacks at most four: 4 · 8 + 11 · 4 + 4 for the General is
/// 80 a side.
pub const MAX_THREATS: usize = 160;

/// The most attacks a move may change before the network sums its threat inputs afresh
/// instead. Moves change about a dozen; hardly any change more than 40.
pub const MAX_CHANGES: usize = 64;

/// One piece attacking another, packed into 32 bits: the attacker's point (bits 0–6), the
/// attacked point (7–13), the attacker's side (14) and role (15–17), the attacked piece's side
/// (18) and kind (19–21).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Threat(u32);

impl Threat {
    #[inline(always)]
    const fn new(
        attacker: Point,
        side: Side,
        role: PieceType,
        victim: Point,
        packed: u32,
    ) -> Threat {
        Threat(
            attacker.index() as u32
                | (victim.index() as u32) << 7
                | (side as u32) << 14
                | (role.index() as u32) << 15
                | packed << 18,
        )
    }

    /// The attacker's point.
    #[inline(always)]
    pub fn attacker(self) -> Point {
        Point::from_index((self.0 & 0x7F) as usize).expect("a point")
    }

    /// The attacked point.
    #[inline(always)]
    pub fn victim(self) -> Point {
        Point::from_index((self.0 >> 7 & 0x7F) as usize).expect("a point")
    }

    #[inline(always)]
    pub(crate) const fn victim_index(self) -> usize {
        (self.0 >> 7 & 0x7F) as usize
    }

    /// The attacker's side: 0 Red, 1 Black.
    #[inline(always)]
    pub(crate) const fn attacker_side(self) -> usize {
        (self.0 >> 14 & 1) as usize
    }

    /// How the attacker moves, as [`PieceType::index`].
    #[inline(always)]
    pub(crate) const fn role(self) -> usize {
        (self.0 >> 15 & 7) as usize
    }

    /// The attacked piece's side: 0 Red, 1 Black.
    #[inline(always)]
    pub(crate) const fn victim_side(self) -> usize {
        (self.0 >> 18 & 1) as usize
    }

    /// The attacked piece's kind: 0 to 5 for Advisor to Soldier, 6 for a dark piece.
    #[inline(always)]
    pub(crate) const fn victim_kind(self) -> usize {
        (self.0 >> 19 & 7) as usize
    }
}

impl std::fmt::Debug for Threat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const KINDS: [char; 7] = ['A', 'E', 'H', 'R', 'C', 'S', 'X'];
        let side = |s: usize| if s == 0 { "red" } else { "black" };
        write!(
            f,
            "{} {} on {} attacks {} {} on {}",
            side(self.attacker_side()),
            PieceType::ALL[self.role()].letter(),
            self.attacker(),
            side(self.victim_side()),
            KINDS[self.victim_kind()],
            self.victim(),
        )
    }
}

/// The side and kind of an attacked piece, as the bits above bit 18 hold them.
#[inline(always)]
fn victim_bits(piece: Piece) -> u32 {
    let kind = match piece {
        Piece::Dark(_) => 6,
        Piece::Revealed(_, piece_type) => piece_type.index() as u32 - 1,
    };
    piece.side() as u32 | kind << 1
}

/// The same for the piece on an occupied point.
#[inline(always)]
fn bits_on(board: &Board, point: Point) -> u32 {
    victim_bits(board.piece(point).expect("an occupied point"))
}

/// The points a piece of `side` that moves as `role` attacks from `point` when the points of
/// `occupied` hold pieces, on a board that is `confined` or not (the `confined` modifier keeps
/// revealed Advisors in the palace and revealed Elephants on their side of the river).
#[inline(always)]
fn attacks(
    role: PieceType,
    side: Side,
    dark: bool,
    confined: bool,
    point: Point,
    occupied: Bitboard,
) -> Bitboard {
    match role {
        PieceType::General => general_attacks(point),
        PieceType::Advisor if dark || confined => advisor_attacks(point) & palace(side),
        PieceType::Advisor => advisor_attacks(point),
        PieceType::Elephant if confined => {
            elephant_attacks(point, occupied) & far_side(side.opponent())
        }
        PieceType::Elephant => elephant_attacks(point, occupied),
        PieceType::Horse => horse_attacks(point, occupied),
        PieceType::Chariot => chariot_attacks(point, occupied),
        PieceType::Cannon => cannon_attacks(point, occupied),
        PieceType::Soldier => soldier_attacks(side, point),
    }
}

/// The pieces, of either side, whose attacks can change when what stands on `point` changes
/// and the points of `occupied` hold pieces: those that attack it, and with `through` also
/// those whose line, leg or eye runs through it (Chariots and Cannons that see it first, Horses
/// next to it, Elephants diagonally next to it).
#[inline(always)]
fn touching(board: &Board, point: Point, occupied: Bitboard, through: bool) -> Bitboard {
    let chariots = board.movers(PieceType::Chariot);
    let cannons = board.movers(PieceType::Cannon);
    let horses = board.movers(PieceType::Horse);
    let elephants = board.movers(PieceType::Elephant);
    let soldiers = board.movers(PieceType::Soldier);
    let mut advisors = board.movers(PieceType::Advisor);
    if !(palace(Side::Red) | palace(Side::Black)).contains(point) {
        // In the Advisor role a dark piece is confined to its palace.
        advisors = advisors.minus(board.dark());
    }
    let line = chariot_attacks(point, occupied);
    let mut found = (line & chariots)
        | (cannon_attacks(point, occupied) & cannons)
        | (horse_attackers(point, occupied) & horses)
        | (elephant_attacks(point, occupied) & elephants)
        | (advisor_attacks(point) & advisors)
        | (soldier_attackers(Side::Red, point) & soldiers & board.side(Side::Red))
        | (soldier_attackers(Side::Black, point) & soldiers & board.side(Side::Black))
        | (general_attacks(point) & board.movers(PieceType::General));
    if through {
        found |= (line & cannons)
            | (ORTHOGONAL[point.index()] & horses)
            | (DIAGONAL[point.index()] & elephants);
    }
    found
}

/// The four orthogonal neighbors of every point: where the Horses stand whose leg it is.
static ORTHOGONAL: [Bitboard; Point::COUNT] = neighbors(true);
/// The four diagonal neighbors: where the Elephants stand whose eye it is.
static DIAGONAL: [Bitboard; Point::COUNT] = neighbors(false);

const fn neighbors(orthogonal: bool) -> [Bitboard; Point::COUNT] {
    let mut table = [Bitboard::EMPTY; Point::COUNT];
    let mut p = 0;
    while p < Point::COUNT {
        let (c, r) = ((p % 9) as i32, (p / 9) as i32);
        let steps: [(i32, i32); 4] = if orthogonal {
            [(0, 1), (0, -1), (1, 0), (-1, 0)]
        } else {
            [(1, 1), (1, -1), (-1, 1), (-1, -1)]
        };
        let mut bits = 0u128;
        let mut i = 0;
        while i < 4 {
            let (nc, nr) = (c + steps[i].0, r + steps[i].1);
            if nc >= 0 && nc < 9 && nr >= 0 && nr < 10 {
                bits |= 1 << (nr * 9 + nc);
            }
            i += 1;
        }
        table[p] = Bitboard::from_bits(bits);
        p += 1;
    }
    table
}

/// Every attack in a position, in no particular order.
#[derive(Clone)]
pub struct ThreatList {
    items: [Threat; MAX_THREATS],
    len: usize,
}

impl Default for ThreatList {
    fn default() -> ThreatList {
        ThreatList::new()
    }
}

impl ThreatList {
    /// An empty list.
    pub const fn new() -> ThreatList {
        ThreatList { items: [Threat(0); MAX_THREATS], len: 0 }
    }

    /// The attacks.
    #[inline(always)]
    pub fn as_slice(&self) -> &[Threat] {
        &self.items[..self.len]
    }

    #[inline(always)]
    fn push(&mut self, threat: Threat) {
        // The bound holds for every position (see MAX_THREATS); the check keeps memory safe if
        // it ever did not.
        if self.len < MAX_THREATS {
            self.items[self.len] = threat;
            self.len += 1;
        }
    }

    /// Every attack on `board`.
    pub fn of(board: &Board) -> ThreatList {
        let mut list = ThreatList::new();
        let occupied = board.occupied();
        let confined = board.confined();
        let targets = occupied.minus(
            Bitboard::of(board.general(Side::Red)) | Bitboard::of(board.general(Side::Black)),
        );
        for point in occupied {
            let piece = board.piece(point).expect("an occupied point");
            let role = board.moves_as(point).expect("an occupied point");
            let side = piece.side();
            for victim in attacks(role, side, piece.is_dark(), confined, point, occupied) & targets
            {
                list.push(Threat::new(point, side, role, victim, bits_on(board, victim)));
            }
        }
        list
    }
}

/// What a move changes among the attacks.
#[derive(Clone, Copy)]
pub struct ThreatDelta {
    removed: [Threat; MAX_CHANGES],
    added: [Threat; MAX_CHANGES],
    n_removed: u8,
    n_added: u8,
    /// More attacks changed than the lists hold: the threat inputs have to be summed afresh.
    pub overflow: bool,
}

impl Default for ThreatDelta {
    fn default() -> ThreatDelta {
        ThreatDelta::NONE
    }
}

impl ThreatDelta {
    /// No change, as for passing.
    pub const NONE: ThreatDelta = ThreatDelta {
        removed: [Threat(0); MAX_CHANGES],
        added: [Threat(0); MAX_CHANGES],
        n_removed: 0,
        n_added: 0,
        overflow: false,
    };

    /// The attacks the move ends.
    #[inline(always)]
    pub fn removed(&self) -> &[Threat] {
        &self.removed[..self.n_removed as usize]
    }

    /// The attacks the move starts.
    #[inline(always)]
    pub fn added(&self) -> &[Threat] {
        &self.added[..self.n_added as usize]
    }

    #[inline(always)]
    fn remove(&mut self, threat: Threat) {
        if (self.n_removed as usize) < MAX_CHANGES {
            self.removed[self.n_removed as usize] = threat;
            self.n_removed += 1;
        } else {
            self.overflow = true;
        }
    }

    #[inline(always)]
    fn add(&mut self, threat: Threat) {
        if (self.n_added as usize) < MAX_CHANGES {
            self.added[self.n_added as usize] = threat;
            self.n_added += 1;
        } else {
            self.overflow = true;
        }
    }

    /// Writes into `self` what making the legal move `mv` on `board` changes among the attacks.
    /// `reveal` is the identity of the moving piece if it is dark.
    #[inline]
    pub fn compute(&mut self, board: &Board, mv: Move, reveal: Option<PieceType>) {
        self.n_removed = 0;
        self.n_added = 0;
        self.overflow = false;
        let (from, to) = (mv.from(), mv.to());
        let (from_bit, to_bit) = (Bitboard::of(from), Bitboard::of(to));
        let mover = board.piece(from).expect("a piece to move");
        let us = mover.side();
        let captured = board.piece(to);
        let old = board.occupied();
        let new = (old ^ from_bit) | to_bit;
        let confined = board.confined();
        let generals =
            Bitboard::of(board.general(Side::Red)) | Bitboard::of(board.general(Side::Black));
        let landed_type = match mover {
            Piece::Dark(_) => reveal.expect("a reveal for a dark piece"),
            Piece::Revealed(_, piece_type) => piece_type,
        };
        let landed = Piece::Revealed(us, landed_type);
        let new_generals = if landed_type == PieceType::General {
            (generals ^ from_bit) | to_bit
        } else {
            generals
        };
        let (old_targets, new_targets) = (old.minus(generals), new.minus(new_generals));
        // The piece attacked on a point before and after the move: the same except on `to`
        // (`from` is empty after it, so attacked by nothing).
        let before_bits = |victim: Point| bits_on(board, victim);
        let after_bits =
            |victim: Point| if victim == to { victim_bits(landed) } else { bits_on(board, victim) };

        // The piece that moves: all its attacks from `from` end, all from `to` begin.
        let role = board.moves_as(from).expect("a piece to move");
        for victim in attacks(role, us, mover.is_dark(), confined, from, old) & old_targets {
            self.remove(Threat::new(from, us, role, victim, before_bits(victim)));
        }
        for victim in attacks(landed_type, us, false, confined, to, new) & new_targets {
            self.add(Threat::new(to, us, landed_type, victim, after_bits(victim)));
        }
        // The piece captured: all its attacks end.
        if let Some(piece) = captured {
            let role = board.moves_as(to).expect("an occupied point");
            for victim in
                attacks(role, piece.side(), piece.is_dark(), confined, to, old) & old_targets
            {
                self.remove(Threat::new(to, piece.side(), role, victim, before_bits(victim)));
            }
        }

        // Every other piece whose attacks can change: those that attack `from` before the move
        // or `to` after it, and those whose line, leg or eye runs through a point whose
        // occupancy changes: `from` always, `to` when nothing is captured there. (A piece that
        // attacked a captured piece on `to` and no longer does after the move lost its attack
        // through `from`: a Cannon whose screen moved away, which the first set holds.)
        let affected =
            touching(board, from, old, true) | touching(board, to, new, captured.is_none());
        let affected = (affected & old).minus(from_bit | to_bit);
        for point in affected {
            let piece = board.piece(point).expect("an occupied point");
            let role = board.moves_as(point).expect("an occupied point");
            let side = piece.side();
            let dark = piece.is_dark();
            let before = attacks(role, side, dark, confined, point, old) & old_targets;
            let after = attacks(role, side, dark, confined, point, new) & new_targets;
            // Where the attacked point holds the same before and after, nothing changes; on
            // `from` and `to` it never does.
            let same = (before & after).minus(from_bit | to_bit);
            for victim in before.minus(same) {
                self.remove(Threat::new(point, side, role, victim, before_bits(victim)));
            }
            for victim in after.minus(same) {
                self.add(Threat::new(point, side, role, victim, after_bits(victim)));
            }
        }
    }
}

impl Orientation {
    /// The threat feature of an attack from this side's point of view.
    #[inline(always)]
    pub fn threat_index(self, threat: Threat) -> usize {
        let us = self.perspective() as usize;
        let attacker = (threat.attacker_side() != us) as usize;
        let victim = (threat.victim_side() != us) as usize;
        let (role, kind) = (threat.role(), threat.victim_kind());
        let point = self.oriented(threat.victim_index());
        let slot = if kind == 6 {
            DARK_SLOT[point] as usize
        } else if role == 0 {
            palace_slot(point)
        } else {
            point
        };
        debug_assert!(slot < slots(role, kind), "{threat:?}");
        BASE[attacker][role][victim][kind] as usize + slot
    }
}

/// Writes the threat features of the position on `board` from `perspective`'s point of view into
/// `out` and returns how many there are.
pub fn threat_features(perspective: Side, board: &Board, out: &mut [u16; MAX_THREATS]) -> usize {
    let orientation = Orientation::new(perspective, board.general(perspective));
    let list = ThreatList::of(board);
    for (slot, &threat) in out.iter_mut().zip(list.as_slice()) {
        *slot = orientation.threat_index(threat) as u16;
    }
    list.as_slice().len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use jieqi_core::{MoveList, Moves, Position};

    fn sorted(list: &[Threat]) -> Vec<Threat> {
        let mut v = list.to_vec();
        v.sort_unstable();
        v
    }

    /// Plays random games from `start` and checks every move's changes against the lists
    /// computed afresh. Returns the moves checked.
    fn check_random_games(start: &Position, confined: bool, games: u64, seed: u64) -> usize {
        let mut rng = seed;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut moves_checked = 0;
        for _game in 0..games {
            let mut board = start.board().clone();
            board.set_confined(confined);
            // Captured dark pieces are not taken out of the pools: what they were does not
            // matter to the attacks, and the pools stay large enough for every reveal.
            let mut pools = start.pools();
            for _ply in 0..300 {
                let mut moves = MoveList::new();
                board.generate(Moves::All, &mut moves);
                if moves.is_empty() {
                    break;
                }
                // Captures more often than at random, so that the board empties.
                let captures: Vec<Move> =
                    moves.iter().copied().filter(|m| board.piece(m.to()).is_some()).collect();
                let mv = if !captures.is_empty() && next() % 3 == 0 {
                    captures[next() as usize % captures.len()]
                } else {
                    moves[next() as usize % moves.len()]
                };
                let us = board.turn();
                let reveal = board.is_dark(mv.from()).then(|| {
                    let pool = pools[us.index()];
                    pool.iter().nth(next() as usize % pool.distinct() as usize).unwrap().0
                });
                let before = ThreatList::of(&board);
                let mut delta = ThreatDelta::NONE;
                delta.compute(&board, mv, reveal);
                board.make_move(mv, reveal);
                if let Some(identity) = reveal {
                    pools[us.index()].remove(identity);
                }
                let after = ThreatList::of(&board);
                assert!(after.as_slice().len() <= MAX_THREATS);
                if delta.overflow {
                    continue;
                }
                let mut expected = sorted(before.as_slice());
                for t in delta.removed() {
                    let at = expected
                        .iter()
                        .position(|x| x == t)
                        .unwrap_or_else(|| panic!("{mv} removes {t:?}, which is not there"));
                    expected.remove(at);
                }
                expected.extend_from_slice(delta.added());
                expected.sort_unstable();
                assert_eq!(expected, sorted(after.as_slice()), "after {mv} on\n{board}");
                moves_checked += 1;
            }
        }
        moves_checked
    }

    #[test]
    fn deltas_agree_with_threats_computed_afresh() {
        let checked = check_random_games(&Position::start(), false, 400, 0x1234_5678_9ABC_DEF0);
        assert!(checked > 50_000, "{checked}");
    }

    #[test]
    fn deltas_agree_on_confined_boards() {
        // Xiangqi, and Jieqi with the confinement, where reveals put Advisors and Elephants
        // anywhere and confined ones can only go home.
        let xiangqi = "rheagaehr/9/1c5c1/s1s1s1s1s/9/9/S1S1S1S1S/1C5C1/9/RHEAGAEHR r - - 0 1";
        let checked = check_random_games(&xiangqi.parse().unwrap(), true, 150, 7)
            + check_random_games(&Position::start(), true, 150, 11);
        assert!(checked > 30_000, "{checked}");
    }

    #[test]
    fn the_start_has_the_attacks_it_should() {
        let start = Position::start();
        let list = ThreatList::of(start.board());
        let mut by_role = [0; 7];
        for t in list.as_slice() {
            by_role[t.role()] += 1;
        }
        // In the Chariot role a0 attacks b0 and a3, and so on for i0, a9 and i9. In the
        // Cannon role b2 attacks b9 over b7 (along its row the first piece, h2, has nothing
        // behind it), and so on for h2, b7 and h7. Each General attacks its two Advisors.
        // Horses, Elephants, Advisors and Soldiers attack only empty points.
        let expected = [4, 0, 0, 0, 8, 4, 0];
        assert_eq!(by_role, expected);
        assert!(list.as_slice().iter().all(|t| t.victim_kind() == 6));
        assert_eq!(list.as_slice().len(), 16);
    }

    #[test]
    fn threat_features_are_in_range_and_mirror_with_the_general() {
        let left: Position = "3g5/9/9/9/3S5/2r6/9/9/9/3G5 r - - 0 1".parse().unwrap();
        let right: Position = "5g3/9/9/9/5S3/6r2/9/9/9/5G3 r - - 0 1".parse().unwrap();
        for side in Side::ALL {
            let (mut a, mut b) = ([0u16; MAX_THREATS], [0u16; MAX_THREATS]);
            let n = threat_features(side, left.board(), &mut a);
            let m = threat_features(side, right.board(), &mut b);
            let (mut a, mut b) = (a[..n].to_vec(), b[..m].to_vec());
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b);
            assert!(a.iter().all(|&f| (f as usize) < THREAT_FEATURES));
        }
    }
}
