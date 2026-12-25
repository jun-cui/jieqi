//! Threat inputs: which piece attacks which.
//!
//! Besides where every piece stands, the network is told every attack of one piece on another:
//! what the attacker is (its type, or that it is dark), whose it is and where it stands, and the
//! same of the attacked piece. A piece attacks a point if it could capture there under the
//! movement rules (rules 3 to 5), so the same list holds the threats against a side's pieces and
//! what defends them. A dark piece attacks as its role, the type of its starting point, and a dark
//! piece in the Advisor role only inside the palace.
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
//! eyes run through them. [`ThreatDelta`] finds exactly those, so that the first layer can be
//! updated move by move like the rest of it.

use jieqi_core::attacks::{
    advisor_attacks, cannon_attacks, chariot_attacks, elephant_attacks, general_attacks,
    horse_attackers, horse_attacks, palace, soldier_attackers, soldier_attacks,
};
use jieqi_core::{Bitboard, Board, Move, Piece, PieceType, Point, Side};

use super::features::Orientation;

/// Kinds of attackers: the seven piece types, and a dark piece, which moves as the role of the
/// starting point it stands on.
const ATTACKER_KINDS: usize = PieceType::COUNT + 1;
const DARK: usize = PieceType::COUNT;
/// Kinds of attacked pieces: Advisor, Elephant, Horse, Chariot, Cannon, Soldier, dark.
const VICTIM_KINDS: usize = 7;

/// The number of threat features. An attacker of each kind on each point has a pair with every
/// point it attacks on some board, and each pair has a feature for every kind of attacked piece,
/// of the attacker's side or the other, and for the attacker being the view's own or not.
pub const THREAT_FEATURES: usize = pairs().1 * PER_PAIR;
const PER_PAIR: usize = 2 * VICTIM_KINDS * 2;

/// The points an attacker of one kind on one point attacks on some board, and the number of its
/// first pair: the pairs of an attacker are numbered in the order of these points.
#[derive(Clone, Copy)]
struct Reach {
    points: u128,
    first: u32,
}

static REACH: [[Reach; Point::COUNT]; ATTACKER_KINDS] = pairs().0;

/// That table, and how many pairs there are.
const fn pairs() -> ([[Reach; Point::COUNT]; ATTACKER_KINDS], usize) {
    let mut table = [[Reach { points: 0, first: 0 }; Point::COUNT]; ATTACKER_KINDS];
    let (mut pairs, mut kind) = (0, 0);
    while kind < ATTACKER_KINDS {
        let mut from = 0;
        while from < Point::COUNT {
            let (mut points, mut to) = (0u128, 0);
            while to < Point::COUNT {
                if reaches(kind, from, to) {
                    points |= 1 << to;
                }
                to += 1;
            }
            table[kind][from] = Reach { points, first: pairs };
            pairs += points.count_ones();
            from += 1;
        }
        kind += 1;
    }
    (table, pairs as usize)
}

/// The groups of alike threat features, wherever the attacker stands.
pub const THREAT_GROUPS: usize = PieceType::COUNT * Point::COUNT * PER_PAIR;

/// The group of every threat feature, in their order: that of all whose attacker moves the same
/// way, is the view's own or not, and attacks the same piece on the same point. Training gives
/// each group a row of weights as well, so that what one feature learns helps those like it.
pub fn threat_groups() -> Vec<u32> {
    let mut groups = Vec::with_capacity(THREAT_FEATURES);
    for (kind, attackers) in REACH.iter().enumerate() {
        for (from, reach) in attackers.iter().enumerate() {
            let role = if kind == DARK { dark_role(from).unwrap_or(0) } else { kind };
            for to in Bitboard::from_bits(reach.points) {
                let first = (role * Point::COUNT + to.index()) * PER_PAIR;
                groups.extend(first as u32..(first + PER_PAIR) as u32);
            }
        }
    }
    groups
}

/// Whether a piece of `kind` on `from` attacks `to` on some board, as its own side sees the
/// points (its home at the bottom).
const fn reaches(kind: usize, from: usize, to: usize) -> bool {
    const fn palace(point: usize) -> bool {
        point / 9 <= 2 && point % 9 >= 3 && point % 9 <= 5
    }
    let (columns, rows) = ((to % 9).abs_diff(from % 9), (to / 9).abs_diff(from / 9));
    match kind {
        0 => columns + rows == 1 && palace(from) && palace(to),
        1 => columns == 1 && rows == 1,
        2 => columns == 2 && rows == 2,
        3 => columns + rows == 3 && columns != 0 && rows != 0,
        4 => columns + rows > 0 && (columns == 0 || rows == 0),
        5 => columns + rows > 1 && (columns == 0 || rows == 0),
        6 => columns + rows == 1 && (to > from + 1 || (from >= 45 && rows == 0)),
        _ => match dark_role(from) {
            Some(1) => reaches(1, from, to) && palace(to),
            Some(role) => reaches(role, from, to),
            None => false,
        },
    }
}

/// The type a dark piece on `from` moves as, if one can stand there.
const fn dark_role(from: usize) -> Option<usize> {
    match from {
        0 | 8 => Some(4),
        1 | 7 => Some(3),
        2 | 6 => Some(2),
        3 | 5 => Some(1),
        19 | 25 => Some(5),
        27 | 29 | 31 | 33 | 35 => Some(6),
        _ => None,
    }
}

/// No position has more attacks than this. A side has at most 15 pieces besides its General,
/// at most four of which move as Horses (two revealed, two dark), which attack at most eight
/// pieces each; every other piece attacks at most four: 4 · 8 + 11 · 4 + 4 for the General is
/// 80 a side.
pub const MAX_THREATS: usize = 160;

/// The most attacks a move may change before the network sums its threat inputs afresh
/// instead. Moves change about a dozen; hardly any change more than 40.
pub const MAX_CHANGES: usize = 64;

/// No point is attacked by more pieces than this: every piece but the one on it.
const MAX_ONTO: usize = 32;

/// One piece attacking another, packed into 32 bits: the attacker's point (bits 0–6), the
/// attacked point (7–13), the attacker's side (14) and kind (15–17), the attacked piece's side
/// (18) and kind (19–21).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Threat(u32);

impl Threat {
    #[inline(always)]
    const fn new(attacker: Point, side: Side, kind: usize, victim: Point, packed: u32) -> Threat {
        Threat(
            attacker.index() as u32
                | (victim.index() as u32) << 7
                | (side as u32) << 14
                | (kind as u32) << 15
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

    /// The attacker's side: 0 Red, 1 Black.
    #[inline(always)]
    pub(crate) const fn attacker_side(self) -> usize {
        (self.0 >> 14 & 1) as usize
    }

    /// What the attacker is: its [`PieceType::index`], or 7 for a dark piece.
    #[inline(always)]
    pub(crate) const fn attacker_kind(self) -> usize {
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
            PieceType::ALL.get(self.attacker_kind()).map_or('X', |t| t.letter()),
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

/// What a piece that moves as `role` counts as when it attacks.
#[inline(always)]
const fn attacker_kind(role: PieceType, dark: bool) -> usize {
    if dark { DARK } else { role.index() }
}

/// The same for the piece on an occupied point.
#[inline(always)]
fn bits_on(board: &Board, point: Point) -> u32 {
    victim_bits(board.piece(point).expect("an occupied point"))
}

/// The points a piece of `side` that moves as `role` attacks from `point` when the points of
/// `occupied` hold pieces.
#[inline(always)]
fn attacks(role: PieceType, side: Side, dark: bool, point: Point, occupied: Bitboard) -> Bitboard {
    match role {
        PieceType::General => general_attacks(point),
        PieceType::Advisor if dark => advisor_attacks(point) & palace(side),
        PieceType::Advisor => advisor_attacks(point),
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
        let targets = occupied.minus(generals(board));
        for point in occupied {
            let piece = board.piece(point).expect("an occupied point");
            let role = board.moves_as(point).expect("an occupied point");
            let side = piece.side();
            let dark = piece.is_dark();
            let kind = attacker_kind(role, dark);
            for victim in attacks(role, side, dark, point, occupied) & targets {
                list.push(Threat::new(point, side, kind, victim, bits_on(board, victim)));
            }
        }
        list
    }
}

/// What a move changes among the attacks. It comes in two parts: [`ThreatDelta::leave`] works
/// out what does not depend on the piece that arrives, which every outcome of a reveal shares, and
/// [`ThreatDelta::land`] adds the attacks by that piece and on it.
#[derive(Clone, Copy)]
pub struct ThreatDelta {
    removed: [Threat; MAX_CHANGES],
    added: [Threat; MAX_CHANGES],
    /// The attacks on the point the move goes to, whatever arrives there: the attacked piece is
    /// left out of them.
    onto: [Threat; MAX_ONTO],
    n_removed: u8,
    n_added: u8,
    n_onto: u8,
    /// How many of the attacks added do not depend on the piece that arrives.
    n_shared: u8,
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
        onto: [Threat(0); MAX_ONTO],
        n_removed: 0,
        n_added: 0,
        n_onto: 0,
        n_shared: 0,
        overflow: false,
    };

    /// The attacks the move ends, and those it starts.
    #[inline(always)]
    pub fn whole(&self) -> (&[Threat], &[Threat]) {
        (&self.removed[..self.n_removed as usize], &self.added[..self.n_added as usize])
    }

    /// The part of them that every outcome of a reveal shares.
    #[inline(always)]
    pub fn shared(&self) -> (&[Threat], &[Threat]) {
        (&self.removed[..self.n_removed as usize], &self.added[..self.n_shared as usize])
    }

    /// The rest: the attacks this outcome of a reveal starts besides.
    #[inline(always)]
    pub fn own(&self) -> (&[Threat], &[Threat]) {
        (&[], &self.added[self.n_shared as usize..self.n_added as usize])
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

    /// Writes into `self` what making the legal move `mv` on `board` changes among the attacks,
    /// but for those by and on the piece that arrives.
    #[inline]
    pub fn leave(&mut self, board: &Board, mv: Move) {
        self.n_removed = 0;
        self.n_added = 0;
        self.n_onto = 0;
        self.overflow = false;
        let (from, to) = (mv.from(), mv.to());
        let (from_bit, to_bit) = (Bitboard::of(from), Bitboard::of(to));
        let captured = board.piece(to);
        let old = board.occupied();
        let new = (old ^ from_bit) | to_bit;
        let generals = generals(board);
        let (old_targets, new_targets) = (old.minus(generals), new.minus(generals | to_bit));

        // The piece that leaves, and the one captured: all their attacks end.
        for point in [Some(from), captured.map(|_| to)].into_iter().flatten() {
            let piece = board.piece(point).expect("an occupied point");
            let role = board.moves_as(point).expect("an occupied point");
            let side = piece.side();
            let dark = piece.is_dark();
            let kind = attacker_kind(role, dark);
            for victim in attacks(role, side, dark, point, old) & old_targets {
                self.remove(Threat::new(point, side, kind, victim, bits_on(board, victim)));
            }
        }

        // Every other piece whose attacks can change: those that attack `from` before the move
        // or `to` after it, and those whose line, leg or eye runs through a point whose
        // occupancy changes: `from` always, `to` when nothing is captured there. (A piece that
        // attacked a captured piece on `to` and no longer does after the move lost its attack
        // through `from`: a Cannon whose screen moved away, which the first set holds.)
        let affected =
            touching(board, from, old, true) | touching(board, to, new, captured.is_none());
        for point in (affected & old).minus(from_bit | to_bit) {
            let piece = board.piece(point).expect("an occupied point");
            let role = board.moves_as(point).expect("an occupied point");
            let side = piece.side();
            let dark = piece.is_dark();
            let kind = attacker_kind(role, dark);
            let before = attacks(role, side, dark, point, old) & old_targets;
            let after = attacks(role, side, dark, point, new);
            if after.contains(to) {
                self.onto[self.n_onto as usize] = Threat::new(point, side, kind, to, 0);
                self.n_onto += 1;
            }
            let after = after & new_targets;
            // Where the attacked point holds the same before and after, nothing changes; on
            // `from` and `to` it never does.
            for victim in before.minus(after) {
                self.remove(Threat::new(point, side, kind, victim, bits_on(board, victim)));
            }
            for victim in after.minus(before) {
                self.add(Threat::new(point, side, kind, victim, bits_on(board, victim)));
            }
        }
        self.n_shared = self.n_added;
    }

    /// Adds the attacks by and on the piece that arrives, a `landed` of the moving side, to what
    /// [`ThreatDelta::leave`] found for the same move, in place of those of the last one to
    /// arrive.
    #[inline]
    pub fn land(&mut self, board: &Board, mv: Move, landed: PieceType) {
        self.n_added = self.n_shared;
        let (from, to) = (mv.from(), mv.to());
        let us = board.turn();
        let occupied = (board.occupied() ^ Bitboard::of(from)) | Bitboard::of(to);
        let targets = occupied.minus(generals(board));
        for victim in attacks(landed, us, false, to, occupied) & targets {
            self.add(Threat::new(to, us, landed.index(), victim, bits_on(board, victim)));
        }
        if landed != PieceType::General {
            let bits = victim_bits(Piece::Revealed(us, landed)) << 18;
            for i in 0..self.n_onto as usize {
                self.add(Threat(self.onto[i].0 | bits));
            }
        }
    }
}

/// The points of the two Generals.
#[inline(always)]
fn generals(board: &Board) -> Bitboard {
    Bitboard::of(board.general(Side::Red)) | Bitboard::of(board.general(Side::Black))
}

impl Orientation {
    /// The threat feature of an attack from this side's point of view. Both sides see an attack as
    /// the attacker's side does, its home at the bottom, so their two features lie side by side.
    #[inline(always)]
    pub fn threat_index(self, threat: Threat) -> u32 {
        let attacker = threat.attacker_side();
        let (from, to) = self.of_side(attacker, threat.attacker(), threat.victim());
        let Reach { points, first } = REACH[threat.attacker_kind()][from];
        debug_assert!(points >> to & 1 != 0, "{threat:?}");
        let pair = first + (points & ((1 << to) - 1)).count_ones();
        let other = (threat.victim_side() != attacker) as u32;
        let opposing = (attacker != self.perspective().index()) as u32;
        ((pair * 2 + other) * VICTIM_KINDS as u32 + threat.victim_kind() as u32) * 2 + opposing
    }
}

/// Writes the threat features of the position on `board` from `perspective`'s point of view into
/// `out` and returns how many there are.
pub fn threat_features(perspective: Side, board: &Board, out: &mut [u32; MAX_THREATS]) -> usize {
    let orientation = Orientation::new(perspective, board.general(perspective));
    let list = ThreatList::of(board);
    for (slot, &threat) in out.iter_mut().zip(list.as_slice()) {
        *slot = orientation.threat_index(threat);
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
    fn check_random_games(start: &Position, games: u64, seed: u64) -> usize {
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
                let landed = reveal.unwrap_or_else(|| board.moves_as(mv.from()).unwrap());
                let mut delta = ThreatDelta::NONE;
                delta.leave(&board, mv);
                // Another outcome before this one leaves no trace.
                if reveal.is_some() {
                    delta.land(&board, mv, PieceType::Chariot);
                }
                delta.land(&board, mv, landed);
                board.make_move(mv, reveal);
                if let Some(identity) = reveal {
                    pools[us.index()].remove(identity);
                }
                let after = ThreatList::of(&board);
                assert!(after.as_slice().len() <= MAX_THREATS);
                if delta.overflow {
                    continue;
                }
                assert_eq!(delta.shared().0.len() + delta.own().0.len(), delta.whole().0.len());
                assert_eq!([delta.shared().1, delta.own().1].concat(), delta.whole().1);
                let mut expected = sorted(before.as_slice());
                for t in delta.whole().0 {
                    let at = expected
                        .iter()
                        .position(|x| x == t)
                        .unwrap_or_else(|| panic!("{mv} removes {t:?}, which is not there"));
                    expected.remove(at);
                }
                expected.extend_from_slice(delta.whole().1);
                expected.sort_unstable();
                assert_eq!(expected, sorted(after.as_slice()), "after {mv} on\n{board}");
                moves_checked += 1;
            }
        }
        moves_checked
    }

    #[test]
    fn deltas_agree_with_threats_computed_afresh() {
        let checked = check_random_games(&Position::start(), 400, 0x1234_5678_9ABC_DEF0);
        assert!(checked > 50_000, "{checked}");
    }

    #[test]
    fn the_start_has_the_attacks_it_should() {
        let start = Position::start();
        let list = ThreatList::of(start.board());
        let mut by_role = [0; PieceType::COUNT];
        for t in list.as_slice() {
            by_role[start.board().moves_as(t.attacker()).expect("a piece").index()] += 1;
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
            let (mut a, mut b) = ([0u32; MAX_THREATS], [0u32; MAX_THREATS]);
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
