//! How Pikafish's Jieqi branch writes positions, moves and scores.

use jieqi_core::{Disclosure, Move, MoveCode, Piece, PieceType, Pool, Position, Side};

/// UCI's `cp` to a unit of the logit of the expected score: the scale jqe and AB-JChess use.
const CP_SCALE: f64 = 430.0;

/// Pools are written in this order.
const POOL_ORDER: [PieceType; 6] = [
    PieceType::Chariot,
    PieceType::Advisor,
    PieceType::Cannon,
    PieceType::Soldier,
    PieceType::Horse,
    PieceType::Elephant,
];

/// The letter of a piece: K A B N R C P, or X for a dark one, in lower case for Black.
pub(super) fn letter(piece: Piece) -> char {
    let letter = match piece {
        Piece::Revealed(_, PieceType::General) => 'K',
        Piece::Revealed(_, PieceType::Elephant) => 'B',
        Piece::Revealed(_, PieceType::Horse) => 'N',
        Piece::Revealed(_, PieceType::Soldier) => 'P',
        // The standard's own letters.
        Piece::Revealed(_, other) => other.letter(),
        Piece::Dark(_) => 'X',
    };
    if piece.side() == Side::Red { letter } else { letter.to_ascii_lowercase() }
}

/// The piece with this letter.
fn piece(c: char) -> Result<Piece, String> {
    Side::ALL
        .into_iter()
        .flat_map(|side| {
            let revealed = PieceType::ALL.map(|piece_type| Piece::Revealed(side, piece_type));
            revealed.into_iter().chain([Piece::Dark(side)])
        })
        .find(|&piece| letter(piece) == c)
        .ok_or_else(|| format!("\"{c}\" is not a piece of the dialect"))
}

/// The side and the identity that a letter stands for where a dark piece's identity is told.
fn identity(c: char) -> Result<(Side, PieceType), String> {
    match piece(c)? {
        Piece::Revealed(side, identity) if identity != PieceType::General => Ok((side, identity)),
        _ => Err(format!("\"{c}\" is not the identity of a dark piece")),
    }
}

/// A position as a FEN: the board, the side to move, one field with the pools, Red's first, the
/// limit count and the round.
pub(super) fn fen(position: &Position) -> String {
    let rows = position.board().to_string();
    let rows: String = rows.chars().map(|c| Piece::from_letter(c).map_or(c, letter)).collect();
    let turn = if position.turn() == Side::Red { 'w' } else { 'b' };
    let mut pools = String::new();
    for side in Side::ALL {
        for identity in POOL_ORDER {
            let count = position.pool(side).count(identity);
            if count > 0 {
                pools += &format!("{}{count}", letter(Piece::Revealed(side, identity)));
            }
        }
    }
    if pools.is_empty() {
        pools.push('-');
    }
    format!("{rows} {turn} {pools} {} {}", position.limit_count(), position.round())
}

/// The position of a FEN. Lenient where engines and hosts differ (`r` for Red, pools in any order,
/// counters left out), but the result has to be a valid position.
pub(super) fn read_fen(fen: &str) -> Result<Position, String> {
    let mut fields = fen.split_whitespace().peekable();
    let (Some(rows), Some(turn)) = (fields.next(), fields.next()) else {
        return Err(format!("\"{fen}\" is not a FEN"));
    };
    let mut board = String::new();
    for c in rows.chars() {
        board.push(if c.is_ascii_digit() || c == '/' { c } else { piece(c)?.letter() });
    }
    let turn = match turn {
        "w" | "r" => 'r',
        "b" => 'b',
        other => return Err(format!("\"{other}\" is not a side to move")),
    };
    // Pikafish leaves the field of empty pools empty, "b  0 83", so that a counter comes next.
    let pools = fields.next_if(|field| !field.starts_with(|c: char| c.is_ascii_digit()));
    let [red, black] = read_pools(pools.unwrap_or("-"))?;
    let mut counter = || fields.next().and_then(|field| field.parse::<u64>().ok());
    let (limit_count, round) = (counter().unwrap_or(0), counter().unwrap_or(1).max(1));
    format!("{board} {turn} {red} {black} {limit_count} {round}")
        .parse()
        .map_err(|e| format!("{fen}: {e}"))
}

/// The pools of a FEN's field, as the standard writes them.
fn read_pools(field: &str) -> Result<[String; 2], String> {
    let bad = || format!("\"{field}\" is not a pool field");
    let mut pools = [Pool::EMPTY; 2];
    let mut rest = if field == "-" { "" } else { field };
    while let Some(c) = rest.chars().next() {
        rest = &rest[c.len_utf8()..];
        let (side, identity) = identity(c).map_err(|_| bad())?;
        let digits = rest.len() - rest.trim_start_matches(|c: char| c.is_ascii_digit()).len();
        let count: u32 = rest[..digits].parse().map_err(|_| bad())?;
        rest = &rest[digits..];
        let pool = &mut pools[side.index()];
        if pool.count(identity) + count.min(16) > u32::from(identity.owned()) {
            return Err(bad());
        }
        (0..count).for_each(|_| pool.add(identity));
    }
    Ok(Side::ALL.map(|side| {
        let pool = pools[side.index()];
        let field: String = pool
            .iter()
            .map(|(identity, count)| format!("{}{count}", Piece::Revealed(side, identity).letter()))
            .collect();
        if field.is_empty() { "-".into() } else { field }
    }))
}

/// The outcome code (spec 4) of a move played in `position`: four letters and digits, then the
/// identity of the moving piece if it was dark, then that of the captured piece if it was dark
/// and the holder of the game was told it. An `x` for one that was not told, which Pikafish's own
/// hosts write (`b2b9Cx`), says no more than leaving it out.
pub(super) fn read_move(token: &str, position: &Position) -> Result<MoveCode, String> {
    let bad = || format!("\"{token}\" is not a move of the dialect");
    let (points, letters) = token.split_at_checked(4).ok_or_else(bad)?;
    let mv = Move::parse(points).ok_or_else(bad)?;
    let mut letters = letters.chars().filter(|c| !matches!(c, 'x' | 'X'));
    let mut told = |of: Side, whose: &str| -> Result<Option<PieceType>, String> {
        let Some(c) = letters.next() else { return Ok(None) };
        let (side, identity) = identity(c).map_err(|e| format!("{token}: {e}"))?;
        if side != of {
            return Err(format!("{token}: the {whose} piece is {}'s", of.name()));
        }
        Ok(Some(identity))
    };
    let (board, side) = (position.board(), position.turn());
    let (mut reveal, mut disclosure) = (None, None);
    if board.is_dark(mv.from()) {
        reveal = told(side, "moving")?;
        if reveal.is_none() {
            return Err(format!("{token}: a dark piece moved, so its identity must follow"));
        }
    }
    if board.is_dark(mv.to()) {
        let identity = told(side.opponent(), "captured")?;
        disclosure = Some(identity.map_or(Disclosure::Unknown, Disclosure::Told));
    }
    if letters.next().is_some() {
        return Err(format!("{token}: more identities than dark pieces"));
    }
    Ok(MoveCode { mv, reveal, disclosure })
}

/// UCI's `cp` for an expected score: at most about ±3300.
pub(super) fn cp(ev: f64) -> i64 {
    let ev = ev.clamp(0.0005, 0.9995);
    (CP_SCALE * (ev / (1.0 - ev)).ln()).round() as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: &str = "xxxxkxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXKXXXX w \
        R2A2C2P5N2B2r2a2c2p5n2b2 0 1";

    #[test]
    fn positions_round_trip() {
        let start = Position::start();
        assert_eq!(fen(&start), START);
        for fen in [
            START,
            // As AB-JChess and jqe print it: Black's pools first, `r` for Red.
            &START.replace("w R2A2C2P5N2B2r2a2c2p5n2b2", "r r2a2c2p5n2b2R2A2C2P5N2B2"),
            START.strip_suffix(" 0 1").unwrap(),
        ] {
            assert_eq!(read_fen(fen).as_ref(), Ok(&start), "{fen}");
        }
        let bare: Position = "R3g4/R8/9/9/9/9/9/9/9/3G5 b - - 3 40".parse().unwrap();
        assert_eq!(fen(&bare), "R3k4/R8/9/9/9/9/9/9/9/3K5 b - 3 40");
        // Pikafish leaves the field of empty pools empty.
        for fen in [fen(&bare), fen(&bare).replace('-', ""), fen(&bare).replace("- ", "")] {
            assert_eq!(read_fen(&fen).as_ref(), Ok(&bare), "{fen}");
        }
    }

    #[test]
    fn other_positions_are_refused() {
        for (from, to) in [
            (START, ""),
            (START, "xxxxkxxxx/9"),
            (" w ", " x "),
            ("K", "Q"),
            ("K", "G"),
            ("R2A2", "R2"),
            ("R2A2", "R2A2A"),
            ("R2A2", "R2A3"),
            ("R2A2", "R4294967295A2"),
            ("R2A2", "R2A2K1"),
            ("R2A2", "R2A2X1"),
            ("R2A2", "R2A2炮1"),
        ] {
            let fen = START.replace(from, to);
            assert!(read_fen(&fen).is_err(), "{fen}");
        }
    }

    #[test]
    fn moves_tell_reveals_and_disclosures() {
        let start = Position::start();
        for (token, code) in [
            ("h2e2C", Some("h2e2=C")),
            ("h2e2Cx", Some("h2e2=C")),
            ("b2b9C", Some("b2b9=C:?")),
            ("b2b9Cx", Some("b2b9=C:?")),
            ("b2b9Cn", Some("b2b9=C:H")),
            ("e0e1", Some("e0e1")),
            // A dark piece's identity must follow, in the mover's case, and be one it can have.
            ("h2e2", None),
            ("h2e2c", None),
            ("h2e2K", None),
            // The victim's identity in its own case, and only where a dark piece was captured.
            ("b2b9CN", None),
            ("h2e2Cn", None),
            ("e0e1C", None),
            ("b2b9CnC", None),
            ("h2", None),
            ("z9z9", None),
            ("h2e炮", None),
        ] {
            let read = read_move(token, &start).ok().map(|code| code.to_string());
            assert_eq!(read.as_deref(), code, "{token}");
        }
    }

    #[test]
    fn scores_are_cp_of_the_logit() {
        assert_eq!(cp(0.5), 0);
        assert_eq!(cp(1.0 / (1.0 + (-1.0f64).exp())), 430);
        assert!(cp(1.0) > 3000 && cp(0.0) < -3000);
    }
}
