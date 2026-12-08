//! Repetition verdicts against the text of rule 9, applied move by move.

mod common;

use std::cmp::Ordering;
use std::collections::BTreeMap;

use common::{Random, Reference, on_own_side};
use jieqi_core::{
    Board, Game, Move, MoveKind, PieceType, Pool, Position, Reason, Ruleset, Side, Verdict,
};

/// The captures that `side` could make on a point with a piece other than the General and
/// Soldiers, legally or, when `ignore_safety`, under the movement rules alone: where they start
/// from.
fn captures(
    reference: &Reference,
    side: Side,
    target: (i32, i32),
    ignore_safety: bool,
) -> Vec<(i32, i32)> {
    reference
        .pieces()
        .filter(|(_, _, piece)| {
            let chases = !matches!(piece.moves_as, PieceType::General | PieceType::Soldier);
            piece.side == side && chases
        })
        .map(|(c, r, _)| (c, r))
        .filter(|&(c, r)| reference.moves_from(c, r).contains(&target))
        .filter(|&from| ignore_safety || reference.is_safe(from, target))
        .collect()
}

/// Rule 9.5: an attacker of one type is worth less than a victim of the other.
fn worth_less(attacker: PieceType, victim: PieceType) -> bool {
    use PieceType::{Advisor, Cannon, Chariot, Elephant, Horse};
    match victim {
        Chariot => matches!(attacker, Horse | Cannon | Advisor | Elephant),
        Horse | Cannon => matches!(attacker, Advisor | Elephant),
        _ => false,
    }
}

/// Rule 9.5: whether the capture from `from` threatens the piece on `target`.
fn threatens(after: &Reference, from: (i32, i32), target: (i32, i32)) -> bool {
    let capturer = after.at(from.0, from.1).unwrap();
    let victim = after.at(target.0, target.1).unwrap();
    let exchange = capturer.moves_as == victim.moves_as
        && after.moves_from(target.0, target.1).contains(&from)
        && after.is_safe(target, from);
    let captured = after.after(from, target);
    let protected =
        captured.pieces().filter(|(_, _, piece)| piece.side == victim.side).any(|(c, r, _)| {
            captured.moves_from(c, r).contains(&target) && captured.is_safe((c, r), target)
        });
    !exchange && (worth_less(capturer.moves_as, victim.moves_as) || !protected)
}

/// Rule 9.5.
fn is_chase(before: &Reference, after: &Reference, side: Side) -> bool {
    let opponent = side.opponent();
    let under_jiang = before.is_under_jiang(side);
    after.pieces().any(|(c, r, t)| {
        let can_be_chased = t.side == opponent
            && !t.dark
            && t.moves_as != PieceType::General
            && !(t.moves_as == PieceType::Soldier && on_own_side(opponent, r));
        can_be_chased
            && captures(before, side, (c, r), under_jiang).is_empty()
            && captures(after, side, (c, r), false)
                .into_iter()
                .any(|from| threatens(after, from, (c, r)))
    })
}

/// Rule 9.4.
fn kind(before: &Board, after: &Board) -> MoveKind {
    let (p0, p1) = (Reference::new(before), Reference::new(after));
    let side = before.turn();
    if p1.is_under_jiang(side.opponent()) {
        MoveKind::Jiang
    } else if is_chase(&p0, &p1, side) {
        MoveKind::Chase
    } else {
        MoveKind::Idle
    }
}

/// Rules 9.1 to 9.7, for the positions since the last irreversible move: the verdict if the
/// last one repeats.
fn verdict(stretch: &[Board]) -> Option<Verdict> {
    let last = stretch.last()?;
    let occurrences: Vec<usize> = (0..stretch.len()).filter(|&i| stretch[i] == *last).collect();
    if occurrences.len() < 3 {
        return None;
    }
    let mut level = [2; 2];
    for pair in stretch[occurrences[occurrences.len() - 3]..].windows(2) {
        let side = pair[0].turn().index();
        let seriousness = match kind(&pair[0], &pair[1]) {
            MoveKind::Jiang => 2,
            MoveKind::Chase => 1,
            MoveKind::Idle => 0,
        };
        level[side] = level[side].min(seriousness);
    }
    let offence = |level| if level == 2 { Reason::PerpetualJiang } else { Reason::PerpetualChase };
    Some(match level[0].cmp(&level[1]) {
        Ordering::Equal => Verdict::Draw,
        Ordering::Greater => Verdict::Offender(Side::Red, offence(level[0])),
        Ordering::Less => Verdict::Offender(Side::Black, offence(level[1])),
    })
}

/// Rule 9.8: the legal moves after which the position would repeat with the mover as the
/// offender.
fn forbidden(stretch: &[Board]) -> Vec<(Move, Reason)> {
    let board = stretch.last().unwrap();
    let mut forbidden = Vec::new();
    for &mv in &board.legal_moves() {
        if board.piece(mv.to()).is_some() {
            continue;
        }
        let mut after = board.clone();
        after.make_move(mv, None);
        let mut longer = stretch.to_vec();
        longer.push(after);
        if let Some(Verdict::Offender(side, offence)) = verdict(&longer)
            && side == board.turn()
        {
            forbidden.push((mv, offence));
        }
    }
    forbidden
}

#[test]
fn kinds_of_moves_agree_with_the_rules() {
    let mut random = Random(1);
    let mut counts = BTreeMap::new();
    for i in 0..6_000 {
        let Some(board) = random.scatter([4, 8, 15][i % 3]) else { continue };
        for &mv in &board.legal_moves() {
            let mut after = board.clone();
            after.make_move(mv, Some(random.pick(&PieceType::IDENTITIES)));
            let found = MoveKind::of(&board, &after);
            assert_eq!(found, kind(&board, &after), "{mv} in {board:?}");
            *counts.entry(format!("{found:?}")).or_insert(0) += 1;
        }
    }
    println!("{counts:?}");
    assert!(counts["Jiang"] > 1_000 && counts["Chase"] > 1_000, "{counts:?}");
}

/// Chooses a move that makes repetition likely: mostly back to where a piece came from, and
/// otherwise often a jiang or a chase.
fn choose(game: &Game, random: &mut Random, attack: usize) -> Move {
    let board = game.position().board();
    let moves = game.legal_moves();
    let idle = |mv: Move| !board.is_dark(mv.from()) && board.piece(mv.to()).is_none();
    let played = game.moves();
    if played.len() >= 2 && random.below(100) < 75 {
        let last = played[played.len() - 2].code.mv;
        let back = Move::new(last.to(), last.from());
        if moves.contains(&back) && idle(back) {
            return back;
        }
    }
    if random.below(100) < attack {
        let attacks: Vec<Move> = moves
            .iter()
            .copied()
            .filter(|&mv| {
                let mut after = board.clone();
                idle(mv) && {
                    after.make_move(mv, None);
                    MoveKind::of(board, &after) != MoveKind::Idle
                }
            })
            .collect();
        if !attacks.is_empty() {
            return random.pick(&attacks);
        }
    }
    random.pick(&moves)
}

#[test]
fn games_that_repeat_agree_with_the_rules() {
    let mut random = Random(2);
    let mut events: BTreeMap<String, u32> = BTreeMap::new();
    let mut games = 0;
    while games < 3_000 {
        let Some(board) = random.scatter(1 + games % 6) else { continue };
        if board.dark().any() || board.occupied().count() == 2 {
            continue;
        }
        let start = Position::new(board, [Pool::EMPTY; 2], 0, 1).unwrap();
        let mut game = Game::new(start, Ruleset::JIEQI);
        if game.result().is_some() {
            continue;
        }
        games += 1;
        // One side attacks more than the other, so that one alone is the offender.
        let attack = [random.below(100), random.below(100)];
        let mut stretch = vec![game.position().board().clone()];
        while game.result().is_none() && game.moves().len() < 150 {
            let mover = game.turn();
            let mv = choose(&game, &mut random, attack[mover.index()]);
            if game.play(mv.into()).unwrap().captured.is_some() {
                stretch.clear();
            }
            stretch.push(game.position().board().clone());
            let board = game.position().board();
            if !board.has_legal_move() {
                continue;
            }
            // A repetition without an offender is a draw; with one, the game goes on, and the
            // move that made it was not the offender's.
            let found = verdict(&stretch);
            let drawn = game.result().is_some_and(|result| result.reason() == Reason::Repetition);
            assert_eq!(drawn, found == Some(Verdict::Draw), "{:?}", game.position());
            if let Some(Verdict::Offender(side, offence)) = found {
                assert_ne!(side, mover, "{:?}", game.position());
                *events.entry(format!("{side:?} offends by {offence}")).or_default() += 1;
            }
            if drawn {
                continue;
            }
            // The moves that are forbidden, and a side left with nothing else loses.
            let mut expected = forbidden(&stretch);
            let legal = board.legal_moves().len();
            let cannot_change = !expected.is_empty() && expected.len() == legal;
            let mut found = match game.result() {
                Some(_) => expected.clone(),
                None => game.forbidden_moves(),
            };
            found.sort_by_key(|(mv, _)| mv.bits());
            expected.sort_by_key(|(mv, _)| mv.bits());
            assert_eq!(found, expected, "{:?}", game.position());
            for (_, offence) in &expected {
                *events.entry(format!("forbidden {offence}")).or_default() += 1;
            }
            let lost = game.result().filter(|result| result.outcome().winner().is_some());
            let by_rule_9_9 = lost.is_some_and(|result| {
                matches!(result.reason(), Reason::PerpetualJiang | Reason::PerpetualChase)
            });
            assert_eq!(by_rule_9_9, cannot_change, "{:?}", game.position());
        }
        let result = game.result().map_or("unfinished".to_string(), |result| result.to_string());
        *events.entry(result).or_default() += 1;
    }
    println!("{events:?}");
    for offence in ["perpetual-jiang", "perpetual-chase"] {
        assert!(events[&format!("forbidden {offence}")] > 10, "{events:?}");
        for side in ["Red", "Black"] {
            assert!(events[&format!("{side} offends by {offence}")] > 10, "{events:?}");
        }
    }
    assert!(events["draw repetition"] > 10, "{events:?}");
}
