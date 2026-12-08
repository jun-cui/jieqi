//! Games: what each view may know, and how games end.

mod common;

use common::Random;
use jieqi_core::{
    Board, Disclosure, Game, GameResult, Jps, Layout, Move, MoveCode, MoveError, Outcome,
    PlayError, Point, Position, Reason, Ruleset, Side, View, rule_result,
};

fn code(text: &str) -> MoveCode {
    text.parse().unwrap_or_else(|error| panic!("{text}: {error}"))
}

fn game(jps: &str) -> Game {
    let jps: Jps = jps.parse().unwrap_or_else(|error| panic!("{jps}: {error}"));
    match jps.layout {
        Some(layout) => Game::with_layout(jps.position, layout, Ruleset::JIEQI).unwrap(),
        None => Game::new(jps.position, Ruleset::JIEQI),
    }
}

fn play(game: &mut Game, codes: &str) {
    for text in codes.split_whitespace() {
        game.play(code(text)).unwrap_or_else(|error| panic!("{text}: {error}"));
    }
}

fn result(outcome: Outcome, reason: Reason) -> Option<GameResult> {
    GameResult::new(outcome, reason)
}

const DEMO: &str = "scsascassheerhrSESHASSSRCAECRH";

fn demo_game() -> Game {
    let layout = Layout::parse(DEMO, &Board::start()).unwrap();
    Game::with_layout(Position::start(), layout, Ruleset::JIEQI).unwrap()
}

#[test]
fn the_layout_supplies_outcomes() {
    let mut game = demo_game();
    let played = *game.play(code("h2h9")).unwrap();
    assert_eq!(played.code, code("h2h9=S:A"));
    assert_eq!((played.side, played.jiang), (Side::Red, false));
    // Outcomes may be given, if they are the right ones.
    assert_eq!(game.play(code("b7b0=R")).err(), Some(PlayError::AgainstLayout));
    assert_eq!(game.play(code("b7b0:S")).err(), Some(PlayError::AgainstLayout));
    assert_eq!(game.play(code("e9e8:S")).err(), Some(PlayError::AgainstLayout));
    assert_eq!(game.play(code("b7b0=S:?")).unwrap().code, code("b7b0=S:R"));
    let illegal = PlayError::Move(MoveError::Illegal(Move::parse("e0e2").unwrap()));
    assert_eq!(game.play(code("e0e2")).err(), Some(illegal));
    assert_eq!(game.moves().len(), 2);
}

#[test]
fn a_captured_dark_piece_is_disclosed_to_the_capturer_alone() {
    let mut game = demo_game();
    play(&mut game, "h2h9 b7b0");
    let codes = |view| game.codes_for(view).map(|c| c.to_string()).collect::<Vec<_>>();
    assert_eq!(codes(View::Arbiter), ["h2h9=S:A", "b7b0=S:R"]);
    assert_eq!(codes(View::Red), ["h2h9=S:A", "b7b0=S:?"]);
    assert_eq!(codes(View::Black), ["h2h9=S:?", "b7b0=S:R"]);
    assert_eq!(codes(View::Public), ["h2h9=S:?", "b7b0=S:?"]);

    let pools = |view| {
        let fields = game.position_for(view).to_string();
        fields.split(' ').skip(2).take(2).map(str::to_string).collect::<Vec<_>>()
    };
    assert_eq!(pools(View::Arbiter), ["A2E2H2R1C2S4", "a1e2h2r2c2s4"]);
    assert_eq!(pools(View::Red), ["A2E2H2R2C2S4", "a1e2h2r2c2s4"]);
    assert_eq!(pools(View::Black), ["A2E2H2R1C2S4", "a2e2h2r2c2s4"]);
    assert_eq!(pools(View::Public), ["A2E2H2R2C2S4", "a2e2h2r2c2s4"]);
}

#[test]
fn under_open_capture_everyone_is_told() {
    let layout = Layout::parse(DEMO, &Board::start()).unwrap();
    let mut game = Game::with_layout(Position::start(), layout, Ruleset::OPEN_CAPTURE).unwrap();
    play(&mut game, "h2h9 b7b0");
    for view in View::ALL {
        assert_eq!(game.moves()[1].code_for(view, game.rules()), code("b7b0=S:R"));
        assert_eq!(game.position_for(view), *game.position());
    }
    let mut game = Game::new(Position::start(), Ruleset::OPEN_CAPTURE);
    assert_eq!(game.play(code("h2h9=S:?")).err(), Some(PlayError::OpenCapture));
    play(&mut game, "h2h9=S:A");
}

#[test]
fn nothing_shown_to_a_view_depends_on_what_it_is_not_told() {
    let mut random = Random(1);
    for _ in 0..100 {
        // Exchange the identities of two dark pieces of one side, and play the same game up to
        // the point where either is revealed or captured.
        let layout = random.layout();
        let letters: Vec<char> = layout.letters(&Board::start()).chars().collect();
        let side = random.below(2) * 15;
        let (a, b) = (side + random.below(15), side + random.below(15));
        let mut other = letters.clone();
        other.swap(a, b);
        let other = Layout::parse(&String::from_iter(other), &Board::start()).unwrap();
        let dark = Point::board_order().filter(|&point| Board::start().is_dark(point));
        let dark: Vec<Point> = dark.collect();
        let start = |layout| Game::with_layout(Position::start(), layout, Ruleset::JIEQI).unwrap();
        let (mut first, mut second) = (start(layout), start(other));
        for _ in 0..60 {
            let moves = first.legal_moves();
            if moves.is_empty() {
                break;
            }
            let mv = moves[random.below(moves.len())];
            if [dark[a], dark[b]].iter().any(|&point| point == mv.from() || point == mv.to()) {
                break;
            }
            first.play(mv.into()).unwrap();
            second.play(mv.into()).unwrap();
        }
        for view in [View::Red, View::Black, View::Public] {
            assert!(first.codes_for(view).eq(second.codes_for(view)));
            assert_eq!(first.position_for(view), second.position_for(view));
        }
        assert_eq!(first.result(), second.result());
    }
}

#[test]
fn every_view_replays_to_what_the_arbiter_says_it_knows() {
    let mut random = Random(2);
    for _ in 0..40 {
        let mut arbiter =
            Game::with_layout(Position::start(), random.layout(), Ruleset::JIEQI).unwrap();
        let mut held = View::ALL.map(|_| Game::new(Position::start(), Ruleset::JIEQI));
        for _ in 0..200 {
            let moves = arbiter.legal_moves();
            if moves.is_empty() {
                break;
            }
            let played = *arbiter.play(moves[random.below(moves.len())].into()).unwrap();
            for (game, view) in held.iter_mut().zip(View::ALL) {
                game.play(played.code_for(view, arbiter.rules())).unwrap();
                let known = arbiter.position_for(view);
                assert_eq!(*game.position(), known);
                assert_eq!(game.result(), arbiter.result());
                assert_eq!(known.to_string().parse().as_ref(), Ok(&known));
            }
            // The arbiter knows every identity, so its pools are those of the layout.
            let layout = arbiter.layout().unwrap();
            assert_eq!(layout.validate(arbiter.position()), Ok(()));
            // Nobody else's pools hold less than the arbiter's.
            let [_, red, black, public] = View::ALL.map(|view| arbiter.position_for(view));
            for side in Side::ALL {
                assert_eq!(arbiter.position().unknown_captured(side), 0);
                assert!(public.unknown_captured(side) >= red.unknown_captured(side));
                assert!(public.unknown_captured(side) >= black.unknown_captured(side));
            }
            assert_eq!(red.unknown_captured(Side::Black), 0);
            assert_eq!(black.unknown_captured(Side::Red), 0);
        }
    }
}

#[test]
fn a_side_without_a_legal_move_loses() {
    let mut kill = game("3g5/9/9/9/r8/9/9/9/1r7/4G4 b - - 0 1");
    assert_eq!(kill.result(), None);
    play(&mut kill, "a5a0");
    assert_eq!(kill.result(), result(Outcome::BlackWin, Reason::Kill));
    assert!(kill.legal_moves().is_empty() && kill.moves()[0].jiang);
    assert_eq!(kill.play(code("e0e1")).err(), Some(PlayError::Over));

    let trap = game("4g4/R8/9/9/9/9/9/9/5R3/3G5 b - - 0 1");
    assert_eq!(trap.result(), result(Outcome::RedWin, Reason::Trap));
}

#[test]
fn the_offender_has_to_change_its_move() {
    // The vectors of the standard, and their mirror images with Black as the offender: after
    // these moves, playing the last one again would repeat the position a third time.
    for (jps, codes, again, offence) in [
        (
            "4g4/9/9/9/R8/9/9/9/9/3G5 r - - 0 1",
            "a5e5 e9f9 e5f5 f9e9 f5e5 e9f9 e5f5 f9e9",
            "f5e5",
            Reason::PerpetualJiang,
        ),
        (
            "3g5/9/9/9/9/r8/9/9/9/4G4 b - - 0 1",
            "a4e4 e0f0 e4f4 f0e0 f4e4 e0f0 e4f4 f0e0",
            "f4e4",
            Reason::PerpetualJiang,
        ),
        (
            "5g3/9/9/1h7/9/4R4/9/9/9/4G4 r - - 0 1",
            "e4e6 b6c4 e6e4 c4b6 e4e6 b6c4 e6e4 c4b6",
            "e4e6",
            Reason::PerpetualChase,
        ),
        (
            "4g4/9/9/9/4r4/9/1H7/9/9/5G3 b - - 0 1",
            "e5e3 b3c5 e3e5 c5b3 e5e3 b3c5 e3e5 c5b3",
            "e5e3",
            Reason::PerpetualChase,
        ),
    ] {
        let mut game = game(jps);
        play(&mut game, codes);
        assert_eq!(game.result(), None, "{jps}");
        let mv = Move::parse(again).unwrap();
        assert_eq!(game.forbidden_moves(), [(mv, offence)], "{jps}");
        assert!(!game.legal_moves().contains(&mv), "{jps}");
        assert_eq!(game.play(code(again)).err(), Some(PlayError::Forbidden(offence)), "{jps}");
        assert_eq!(game.moves().len(), 8);
    }
    // Without an offender, the repetition is a draw.
    let mut idle = game("5g3/9/9/9/9/9/S8/9/9/3G5 r - - 0 1");
    play(&mut idle, "d0d1 f9f8 d1d0 f8f9 d0d1 f9f8 d1d0");
    assert_eq!(idle.result(), None);
    play(&mut idle, "f8f9");
    assert_eq!(idle.result(), result(Outcome::Draw, Reason::Repetition));
}

#[test]
fn a_side_that_cannot_change_its_move_loses() {
    // The Red Cannon is pinned on row 0 and has no move but a jiang (rule 9.9).
    let mut game = game("5g3/9/9/4s4/5h3/9/9/9/2s6/3GC1r2 r - - 0 1");
    play(&mut game, "e0f0 f9e9 f0e0 e9f9 e0f0 f9e9 f0e0");
    assert_eq!(game.result(), None);
    play(&mut game, "e9f9");
    assert_eq!(game.result(), result(Outcome::BlackWin, Reason::PerpetualJiang));
}

#[test]
fn the_span_is_judged_from_the_first_occurrence() {
    // Between the second and the third occurrence, Red gives jiang with every move. Between the
    // first and the second it makes an idle one, so it does not lose.
    let mut game = game("4g4/9/9/9/R8/9/9/9/9/3G5 r - - 0 1");
    play(&mut game, "a5e5 e9f9 e5a5 f9e9 a5e5 e9f9 e5f5 f9e9");
    assert_eq!(game.result(), None);
    play(&mut game, "f5e5");
    assert_eq!(game.result(), result(Outcome::Draw, Reason::Repetition));
}

#[test]
fn jiangs_and_chases_together_are_a_perpetual_chase() {
    // The Chariot gives jiang on row 9 and attacks the Advisor on row 7, in turn (一将一捉).
    let mut game = game("4g4/9/5R1a1/9/9/9/9/9/9/5G3 r - - 0 1");
    play(&mut game, "f7f9 e9e8 f9f7 e8e9 f7f9 e9e8 f9f7 e8e9");
    let jiang: Vec<bool> = game.moves().iter().step_by(2).map(|played| played.jiang).collect();
    assert_eq!(jiang, [true, false, true, false]);
    assert_eq!(game.result(), None);
    let again = Move::parse("f7f9").unwrap();
    assert_eq!(game.forbidden_moves(), [(again, Reason::PerpetualChase)]);
}

#[test]
fn perpetual_jiang_is_the_offence_against_escapes_that_free_a_capture() {
    // Under jiang, the Red Cannon may not take the Horse on a6; each escape lets it again, which
    // makes no chase, so Black gives perpetual jiang alone.
    let mut game = game("5g3/9/9/h8/4r4/9/S8/9/3G5/C8 b - - 0 1");
    play(&mut game, "e5d5 d1e1 d5e5 e1d1 e5d5 d1e1 d5e5 e1d1");
    assert_eq!(game.result(), None);
    let again = Move::parse("e5d5").unwrap();
    assert_eq!(game.forbidden_moves(), [(again, Reason::PerpetualJiang)]);
}

#[test]
fn the_move_limit_and_bare_generals_draw() {
    let mut limit = game("5g3/9/9/9/9/9/S8/9/9/3G5 r - - 119 60");
    play(&mut limit, "d0d1");
    assert_eq!(limit.result(), result(Outcome::Draw, Reason::MoveLimit));
    // A capture starts the count again; a reveal does not.
    let mut capture = game("5g3/9/9/9/9/s8/S8/9/9/3G5 r - - 119 60");
    play(&mut capture, "a3a4");
    assert_eq!((capture.result(), capture.position().limit_count()), (None, 0));
    let mut reveal = game("x3g4/9/9/9/9/9/S8/9/9/3G5 b - r1 119 60");
    play(&mut reveal, "a9a8=R");
    assert_eq!(reveal.result(), result(Outcome::Draw, Reason::MoveLimit));
    let mut bare = game("5g3/9/9/9/9/9/9/9/3s5/3G5 r - - 0 1");
    play(&mut bare, "d0d1");
    assert_eq!(bare.result(), result(Outcome::Draw, Reason::BareGenerals));
    // The order of rule 8.9: with both, the limit comes first.
    let both = game("5g3/9/9/9/9/9/9/9/9/3G5 r - - 120 60");
    assert_eq!(both.result(), result(Outcome::Draw, Reason::MoveLimit));
}

#[test]
fn a_game_can_end_off_the_board() {
    let mut game = demo_game();
    let kill = result(Outcome::RedWin, Reason::Kill).unwrap();
    assert_eq!(game.end(kill), Err(PlayError::NotOver));
    let time = result(Outcome::BlackWin, Reason::Time).unwrap();
    assert_eq!(game.end(time), Ok(()));
    assert_eq!(game.result(), Some(time));
    let agreement = result(Outcome::Draw, Reason::Agreement).unwrap();
    assert_eq!(game.end(agreement), Err(PlayError::Over));
    assert!(game.legal_moves().is_empty());
}

#[test]
fn a_search_can_go_on_from_a_game() {
    let mut game = game("5g3/9/9/9/9/9/S8/9/9/3G5 r - - 0 1");
    play(&mut game, "d0d1 f9f8 d1d0 f8f9 d0d1");
    let mut position = game.position().clone();
    let mut stretch = game.stretch().to_vec();
    for text in ["f9f8", "d1d0", "f8f9"] {
        assert_eq!(rule_result(&position, &stretch), None);
        let undo = position.make_move(code(text).mv, None, None);
        stretch.push(undo.board());
    }
    let draw = result(Outcome::Draw, Reason::Repetition);
    assert_eq!(rule_result(&position, &stretch), draw);
}

#[test]
fn disclosures_are_told_or_unknown() {
    let mut game = Game::new(Position::start(), Ruleset::JIEQI);
    play(&mut game, "h2e2=C b7b0=C:?");
    assert_eq!(game.moves()[1].code.disclosure, Some(Disclosure::Unknown));
    assert_eq!(game.position().unknown_captured(Side::Red), 1);
    let mut told = Game::new(Position::start(), Ruleset::JIEQI);
    play(&mut told, "h2e2=C b7b0=C:H");
    assert_eq!(told.position().unknown_captured(Side::Red), 0);
    // A view that is not told holds the same position as one that never was.
    assert_eq!(told.position_for(View::Red), *game.position());
}
