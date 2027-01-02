use jieqi_core::{MoveList, Moves, PieceType, Reason, Ruleset, Side};
use jieqi_engine_kit::search::Clock;

use super::*;
use crate::search::{Shared, bench};

/// A search thread by itself with a small table.
fn searcher(net: Network) -> Searcher {
    Searcher::new(Arc::new(net), Arc::new(Shared::new(1, 1)))
}

/// A game that begins at this position.
fn game(jps: &str) -> Game {
    Game::new(jps.parse().unwrap(), Ruleset::JIEQI)
}

/// What the search finds at this depth.
fn found(searcher: &mut Searcher, depth: i32) -> Iteration {
    let limits = Limits { depth: Some(depth), ..Limits::default() };
    searcher.think(&limits, None).expect("legal moves")
}

/// Plain expectimax to a fixed depth, the static evaluation at the leaves.
struct Reference {
    pos: Pos,
    acc: AccumulatorStack,
    net: Arc<Network>,
}

impl Reference {
    fn value(&mut self, depth: i32, ply: usize) -> Score {
        if !self.pos.board().has_legal_move() {
            return mated_in(ply);
        }
        if self.pos.limit() >= MOVE_LIMIT || self.pos.piece_count() == 2 {
            return DRAW;
        }
        if depth == 0 {
            return output_to_score(self.acc.evaluate(&self.net, &self.pos));
        }
        let mut moves = MoveList::new();
        self.pos.board().generate(Moves::All, &mut moves);
        let mut best = -INFINITE;
        for &mv in moves.iter() {
            let v = if self.pos.board().is_dark(mv.from()) {
                let pool = self.pos.pool(self.pos.turn());
                let total = pool.size();
                let mut outcomes: Vec<(PieceType, u32)> = pool.iter().collect();
                outcomes.sort_by_key(|&(_, count)| std::cmp::Reverse(count));
                let values: Vec<Score> = outcomes
                    .iter()
                    .map(|&(identity, _)| self.child(MoveCode::revealing(mv, identity), depth, ply))
                    .collect();
                if values.iter().all(|&v| is_win(v)) {
                    *values.iter().min().unwrap()
                } else if values.iter().all(|&v| is_loss(v)) {
                    *values.iter().max().unwrap()
                } else {
                    let p = |c: u32| f64::from(c) / f64::from(total);
                    from_ev(outcomes.iter().zip(&values).map(|(&(_, c), &v)| p(c) * ev(v)).sum())
                }
            } else {
                self.child(MoveCode::decision(mv), depth, ply)
            };
            best = best.max(v);
        }
        best
    }

    fn child(&mut self, code: MoveCode, depth: i32, ply: usize) -> Score {
        self.acc.push(&self.pos, code);
        let undo = self.pos.make(code);
        let v = -self.value(depth - 1, ply + 1);
        self.acc.pop();
        self.pos.unmake(undo);
        v
    }
}

#[test]
fn chance_nodes_agree_with_plain_expectimax() {
    let net = Arc::new(Network::randomized(5));
    let mut searcher = Searcher::new(net.clone(), Arc::new(Shared::new(1, 16)));
    searcher.exact = true;
    let mut checked = 0;
    for game in bench::positions() {
        let pos = Pos::new(game.position());
        let mut reference =
            Reference { pos: pos.clone(), acc: AccumulatorStack::new(), net: net.clone() };
        for depth in 1..=if pos.board().dark().count() > 20 { 2 } else { 3 } {
            // The reference knows no repetition rules, so the search gets no history.
            searcher.shared.tt.clear();
            searcher.set_root_position(pos.clone());
            let best = &found(&mut searcher, depth).moves[0];
            let (value, expected) = (best.score, reference.value(depth, 0));
            assert_eq!(value, expected, "{} at depth {depth} of {}", best.mv, game.position());
            checked += 1;
        }
    }
    assert!(checked > 20);
}

#[test]
fn finds_a_kill_and_reports_it_from_both_sides() {
    // Red to move kills with the Chariot on the back row.
    let mut searcher = searcher(Network::zero());
    searcher.set_root(&game("4g4/9/9/9/9/9/9/9/R8/R2G5 r - - 0 1"));
    let best = &found(&mut searcher, 6).moves[0];
    assert_eq!(kill_moves(best.score), Some(2), "{best:?}");
    searcher.set_root(&game("4g4/R8/9/9/9/9/9/9/9/R2G5 b - - 0 1"));
    let best = &found(&mut searcher, 6).moves[0];
    assert_eq!(kill_moves(best.score), Some(-1), "{best:?}");
}

#[test]
fn never_plays_a_move_the_repetition_rules_forbid() {
    // Red has given jiang on every move; one more jiang on e5 would repeat the position a
    // third time with Red as the offender (rule 9.8).
    let mut game = game("4g4/9/9/9/R8/9/9/9/9/3G5 r - - 0 1");
    for text in ["a5e5", "e9f9", "e5f5", "f9e9", "f5e5", "e9f9", "e5f5", "f9e9"] {
        game.play(text.parse().unwrap()).unwrap();
    }
    let forbidden = Move::parse("f5e5").unwrap();
    assert_eq!(game.forbidden_moves(), [(forbidden, Reason::PerpetualJiang)]);
    let mut searcher = searcher(Network::zero());
    searcher.set_root(&game);
    let moves = found(&mut searcher, 4).moves;
    assert!(moves.iter().all(|root| root.mv != forbidden), "{:?}", moves[0]);
    assert_eq!(moves.len(), game.legal_moves().len());
    // Nor does self-play's search for a random good move offer it.
    let values = searcher.shallow_values(1_000_000).unwrap();
    assert!(values.iter().all(|&(mv, _)| mv != forbidden));
    assert_eq!(values.len(), game.legal_moves().len());
}

#[test]
fn chooses_among_the_moves_it_is_given() {
    let mut searcher = searcher(Network::randomized(5));
    searcher.set_root(&Game::new(Position::start(), Ruleset::JIEQI));
    let only = ["a3a4", "b0c2"].map(|mv| Move::parse(mv).unwrap());
    let limits = Limits { depth: Some(3), only: only.into(), ..Limits::default() };
    let moves = searcher.think(&limits, None).unwrap().moves;
    assert!(moves.len() == 2 && only.iter().all(|&mv| moves.iter().any(|root| root.mv == mv)));
    // None of them is legal here.
    let only = vec![Move::parse("a3a5").unwrap()];
    assert!(searcher.think(&Limits { only, ..limits }, None).is_none());
}

#[test]
fn the_shallow_search_gives_up_at_its_node_limit() {
    let start = Position::start();
    let mut searcher = searcher(Network::randomized(5));
    searcher.set_root(&Game::new(start.clone(), Ruleset::JIEQI));
    assert!(searcher.shallow_values(10).is_none());
    // Wherever the limit falls, it stops this search alone and not the next.
    for nodes in 1..2 * CHECK_EVERY {
        searcher.shallow_values(nodes);
        assert!(!searcher.shared.stop.load(Relaxed), "{nodes}");
    }
    let values = searcher.shallow_values(1_000_000).unwrap();
    assert_eq!(values.len(), start.board().count_legal_moves() as usize);
}

#[test]
fn a_clock_spends_its_time_where_it_is_worth_most() {
    let mut searcher = searcher(Network::zero());
    let clock = Clock { left_ms: [60_000; 2], inc_ms: [1_000; 2], moves_to_go: None };
    let even = Limits::default().with_clock(clock, Side::Red, 0);
    let fixed = Limits::default().with_move_time(100, 30);
    // With 30 dark pieces, 10 and none.
    let positions = [
        "xxxxgxxxx/9/1x5x1/x1x1x1x1x/9/9/X1X1X1X1X/1X5X1/9/XXXXGXXXX r A2E2H2R2C2S5 a2e2h2r2c2s5 0 1",
        "xxxxgx3/9/9/9/4s4/9/9/9/9/XXXXGX3 r A2E2H1 a2e2h1 0 1",
        "4g4/9/9/9/9/9/9/9/R8/R2G5 r - - 0 1",
    ];
    let soft = positions.map(|position| {
        searcher.set_root(&game(position));
        assert_eq!(searcher.timed(&fixed).soft_ms, fixed.hard_ms, "all of a fixed time");
        let timed = searcher.timed(&even);
        assert!(timed.hard_ms < Some(60_000) && timed.soft_ms <= timed.hard_ms);
        timed.soft_ms.unwrap()
    });
    assert!(soft[0] < even.soft_ms.unwrap() && soft[0] < soft[1] && soft[0] < soft[2], "{soft:?}");
    // Without a time there is none to divide.
    let timed = searcher.timed(&Limits { nodes: Some(1000), ..Limits::default() });
    assert_eq!((timed.soft_ms, timed.hard_ms), (None, None));
}
