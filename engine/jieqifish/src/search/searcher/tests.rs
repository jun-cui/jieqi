use super::*;
use crate::search::Shared;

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
                let values: Vec<Score> =
                    outcomes.iter().map(|&(id, _)| self.child(mv, Some(id), depth, ply)).collect();
                if values.iter().all(|&v| is_win(v)) {
                    *values.iter().min().unwrap()
                } else if values.iter().all(|&v| is_loss(v)) {
                    *values.iter().max().unwrap()
                } else {
                    let p = |c: u32| f64::from(c) / f64::from(total);
                    from_ev(outcomes.iter().zip(&values).map(|(&(_, c), &v)| p(c) * ev(v)).sum())
                }
            } else {
                self.child(mv, None, depth, ply)
            };
            best = best.max(v);
        }
        best
    }

    fn child(&mut self, mv: Move, reveal: Option<PieceType>, depth: i32, ply: usize) -> Score {
        self.acc.push(self.pos.board(), self.pos.pools(), self.pos.limit(), mv, reveal, None);
        let undo = self.pos.make(mv, reveal, None);
        let v = -self.value(depth - 1, ply + 1);
        self.acc.pop();
        self.pos.unmake(undo);
        v
    }
}

#[test]
fn chance_nodes_agree_with_plain_expectimax() {
    let net = Arc::new(Network::randomized(5));
    let games = crate::search::bench::positions();
    let mut checked = 0;
    for (i, game) in games.iter().enumerate() {
        let pos = Pos::new(game.position());
        let darks = pos.board().dark().count();
        for depth in 1..=if darks > 20 { 2 } else { 3 } {
            let mut reference =
                Reference { pos: pos.clone(), acc: AccumulatorStack::new(), net: net.clone() };
            let expected = reference.value(depth, 0);
            let shared = Arc::new(Shared::new(1, 16));
            let mut searcher = Searcher::new(net.clone(), shared);
            searcher.set_exact(true);
            // The reference knows no repetition rules, so the search gets no history.
            searcher.set_root(game.position(), None, &[]);
            let limits = Limits { depth: Some(depth), ..Limits::default() };
            let it = searcher.think(limits, true, &mut |_, _, _| {}).expect("legal moves");
            if it.moves[0].score != expected {
                let mut moves = MoveList::new();
                pos.board().generate(Moves::All, &mut moves);
                for &mv in moves.iter() {
                    let mut r = Reference {
                        pos: pos.clone(),
                        acc: AccumulatorStack::new(),
                        net: net.clone(),
                    };
                    let v = if pos.board().is_dark(mv.from()) {
                        let pool = pos.pool(pos.turn());
                        let vals: Vec<(PieceType, Score)> = pool
                            .iter()
                            .map(|(id, _)| (id, r.child(mv, Some(id), depth, 0)))
                            .collect();
                        format!("{vals:?}")
                    } else {
                        format!("{}", r.child(mv, None, depth, 0))
                    };
                    let engine = it.moves.iter().find(|m| m.mv == mv).unwrap().score;
                    eprintln!("{mv} engine {engine} reference {v}");
                }
            }
            assert_eq!(
                it.moves[0].score,
                expected,
                "position {i} depth {depth}: {}",
                game.position()
            );
            checked += 1;
        }
    }
    assert!(checked > 20);
}

#[test]
fn finds_a_kill_and_reports_it_from_both_sides() {
    // Red to move kills with the Chariot on the back row.
    let position: jieqi_core::Position = "4g4/9/9/9/9/9/9/9/R8/R2G5 r - - 0 1".parse().unwrap();
    let shared = Arc::new(Shared::new(1, 16));
    let mut searcher = Searcher::new(Arc::new(Network::zero()), shared);
    searcher.set_root(&position, None, &[]);
    let limits = Limits { depth: Some(6), ..Limits::default() };
    let it = searcher.think(limits, true, &mut |_, _, _| {}).unwrap();
    assert!(is_win(it.moves[0].score), "{:?}", it.moves[0]);
    assert_eq!(kill_moves(it.moves[0].score), Some(2));
}

#[test]
fn never_plays_a_move_the_repetition_rules_forbid() {
    // Red has given jiang on every move; one more jiang on e5 would repeat the position a
    // third time with Red as the offender (rule 9.8).
    let start: jieqi_core::Position = "4g4/9/9/9/R8/9/9/9/9/3G5 r - - 0 1".parse().unwrap();
    let mut game = jieqi_core::Game::new(start, jieqi_core::Ruleset::JIEQI);
    for text in ["a5e5", "e9f9", "e5f5", "f9e9", "f5e5", "e9f9", "e5f5", "f9e9"] {
        game.play(text.parse().unwrap()).unwrap();
    }
    let forbidden = Move::parse("f5e5").unwrap();
    assert_eq!(game.forbidden_moves(), [(forbidden, jieqi_core::Reason::PerpetualJiang)]);
    let shared = Arc::new(Shared::new(1, 16));
    let mut searcher = Searcher::new(Arc::new(Network::zero()), shared);
    searcher.set_root(game.position(), None, game.stretch());
    let limits = Limits { depth: Some(4), ..Limits::default() };
    let it = searcher.think(limits, true, &mut |_, _, _| {}).unwrap();
    assert!(it.moves.iter().all(|root| root.mv != forbidden), "{:?}", it.moves[0]);
    assert_eq!(it.moves.len(), game.legal_moves().len());
    // Nor does self-play's search for a random good move offer it.
    let values = searcher.shallow_values(1_000_000).unwrap();
    assert!(values.iter().all(|&(mv, _)| mv != forbidden));
    assert_eq!(values.len(), game.legal_moves().len());
}

#[test]
fn plays_xiangqi_under_the_confined_modifier() {
    // The Xiangqi setup with every piece revealed, Advisors and Elephants as in Xiangqi.
    let xiangqi = "rheagaehr/9/1c5c1/s1s1s1s1s/9/9/S1S1S1S1S/1C5C1/9/RHEAGAEHR r - - 0 1";
    let start: jieqi_core::Position = xiangqi.parse().unwrap();
    let mut game = jieqi_core::Game::new(start, jieqi_core::Ruleset::CONFINED);
    let shared = Arc::new(Shared::new(1, 16));
    let mut searcher = Searcher::new(Arc::new(Network::randomized(5)), shared);
    for _ in 0..60 {
        if game.result().is_some() {
            break;
        }
        searcher.set_root(game.position(), None, game.stretch());
        let limits = Limits { nodes: Some(3000), ..Limits::default() };
        let it = searcher.think(limits, true, &mut |_, _, _| {}).unwrap();
        // Every root move is one the confined game allows, and none is missing.
        let legal = game.legal_moves();
        assert_eq!(it.moves.len(), legal.len());
        assert!(it.moves.iter().all(|root| legal.contains(&root.mv)));
        game.play(jieqi_core::MoveCode::decision(it.moves[0].mv)).unwrap();
    }
    assert!(game.moves().len() >= 20);
}

#[test]
fn the_shallow_search_gives_up_at_its_node_limit() {
    let shared = Arc::new(Shared::new(1, 16));
    let mut searcher = Searcher::new(Arc::new(Network::randomized(5)), shared);
    let start = jieqi_core::Position::start();
    searcher.set_root(&start, None, &[]);
    assert!(searcher.shallow_values(10).is_none());
    let values = searcher.shallow_values(1_000_000).unwrap();
    assert_eq!(values.len(), start.board().count_legal_moves() as usize);
}

#[test]
fn a_trapped_piece_is_one_whose_every_move_loses_material() {
    // Red's Chariot on a0, hemmed in by its own Horse and Elephant, can only go to a1 or b0, and
    // Black's Horse on c2 takes it on either.
    let trapped: jieqi_core::Position = "4g4/9/9/9/9/9/9/H1h6/9/R1E2G3 r - - 0 1".parse().unwrap();
    let a0 = Point::parse("a0").unwrap();
    let shared = Arc::new(Shared::new(1, 16));
    let mut searcher = Searcher::new(Arc::new(Network::zero()), shared);
    for (position, expected) in
        [(trapped, true), ("4g4/9/9/9/9/9/9/H8/9/R1E2G3 r - - 0 1".parse().unwrap(), false)]
    {
        searcher.set_root(&position, None, &[]);
        // What the legal moves of the whole side say.
        let mut moves = MoveList::new();
        position.board().generate(Moves::All, &mut moves);
        let every_move_loses = !moves.iter().any(|&mv| mv.from() == a0 && searcher.see(mv) >= 0);
        assert_eq!(every_move_loses, expected, "{position}");
        assert_eq!(searcher.trapped(a0), expected, "{position}");
    }
}
