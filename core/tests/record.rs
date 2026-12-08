//! Game records: what they hold, and what is rejected.

mod common;

use common::Random;
use jieqi_core::*;
use serde_json::{Value, json};

/// A game with a sealed shuffle, in which each side captures a dark piece.
fn sample() -> (Game, SealedShuffle) {
    let start = Position::start();
    let shuffle = SealedShuffle::seeded(&start, "record-test", Salt::new([0xa5; 32])).unwrap();
    let mut game = Game::with_layout(start, shuffle.layout().clone(), Ruleset::JIEQI).unwrap();
    for decision in ["b2b9", "h7h0", "a3a4", "a6a5"] {
        game.play(decision.parse().unwrap()).unwrap();
    }
    (game, shuffle)
}

fn sample_record(view: View) -> Record {
    let (game, shuffle) = sample();
    Record::new(&game, view).with_shuffle(&shuffle)
}

/// The error in a record after changing its JSON.
fn error(view: View, change: impl FnOnce(&mut Value)) -> RecordError {
    let mut json = serde_json::to_value(sample_record(view)).unwrap();
    change(&mut json);
    let replayed = json.to_string().parse::<Record>().and_then(|record| record.replay());
    replayed.err().unwrap_or_else(|| panic!("accepted: {json:#}"))
}

fn annotation(view: View, annotation: Value) -> Result<Game, RecordError> {
    let mut json = serde_json::to_value(sample_record(view)).unwrap();
    json["annotations"] = json!([annotation]);
    json.to_string().parse::<Record>().and_then(|record| record.replay())
}

#[test]
fn every_view_has_a_record_that_replays() {
    let (game, _) = sample();
    let arbiter = sample_record(View::Arbiter);
    for view in View::ALL {
        let record = sample_record(view);
        assert_eq!(arbiter.redacted(view).as_ref(), Some(&record));
        let replayed = record.replay().unwrap_or_else(|error| panic!("{view}: {error}"));
        assert_eq!(*replayed.position(), game.position_for(view));
        assert_eq!(record.to_jgr().parse::<Record>().unwrap(), record);
        assert_eq!(record.to_jgrl().parse::<Record>().unwrap(), record);
        assert_eq!(record.to_jgrl().matches('\n').count(), 1);
        let shuffle = record.shuffle.unwrap();
        assert_eq!(shuffle.layout.is_some(), view == View::Arbiter);
        assert_eq!(shuffle.salt.is_some(), view == View::Arbiter);
        assert_eq!(shuffle.seed.is_some(), view == View::Arbiter);
    }
}

#[test]
fn disclosures_are_for_those_who_were_told() {
    let disclosures = |view| {
        let moves = sample_record(view).moves;
        moves
            .iter()
            .filter_map(|code| code.disclosure)
            .map(|d| d != Disclosure::Unknown)
            .collect::<Vec<_>>()
    };
    assert_eq!(disclosures(View::Arbiter), [true, true]);
    assert_eq!(disclosures(View::Red), [true, false]);
    assert_eq!(disclosures(View::Black), [false, true]);
    assert_eq!(disclosures(View::Public), [false, false]);
    assert_eq!(sample_record(View::Red).redacted(View::Black), None);
    assert_eq!(sample_record(View::Public).redacted(View::Red), None);
}

#[test]
fn moves_have_to_fit_the_game_the_layout_and_the_view() {
    use RecordError as E;
    assert!(matches!(error(View::Arbiter, |r| r["moves"][0] = json!("b2b9")), E::Outcome(1)));
    assert!(matches!(error(View::Public, |r| r["moves"][0] = json!("b2b9")), E::Move(1, _)));
    assert!(matches!(error(View::Arbiter, |r| r["moves"][2] = json!("e0e2")), E::Move(3, _)));
    let leaked = sample_record(View::Arbiter).moves[0].to_string();
    assert!(matches!(error(View::Public, |r| r["moves"][0] = json!(leaked)), E::Disclosure(1)));
    assert!(matches!(error(View::Black, |r| r["moves"][0] = json!(leaked)), E::Disclosure(1)));
    let withheld = sample_record(View::Public).moves[0].to_string();
    assert!(matches!(error(View::Red, |r| r["moves"][0] = json!(withheld)), E::Disclosure(1)));
    assert!(matches!(error(View::Arbiter, |r| r["moves"][0] = json!(withheld)), E::Disclosure(1)));
    let first = sample_record(View::Arbiter).moves[0];
    let other = if first.reveal == Some(PieceType::Soldier) { 'C' } else { 'S' };
    let wrong = MoveCode { reveal: PieceType::from_letter(other), ..first }.to_string();
    assert!(matches!(error(View::Arbiter, |r| r["moves"][0] = json!(wrong)), E::Move(1, _)));
    assert!(matches!(error(View::Red, |r| r["moves"][0] = json!("b2b9=K")), E::Json(_)));
}

#[test]
fn the_shuffle_has_to_hold_up() {
    use RecordError as E;
    let shuffle =
        |name: &'static str, value: Value| error(View::Arbiter, |r| r["shuffle"][name] = value);
    assert!(matches!(shuffle("salt", json!("ff".repeat(32))), E::Commitment));
    assert!(matches!(shuffle("salt", json!("FF".repeat(32))), E::Hex));
    assert!(matches!(shuffle("commitment", json!("sha256:")), E::Hex));
    assert!(matches!(shuffle("seed", json!("another")), E::Seed));
    assert!(matches!(shuffle("seed", json!("")), E::Seed));
    assert!(matches!(shuffle("layout", json!("")), E::NoLayout));
    assert!(matches!(shuffle("layout", json!("s")), E::Layout(_)));
    assert!(matches!(shuffle("extra", json!("s")), E::Json(_)));
    let soldiers = "s".repeat(15) + &"S".repeat(15);
    assert!(matches!(shuffle("layout", json!(soldiers)), E::Layout(_)));
    let without = |r: &mut Value| drop(r.as_object_mut().unwrap().shift_remove("shuffle"));
    assert!(matches!(error(View::Arbiter, without), E::NoLayout));
    let secrets = serde_json::to_value(sample_record(View::Arbiter).shuffle).unwrap();
    for name in ["layout", "salt", "seed"] {
        let secret = secrets[name].clone();
        assert!(matches!(error(View::Red, |r| r["shuffle"][name] = secret), E::Secret));
    }
}

#[test]
fn the_shape_has_to_be_that_of_a_record() {
    for (name, value) in [
        ("format", json!("JGR")),
        ("rules", json!("jieqi+blitz")),
        ("view", json!("spectator")),
        ("start", json!("not a position")),
        ("start", json!(format!("{} rheaaehrccsssssSSSSSCCRHEAAEHR", Position::start()))),
        ("moves", json!({})),
        ("moves", json!([1])),
        ("tags", json!({ "event": 1 })),
        ("tags", json!(null)),
        ("shuffle", json!([])),
        ("shuffle", json!(null)),
        ("result", json!(null)),
        ("result", json!(["draw", "agreement"])),
        ("result", json!({ "outcome": "draw" })),
        ("result", json!({ "outcome": "draw", "reason": "agreement", "extra": 1 })),
        ("annotations", json!([{}])),
        ("annotations", json!([{ "after": -1 }])),
        ("annotations", json!([{ "after": 0.5 }])),
        ("annotations", json!([{ "after": 0, "visibility": null }])),
        ("extra", json!(1)),
    ] {
        let error = error(View::Public, |r| r[name] = value.clone());
        assert!(matches!(error, RecordError::Json(_)), "{name} {value}: {error}");
    }
    for name in ["format", "rules", "view", "start", "moves"] {
        let without = |r: &mut Value| drop(r.as_object_mut().unwrap().shift_remove(name));
        assert!(matches!(error(View::Public, without), RecordError::Json(_)), "{name}");
    }
    for text in ["", "[]", "1", "null", "{}", "{} {}"] {
        assert!(matches!(text.parse::<Record>(), Err(RecordError::Json(_))), "{text}");
    }
    let name = error(View::Public, |r| r["tags"] = json!({ "Event": "x" }));
    assert!(matches!(name, RecordError::Name(name) if name == "Event"));
}

#[test]
fn results_have_to_agree_with_the_board() {
    use RecordError as E;
    let claim = |outcome: &str, reason: &str| {
        error(View::Public, |r| r["result"] = json!({ "outcome": outcome, "reason": reason }))
    };
    assert!(matches!(claim("red-win", "kill"), E::Claim));
    assert!(matches!(claim("draw", "repetition"), E::Claim));
    assert!(matches!(claim("draw", "resignation"), E::Reason));
    assert!(matches!(claim("red-win", "agreement"), E::Reason));
    assert!(matches!(claim("draw", "adjudication"), E::Adjudicator));

    let mut record = sample_record(View::Public);
    let by = Some("match host".to_string());
    let (outcome, reason) = (Outcome::Draw, Reason::Adjudication);
    record.result = Some(RecordResult { outcome, reason, by, note: None });
    assert_eq!(record.replay().unwrap().result(), GameResult::new(outcome, reason));

    let mut game =
        Game::new("3g5/9/9/9/r8/9/9/9/1r7/4G4 b - - 0 1".parse().unwrap(), Ruleset::JIEQI);
    game.play("a5a0".parse().unwrap()).unwrap();
    let mut record = Record::new(&game, View::Public);
    assert!(record.replay().is_ok());
    record.result = None;
    assert!(matches!(record.replay(), Err(E::Result(_))));
    let (outcome, reason) = (Outcome::BlackWin, Reason::Trap);
    record.result = Some(RecordResult { outcome, reason, by: None, note: None });
    assert!(matches!(record.replay(), Err(E::Result(_))));
    record.result = game.result().map(RecordResult::from);
    record.moves.push("e0e1".parse().unwrap());
    assert!(matches!(record.replay(), Err(E::Move(2, PlayError::Over))));
}

#[test]
fn annotations_have_a_place_a_visibility_and_a_form() {
    let note = json!({ "after": 4, "visibility": "public", "comment": "end", "x_note": [1] });
    assert!(annotation(View::Red, note).is_ok());
    assert!(annotation(View::Red, json!({ "after": 1.0, "score": { "ev": 0.5 } })).is_ok());
    for note in [
        json!({ "after": 5 }),
        json!({ "after": 0, "visibility": "black" }),
        json!({ "after": 0, "visibility": "arbiter" }),
        json!({ "after": 0, "comment": 1 }),
        json!({ "after": 0, "Comment": "text" }),
        json!({ "after": 0, "score": { "ev": 2 } }),
        json!({ "after": 0, "line": ["e0e1=K"] }),
    ] {
        let replayed = annotation(View::Red, note.clone());
        assert!(matches!(replayed, Err(RecordError::Annotation(1))), "{note}");
    }
}

#[test]
fn redaction_keeps_what_the_view_may_see() {
    let mut record = sample_record(View::Arbiter);
    record.tags.insert("event".to_string(), "test".to_string());
    record.annotations = [None, Some(View::Red), Some(View::Public)]
        .into_iter()
        .map(|visibility| Annotation { after: 1, visibility, members: Default::default() })
        .collect();
    let visible = |view| record.redacted(view).unwrap().annotations.len();
    assert_eq!(View::ALL.map(visible), [3, 2, 1, 1]);
    let red = record.redacted(View::Red).unwrap();
    assert_eq!(red.tags, record.tags);
    assert_eq!(red.redacted(View::Public), record.redacted(View::Public));
}

#[test]
fn an_opened_shuffle_can_be_verified() {
    let (game, shuffle) = sample();
    let letters = shuffle.layout().letters(game.start().board());
    for view in View::ALL {
        let record = sample_record(view);
        assert!(record.verify(&letters, shuffle.salt()).is_ok());
        let other = Salt::new([0; 32]);
        assert!(matches!(record.verify(&letters, &other), Err(RecordError::Commitment)));
        let unshuffled = Layout::unshuffled().letters(game.start().board());
        let verified = record.verify(&unshuffled, shuffle.salt());
        assert!(matches!(verified, Err(RecordError::Commitment)));
    }
    // A shuffle that was exchanged during the game gives itself away.
    let layout = Layout::unshuffled();
    let mut other = Game::with_layout(Position::start(), layout, Ruleset::JIEQI).unwrap();
    other.play("b2b9".parse().unwrap()).unwrap();
    let record = Record::new(&other, View::Public).with_shuffle(&shuffle);
    let verified = record.verify(&letters, shuffle.salt());
    assert!(matches!(verified, Err(RecordError::Move(1, PlayError::AgainstLayout))));
}

#[test]
fn records_of_random_games_replay_in_every_view() {
    let mut random = Random(3);
    for i in 0..60 {
        let rules = if i % 3 == 0 { Ruleset::OPEN_CAPTURE } else { Ruleset::JIEQI };
        let mut game = Game::with_layout(Position::start(), random.layout(), rules).unwrap();
        while game.result().is_none() && game.moves().len() < 300 {
            let mv = random.pick(&game.legal_moves());
            game.play(mv.into()).unwrap();
        }
        let arbiter = Record::new(&game, View::Arbiter);
        for view in View::ALL {
            let record = arbiter.redacted(view).unwrap();
            assert_eq!(record, Record::new(&game, view));
            let replayed = record.to_jgr().parse::<Record>().unwrap().replay().unwrap();
            assert_eq!(*replayed.position(), game.position_for(view));
            assert_eq!(replayed.result(), game.result());
        }
    }
}
