//! The test vectors of jieqi-standard (spec 9), from `standard/conformance`.

use std::fs;
use std::path::{Path, PathBuf};

use jieqi_core::*;
use serde_json::Value;

fn path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../standard/conformance").join(name)
}

fn text(name: &str) -> String {
    fs::read_to_string(path(name)).unwrap_or_else(|error| panic!("{name}: {error}"))
}

fn vectors(name: &str) -> Value {
    serde_json::from_str(&text(name)).unwrap_or_else(|error| panic!("{name}: {error}"))
}

fn list(value: &Value) -> &[Value] {
    value.as_array().expect("an array")
}

fn string(value: &Value) -> &str {
    value.as_str().expect("a string")
}

fn strings(value: &Value) -> Vec<&str> {
    list(value).iter().map(string).collect()
}

fn read<T: std::str::FromStr<Err: std::fmt::Display>>(text: &str) -> T {
    text.parse().unwrap_or_else(|error| panic!("{text}: {error}"))
}

#[test]
fn positions() {
    let vectors = vectors("positions.json");
    for vector in list(&vectors["valid"]) {
        let name = string(&vector["name"]);
        let text = string(&vector["jps"]);
        let jps: Jps = read(text);
        assert_eq!(jps.to_string(), text, "{name}");

        let position = &jps.position;
        let board = position.board();
        let mut moves: Vec<String> = board.legal_moves().iter().map(Move::to_string).collect();
        moves.sort();
        assert_eq!(moves, strings(&vector["legal_moves"]), "{name}");
        assert_eq!(board.count_legal_moves() as usize, moves.len(), "{name}");
        assert_eq!(board.has_legal_move(), !moves.is_empty(), "{name}");
        assert_eq!(board.is_under_jiang(position.turn()), vector["jiang"] == true, "{name}");

        let result = Game::new(position.clone(), Ruleset::JIEQI).result();
        assert_eq!(result.map(|r| r.to_string()).as_deref(), vector["result"].as_str(), "{name}");

        for side in Side::ALL {
            let expected = &vector["pools"][side.name()];
            assert_eq!(position.dark_count(side), expected["dark_pieces"], "{name}");
            assert_eq!(position.unknown_captured(side), expected["unknown_captured"], "{name}");
            let odds = position.pool(side).odds().map(|odds| {
                let fraction = format!("{}/{}", odds.count, odds.total);
                (odds.identity.letter().to_string(), Value::String(fraction))
            });
            assert_eq!(Value::Object(odds.collect()), expected["odds"], "{name}");
        }
    }
    for vector in list(&vectors["invalid"]) {
        let text = string(&vector["jps"]);
        assert!(text.parse::<Jps>().is_err(), "accepts {}: {text}", vector["name"]);
    }
}

#[test]
fn move_codes() {
    let vectors = vectors("moves.json");
    for vector in list(&vectors["valid_codes"]) {
        let text = string(&vector["code"]);
        let code: MoveCode = read(text);
        assert_eq!(code.to_string(), text);
        assert_eq!(code.mv.from().to_string(), string(&vector["from"]));
        assert_eq!(code.mv.to().to_string(), string(&vector["to"]));
        let reveal = code.reveal.map(|identity| identity.letter().to_string());
        assert_eq!(reveal.as_deref(), vector["reveal"].as_str());
        let disclosure = code.disclosure.map(|disclosure| match disclosure {
            Disclosure::Told(identity) => identity.letter().to_string(),
            Disclosure::Unknown => "?".to_string(),
        });
        assert_eq!(disclosure.as_deref(), vector["disclosure"].as_str());
    }
    for text in strings(&vectors["invalid_codes"]) {
        assert_eq!(text.parse::<MoveCode>(), Err(MoveCodeError), "{text}");
    }
}

#[test]
fn notation() {
    for vector in list(&vectors("moves.json")["display"]) {
        let position: Position = read(string(&vector["jps"]));
        let code: MoveCode = read(string(&vector["move"]));
        for (member, language) in [("en", Language::English), ("zh", Language::Chinese)] {
            let notation = traditional_notation(position.board(), code, language);
            assert_eq!(notation, string(&vector[member]), "{code} in {position}");
        }
    }
}

#[test]
fn tree_counts() {
    for vector in list(&vectors("tree-counts.json")["vectors"]) {
        let jps: Jps = read(string(&vector["jps"]));
        assert_eq!(jps.layout.is_some(), vector["mode"] == "layout");
        for (i, expected) in list(&vector["counts"]).iter().enumerate() {
            let depth = i as u32 + 1;
            let count = match &jps.layout {
                Some(layout) => tree_count_with_layout(&jps.position, layout, depth),
                None => tree_count(&jps.position, depth),
            };
            assert_eq!(count, *expected, "{} at depth {depth}", vector["name"]);
        }
    }
}

#[test]
fn shuffles() {
    let vectors = vectors("shuffle.json");
    let mut stream = SeedStream::new(string(&vectors["stream"]["seed"])).unwrap();
    for word in list(&vectors["stream"]["first_words"]) {
        assert_eq!(stream.next_word(), *word);
    }
    let start = Position::start();
    let check_numbers = |layout: &Layout, expected: &Value| {
        let numbers = LayoutNumbers::of(layout).expect("a layout of the starting position");
        assert_eq!(numbers.black, expected["black"]);
        assert_eq!(numbers.red, expected["red"]);
        assert_eq!(numbers.layout().as_ref(), Some(layout));
    };
    for vector in list(&vectors["seeded_layouts"]) {
        let layout = seeded_layout(&start, string(&vector["seed"])).unwrap();
        assert_eq!(layout.letters(start.board()), string(&vector["layout"]));
        check_numbers(&layout, &vector["layout_numbers"]);
    }
    for vector in list(&vectors["commitments"]) {
        let start: Position =
            read(&format!("{} r A2E2H2R2C2S5 a2e2h2r2c2s5 0 1", string(&vector["board"])));
        let layout = Layout::parse(string(&vector["layout"]), start.board()).unwrap();
        let commitment = Commitment::new(&start, &layout, &read(string(&vector["salt"])));
        assert_eq!(commitment, read(string(&vector["commitment"])));
    }
    let unshuffled = &vectors["unshuffled"];
    let layout = Layout::unshuffled();
    assert_eq!(layout.letters(start.board()), string(&unshuffled["layout"]));
    check_numbers(&layout, &unshuffled["layout_numbers"]);
}

#[test]
fn games() {
    for vector in list(&vectors("games.json")["games"]) {
        let name = string(&vector["name"]);
        let mut game = Game::new(read(string(&vector["start"])), Ruleset::JIEQI);
        for text in strings(&vector["moves"]) {
            game.play(read(text)).unwrap_or_else(|error| panic!("{name}: {text}: {error}"));
        }
        assert_eq!(game.position().to_string(), string(&vector["final"]), "{name}");
        let mut forbidden: Vec<(String, String)> = game
            .forbidden_moves()
            .into_iter()
            .map(|(mv, offence)| (mv.to_string(), offence.name().to_string()))
            .collect();
        forbidden.sort();
        let expected: Vec<(String, String)> = list(&vector["forbidden"])
            .iter()
            .map(|pair| (string(&pair[0]).to_string(), string(&pair[1]).to_string()))
            .collect();
        assert_eq!(forbidden, expected, "{name}");
        let result = game.result();
        let expected = &vector["result"];
        assert_eq!(result.map(|r| r.outcome().name()), expected["outcome"].as_str(), "{name}");
        assert_eq!(result.map(|r| r.reason().name()), expected["reason"].as_str(), "{name}");
    }
}

#[test]
fn records() {
    for vector in list(&vectors("records.json")["records"]) {
        let file = string(&vector["file"]);
        let text = text(&format!("records/{file}"));
        let replayed = text.parse::<Record>().and_then(|record| record.replay());
        assert_eq!(replayed.is_ok(), vector["valid"] == true, "{file}: {replayed:?}");
    }
}

#[test]
fn redaction() {
    let record: Record = read(&text("records/valid-arbiter.jgr"));
    assert_eq!(record.redacted(View::Arbiter).as_ref(), Some(&record));
    for (view, file) in [(View::Red, "valid-red.jgr"), (View::Public, "valid-public.jgr")] {
        let redacted = record.redacted(view).expect("a narrower view");
        assert_eq!(redacted.to_jgr(), text(&format!("records/{file}")), "{file}");
        assert_eq!(redacted.redacted(view).as_ref(), Some(&redacted));
        assert_eq!(redacted.redacted(View::Public), record.redacted(View::Public));
        assert_eq!(redacted.redacted(View::Arbiter), None);
        assert_eq!(redacted.redacted(View::Black), None);
    }
    let rewritten: Value = serde_json::from_str(&record.to_jgr()).unwrap();
    assert_eq!(rewritten, vectors("records/valid-arbiter.jgr"));
}
