//! Records: what they hold, redaction and writing.

use std::str::FromStr;

use indexmap::IndexMap;
use jieqi_game::{
    Disclosure, Game, GameResult, MoveCode, Outcome, Position, Reason, Ruleset, View,
};
use jieqi_shuffle::{Commitment, SealedShuffle};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::error::RecordError;
use crate::json::{count, object, present, present_object};

/// A Jieqi Game Record (棋谱): a game, written from one view.
///
/// A record that was read has the right shape. [`Record::replay`] checks that it makes sense.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Record {
    format: Format,
    /// The ruleset.
    pub rules: Ruleset,
    /// The view the record is written from.
    pub view: View,
    /// Facts about the game, such as `event` or `red`.
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub tags: IndexMap<String, String>,
    /// The starting position.
    pub start: Position,
    /// The sealed shuffle, as far as the view may know it.
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "present_object")]
    pub shuffle: Option<Shuffle>,
    /// The moves, as outcomes written for the view.
    pub moves: Vec<MoveCode>,
    /// Comments, clock times and evaluations.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub annotations: Vec<Annotation>,
    /// How the game ended, if it has.
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "present_object")]
    pub result: Option<RecordResult>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum Format {
    #[serde(rename = "jgr")]
    Jgr,
}

/// The sealed shuffle of a record. Only an arbiter's record may hold more than the commitment.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shuffle {
    /// The arbiter's commitment to the layout.
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "present")]
    pub commitment: Option<String>,
    /// The identity of every dark piece in the starting position, in board order.
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "present")]
    pub layout: Option<String>,
    /// The secret salt of the commitment.
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "present")]
    pub salt: Option<String>,
    /// The seed the layout was drawn from, in a research game.
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "present")]
    pub seed: Option<String>,
}

impl Shuffle {
    /// A commitment, which every view may know.
    pub fn committed(commitment: &Commitment) -> Shuffle {
        Shuffle { commitment: Some(commitment.to_string()), ..Shuffle::default() }
    }
}

/// Something noted about one point in a game.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Annotation {
    /// How many moves had been played.
    #[serde(deserialize_with = "count")]
    pub after: usize,
    /// The narrowest view that may see the annotation. Without one it is the record's own.
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "present")]
    pub visibility: Option<View>,
    /// What is noted: `comment`, `score`, `depth`, `line`, `time_ms`, `clock` and others.
    #[serde(flatten)]
    pub members: Map<String, Value>,
}

/// How the game of a record ended.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecordResult {
    /// Who won.
    pub outcome: Outcome,
    /// Why.
    pub reason: Reason,
    /// Who decided, for an adjudication or a forfeit.
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "present")]
    pub by: Option<String>,
    /// Anything else there is to say.
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "present")]
    pub note: Option<String>,
}

impl From<GameResult> for RecordResult {
    fn from(result: GameResult) -> RecordResult {
        let (outcome, reason) = (result.outcome(), result.reason());
        RecordResult { outcome, reason, by: None, note: None }
    }
}

impl Record {
    /// The record of `game` as `view` sees it. An arbiter's record needs a game with a layout.
    pub fn new(game: &Game, view: View) -> Record {
        let layout = game.layout().filter(|_| view == View::Arbiter);
        Record {
            format: Format::Jgr,
            rules: game.rules(),
            view,
            tags: IndexMap::new(),
            start: game.start().clone(),
            shuffle: layout.map(|layout| Shuffle {
                layout: Some(layout.letters(game.start().board())),
                ..Shuffle::default()
            }),
            moves: game.codes_for(view).collect(),
            annotations: Vec::new(),
            result: game.result().map(RecordResult::from),
        }
    }

    /// The record with a sealed shuffle: all of it in the arbiter's record, in others only the
    /// commitment.
    #[must_use]
    pub fn with_shuffle(mut self, shuffle: &SealedShuffle) -> Record {
        let commitment = Shuffle::committed(shuffle.commitment());
        self.shuffle = Some(match self.view {
            View::Arbiter => Shuffle {
                layout: Some(shuffle.layout().letters(self.start.board())),
                salt: Some(shuffle.salt().to_string()),
                seed: shuffle.seed().map(str::to_string),
                ..commitment
            },
            _ => commitment,
        });
        self
    }

    /// The record for a view that is narrower than this one's, or the same (spec 5, section
    /// 4.3). There is none for any other view.
    pub fn redacted(&self, view: View) -> Option<Record> {
        if !self.view.covers(view) {
            return None;
        }
        let mut record = self.clone();
        record.view = view;
        let mut capturer = self.start.turn();
        for code in &mut record.moves {
            if code.disclosure.is_some() && !view.is_told(capturer, self.rules) {
                code.disclosure = Some(Disclosure::Unknown);
            }
            capturer = capturer.opponent();
        }
        if view != View::Arbiter {
            let commitment = record.shuffle.and_then(|shuffle| shuffle.commitment);
            record.shuffle = commitment
                .map(|commitment| Shuffle { commitment: Some(commitment), ..Shuffle::default() });
        }
        record.annotations.retain(|note| view.covers(note.visibility.unwrap_or(self.view)));
        Some(record)
    }

    /// The contents of a `.jgr` file: readable JSON, with ten moves to a line.
    pub fn to_jgr(&self) -> String {
        let Ok(Value::Object(members)) = serde_json::to_value(self) else {
            unreachable!("a record is a JSON object")
        };
        let members: Vec<String> = members
            .iter()
            .map(|(name, value)| format!("  \"{name}\": {}", pretty(name, value)))
            .collect();
        format!("{{\n{}\n}}\n", members.join(",\n"))
    }

    /// A line of a `.jgrl` file, which is a collection of records.
    pub fn to_jgrl(&self) -> String {
        serde_json::to_string(self).expect("a record is a JSON object") + "\n"
    }
}

fn pretty(name: &str, value: &Value) -> String {
    match value {
        Value::Array(moves) if name == "moves" && !moves.is_empty() => {
            let rows = moves.chunks(10).map(|row| {
                let codes: Vec<String> = row.iter().map(Value::to_string).collect();
                format!("    {}", codes.join(", "))
            });
            format!("[\n{}\n  ]", rows.collect::<Vec<_>>().join(",\n"))
        }
        _ => format!("{value:#}").replace('\n', "\n  "),
    }
}

impl FromStr for Record {
    type Err = RecordError;

    /// Reads a record from a `.jgr` file or a line of a `.jgrl` file.
    fn from_str(text: &str) -> Result<Record, RecordError> {
        let mut json = serde_json::Deserializer::from_str(text);
        let record = object(&mut json).and_then(|record| json.end().map(|()| record));
        record.map_err(RecordError::Json)
    }
}
