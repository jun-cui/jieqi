//! The parts of the schema that the types do not express.

use std::fmt;
use std::marker::PhantomData;

use jieqi_game::MoveCode;
use serde::de::value::MapAccessDeserializer;
use serde::de::{Deserialize, Deserializer, Error, MapAccess, Visitor};
use serde_json::{Number, Value};

/// Reads an object. What is derived for a struct would read an array as well.
pub fn object<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<T, D::Error> {
    struct ObjectVisitor<T>(PhantomData<T>);

    impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectVisitor<T> {
        type Value = T;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("an object")
        }

        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<T, A::Error> {
            T::deserialize(MapAccessDeserializer::new(map))
        }
    }

    deserializer.deserialize_map(ObjectVisitor(PhantomData))
}

/// Reads a member that may be left out but not be `null`.
pub fn present<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(deserializer).map(Some)
}

/// Reads an object that may be left out but not be `null`.
pub fn present_object<'de, T: Deserialize<'de>, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<T>, D::Error> {
    object(deserializer).map(Some)
}

/// Reads an integer, however it is spelled.
pub fn count<'de, D: Deserializer<'de>>(deserializer: D) -> Result<usize, D::Error> {
    let number = Number::deserialize(deserializer)?;
    as_count(&number).ok_or_else(|| D::Error::custom("expected an integer from 0 up"))
}

fn as_count(number: &Number) -> Option<usize> {
    match number.as_u64() {
        Some(count) => usize::try_from(count).ok(),
        None => {
            let float = number.as_f64().filter(|float| float.fract() == 0.0)?;
            (0.0..=u32::MAX.into()).contains(&float).then_some(float as usize)
        }
    }
}

/// Whether `name` is written in lower_snake_case.
pub fn is_lower_snake_case(name: &str) -> bool {
    let mut bytes = name.bytes();
    bytes.next().is_some_and(|byte| byte.is_ascii_lowercase())
        && bytes.all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
}

/// Whether a member of an annotation has the form that the standard gives it. Members that it
/// does not define may have any.
pub fn is_annotation_member(name: &str, value: &Value) -> bool {
    match name {
        "comment" => value.is_string(),
        "score" => is_score(value),
        "depth" | "time_ms" => is_count(value),
        "line" => value.as_array().is_some_and(|moves| moves.iter().all(is_move_code)),
        "clock" => value.as_object().is_some_and(|clock| {
            ["red_ms", "black_ms"].iter().all(|&name| clock.get(name).is_none_or(is_count))
        }),
        _ => true,
    }
}

/// A score of the engine protocol (spec 7, section 6).
fn is_score(value: &Value) -> bool {
    let Some(score) = value.as_object() else { return false };
    score.get("ev").is_some_and(is_fraction)
        && score.get("wdl").is_none_or(|wdl| {
            wdl.as_array().is_some_and(|wdl| wdl.len() == 3 && wdl.iter().all(is_fraction))
        })
        && score
            .get("kill")
            .is_none_or(|kill| kill.as_f64().is_some_and(|kill| kill != 0.0 && kill.fract() == 0.0))
}

fn is_fraction(value: &Value) -> bool {
    value.as_f64().is_some_and(|number| (0.0..=1.0).contains(&number))
}

fn is_count(value: &Value) -> bool {
    matches!(value, Value::Number(number) if as_count(number).is_some())
}

fn is_move_code(value: &Value) -> bool {
    value.as_str().is_some_and(|text| text.parse::<MoveCode>().is_ok())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn names_are_lower_snake_case() {
        for name in ["a", "red", "time_control", "x_2", "a__"] {
            assert!(is_lower_snake_case(name), "{name}");
        }
        for name in ["", "Red", "_a", "2x", "time-control", "time control", "é"] {
            assert!(!is_lower_snake_case(name), "{name}");
        }
    }

    #[test]
    fn annotation_members_follow_the_schema() {
        let check = |name: &str, value: Value| is_annotation_member(name, &value);
        assert!(check("comment", json!("text")) && !check("comment", json!(1)));
        assert!(check("depth", json!(0)) && check("depth", json!(3.0)));
        assert!(!check("depth", json!(-1)) && !check("depth", json!(1.5)));
        assert!(check("line", json!([])) && check("line", json!(["h2h9=S:?", "i9h9=S"])));
        assert!(!check("line", json!(["h2h2"])) && !check("line", json!("h2e2")));
        assert!(check("clock", json!({ "red_ms": 1, "other": null })) && check("clock", json!({})));
        assert!(!check("clock", json!({ "red_ms": -1 })) && !check("clock", json!(1)));
        assert!(check("score", json!({ "ev": 0.5, "wdl": [0, 1, 0], "kill": -3 })));
        for score in [
            json!({}),
            json!(0.5),
            json!({ "ev": 1.1 }),
            json!({ "ev": "1" }),
            json!({ "ev": 1, "wdl": [1, 0] }),
            json!({ "ev": 1, "wdl": [1, 0, 2] }),
            json!({ "ev": 1, "kill": 0 }),
            json!({ "ev": 1, "kill": 1.5 }),
        ] {
            assert!(!check("score", score.clone()), "{score}");
        }
        assert!(check("x_anything", json!([null])));
    }
}
