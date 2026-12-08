//! Reading the options of the program's commands, such as `--games 400`.

use std::str::FromStr;

/// The value that follows `name` in `args`, if the option is given.
pub fn option<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|arg| arg == name).and_then(|i| args.get(i + 1)).map(String::as_str)
}

/// The value of the option `name` read as a `T`, if the option is given.
pub fn parse_optional<T: FromStr>(args: &[String], name: &str) -> Result<Option<T>, String> {
    option(args, name)
        .map(|text| text.parse().map_err(|_| format!("{name}: cannot read \"{text}\"")))
        .transpose()
}

/// The value of the option `name` read as a `T`, or `default` if the option is not given.
pub fn parse<T: FromStr>(args: &[String], name: &str, default: T) -> Result<T, String> {
    Ok(parse_optional(args, name)?.unwrap_or(default))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_are_read_and_checked() {
        let args: Vec<String> = ["--games", "40", "--seed", "x"].map(String::from).into();
        assert_eq!(option(&args, "--seed"), Some("x"));
        assert_eq!(option(&args, "--net"), None);
        assert_eq!(parse(&args, "--games", 7), Ok(40));
        assert_eq!(parse(&args, "--threads", 7), Ok(7));
        assert_eq!(parse_optional::<u32>(&args, "--nodes"), Ok(None));
        assert!(parse::<u32>(&args, "--seed", 0).is_err());
        // An option at the very end has no value.
        let args: Vec<String> = vec!["--games".into()];
        assert_eq!(option(&args, "--games"), None);
    }
}
