//! Traditional notation (spec 4, section 5).

use jieqi_board::{Bitboard, Board, PieceType, Point, Side};

use crate::move_code::MoveCode;

/// The language of traditional notation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Language {
    /// Letters and digits: `C2.5`
    English,
    /// 炮二平五
    Chinese,
}

/// Writes a move in traditional notation (记谱法), as it is shown to people. `board` is the
/// board before the move. What a dark piece was revealed as is added if the code gives it.
///
/// Traditional notation depends on the position and on the language. Programs store and
/// exchange move codes instead.
///
/// # Panics
/// If there is no piece to move.
pub fn traditional_notation(board: &Board, code: MoveCode, language: Language) -> String {
    let (from, to) = (code.mv.from(), code.mv.to());
    let piece = board.piece(from).expect("a piece to move");
    let side = piece.side();
    let moves_as = board.moves_as(from).expect("a piece to move");
    let number = |n: usize| number(side, n, language);
    let line = line_number(side, from);

    let mut text = String::new();
    if piece.is_dark() {
        text.push(if language == Language::Chinese { '暗' } else { 'X' });
    }
    let name = piece_name(side, moves_as, language);
    match position_word(board, from, language) {
        None => {
            text.push(name);
            text.push(number(line));
        }
        Some(word) => {
            match language {
                Language::Chinese => {
                    text.push_str(word);
                    text.push(name);
                }
                Language::English => {
                    text.push(name);
                    text.push_str(word);
                }
            }
            if other_columns_hold_several(board, from) {
                text.push(number(line));
            }
        }
    }

    let advanced = match side {
        Side::Red => to.row() as i32 - from.row() as i32,
        Side::Black => from.row() as i32 - to.row() as i32,
    };
    text.push(match (advanced.signum(), language) {
        (1, Language::Chinese) => '进',
        (1, Language::English) => '+',
        (0, Language::Chinese) => '平',
        (0, Language::English) => '.',
        (_, Language::Chinese) => '退',
        (_, Language::English) => '-',
    });
    // Pieces that move diagonally, and traverses, name the line they arrive on. The others give
    // the number of rows.
    let diagonal = matches!(moves_as, PieceType::Advisor | PieceType::Elephant | PieceType::Horse);
    text.push(number(if diagonal || advanced == 0 {
        line_number(side, to)
    } else {
        advanced.unsigned_abs() as usize
    }));
    if let Some(identity) = code.reveal {
        text.push('(');
        text.push(piece_name(side, identity, language));
        text.push(')');
    }
    text
}

/// The line number (路) of a point's column, counted from the right of `side`'s player.
pub fn line_number(side: Side, point: Point) -> usize {
    match side {
        Side::Red => Point::COLUMNS - point.column(),
        Side::Black => point.column() + 1,
    }
}

/// The name of a piece in traditional notation.
pub fn piece_name(side: Side, piece_type: PieceType, language: Language) -> char {
    match (language, side) {
        (Language::English, _) => piece_type.letter(),
        (Language::Chinese, Side::Red) => {
            ['帅', '仕', '相', '马', '车', '炮', '兵'][piece_type.index()]
        }
        (Language::Chinese, Side::Black) => {
            ['将', '士', '象', '马', '车', '炮', '卒'][piece_type.index()]
        }
    }
}

const CHINESE_NUMBERS: [char; 9] = ['一', '二', '三', '四', '五', '六', '七', '八', '九'];
const FULL_WIDTH_DIGITS: [char; 9] = ['１', '２', '３', '４', '５', '６', '７', '８', '９'];
const DIGITS: [char; 9] = ['1', '2', '3', '4', '5', '6', '7', '8', '9'];

fn number(side: Side, n: usize, language: Language) -> char {
    match (language, side) {
        (Language::English, _) => DIGITS[n - 1],
        (Language::Chinese, Side::Red) => CHINESE_NUMBERS[n - 1],
        (Language::Chinese, Side::Black) => FULL_WIDTH_DIGITS[n - 1],
    }
}

/// The pieces that a name does not tell apart from the one on `point`: those of the same side,
/// dark or revealed like it, and of the same type or role.
fn same_class(board: &Board, point: Point) -> Bitboard {
    let piece = board.piece(point).expect("a piece to move");
    let alike =
        board.side(piece.side()) & board.movers(board.moves_as(point).expect("a piece to move"));
    if piece.is_dark() { alike & board.dark() } else { alike.minus(board.dark()) }
}

fn on_column(points: Bitboard, column: usize) -> impl Iterator<Item = Point> {
    points.into_iter().filter(move |point| point.column() == column)
}

/// The word that tells the piece on `from` apart from others of its class on the same column,
/// counted from the front.
fn position_word(board: &Board, from: Point, language: Language) -> Option<&'static str> {
    let stack: Vec<Point> = on_column(same_class(board, from), from.column()).collect();
    let behind = stack.iter().position(|&point| point == from).expect("the piece itself");
    let place = match board.piece(from).expect("a piece to move").side() {
        Side::Red => stack.len() - 1 - behind,
        Side::Black => behind,
    };
    let words: &[&str] = match (stack.len(), language) {
        (1, _) => return None,
        (2, Language::Chinese) => &["前", "后"],
        (2, Language::English) => &["f", "r"],
        (3, Language::Chinese) => &["前", "中", "后"],
        (3, Language::English) => &["f", "m", "r"],
        (_, Language::Chinese) => &["一", "二", "三", "四", "五"],
        (_, Language::English) => &["#1", "#2", "#3", "#4", "#5"],
    };
    Some(words[place])
}

/// Whether another column holds two or more pieces of the class of the one on `from`.
fn other_columns_hold_several(board: &Board, from: Point) -> bool {
    let class = same_class(board, from);
    (0..Point::COLUMNS)
        .filter(|&column| column != from.column())
        .any(|column| on_column(class, column).count() > 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::position::Position;

    fn check(jps: &str, code: &str, english: &str, chinese: &str) {
        let position: Position = jps.parse().unwrap();
        let code: MoveCode = code.parse().unwrap();
        let write = |language| traditional_notation(position.board(), code, language);
        assert_eq!(write(Language::English), english);
        assert_eq!(write(Language::Chinese), chinese);
    }

    #[test]
    fn dark_pieces_are_named_by_their_role() {
        let start = Position::start().to_string();
        check(&start, "h2e2=C", "XC2.5(C)", "暗炮二平五(炮)");
        check(&start, "h2e2", "XC2.5", "暗炮二平五");
        check(&start, "b0c2=R", "XH8+7(R)", "暗马八进七(车)");
        check(&start, "e0e1", "G5+1", "帅五进一");
        let black = start.replace(" r ", " b ");
        check(&black, "h7e7=S", "XC8.5(S)", "暗炮８平５(卒)");
        check(&black, "c9e7=E", "XE3+5(E)", "暗象３进５(象)");
    }

    #[test]
    fn position_words_tell_pieces_on_one_column_apart() {
        let two = "3g5/9/9/9/R8/9/9/9/9/RHEAG4 r - - 0 1";
        check(two, "a5a6", "Rf+1", "前车进一");
        check(two, "a0a1", "Rr+1", "后车进一");
        check(two, "a5b5", "Rf.8", "前车平八");
        let three = "3g5/9/9/2S6/2S6/9/2S6/9/9/4G4 r - - 0 1";
        check(three, "c6c7", "Sf+1", "前兵进一");
        check(three, "c5b5", "Sm.8", "中兵平八");
        check(three, "c3c4", "Sr+1", "后兵进一");
        let five = "4g4/9/9/9/9/6s2/6s2/6s2/6s2/3G2s2 b - - 0 1";
        check(five, "g0f0", "S#1.6", "一卒平６");
        check(five, "g4f4", "S#5.6", "五卒平６");
        let columns = "3g5/9/9/2S1S4/2S1S4/9/9/9/9/4G4 r - - 0 1";
        check(columns, "c6c7", "Sf7+1", "前兵七进一");
        check(columns, "e5f5", "Sr5.4", "后兵五平四");
        // A dark piece and a revealed one are told apart by the dark marker.
        let mixed = "3g5/9/9/9/R8/9/9/9/9/X3G4 r S1 - 0 1";
        check(mixed, "a5a6", "R9+1", "车九进一");
        check(mixed, "a0a1=S", "XR9+1(S)", "暗车九进一(兵)");
    }

    #[test]
    fn diagonal_movers_name_the_line_they_arrive_on() {
        let position = "3g5/4a4/9/9/9/2h6/9/9/9/3AG4 b - - 0 1";
        check(position, "e8f9", "A5-6", "士５退６");
        check(position, "c4e5", "H3-5", "马３退５");
        check(position, "c4b2", "H3+2", "马３进２");
    }
}
