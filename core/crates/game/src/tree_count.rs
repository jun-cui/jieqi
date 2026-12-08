//! Tree counts (spec 8, section 5).
//!
//! The last move of every sequence is counted rather than made, which the move generator can
//! do because every move it finds is legal.

use jieqi_board::{Board, Move, MoveList, Moves};

use crate::layout::Layout;
use crate::pool::Pool;
use crate::position::Position;

/// The tree count in chance mode: the number of sequences of `depth` moves from `position`,
/// counting every identity that a dark piece can be revealed as. The identity of a captured
/// dark piece stays unknown.
pub fn tree_count(position: &Position, depth: u32) -> u64 {
    chance(&mut position.board().clone(), position.pools(), depth)
}

/// The tree count in layout mode: the number of sequences of `depth` moves from `position`,
/// with every reveal decided by `layout`.
pub fn tree_count_with_layout(position: &Position, layout: &Layout, depth: u32) -> u64 {
    fixed(&mut position.board().clone(), layout, depth)
}

/// The tree count in chance mode, split by the first move.
pub fn tree_count_by_move(position: &Position, depth: u32) -> Vec<(Move, u64)> {
    let mut board = position.board().clone();
    split(&board.legal_moves(), depth, |mv, depth| {
        chance_after(&mut board, position.pools(), mv, depth)
    })
}

/// The tree count in layout mode, split by the first move.
pub fn tree_count_by_move_with_layout(
    position: &Position,
    layout: &Layout,
    depth: u32,
) -> Vec<(Move, u64)> {
    let mut board = position.board().clone();
    split(&board.legal_moves(), depth, |mv, depth| fixed_after(&mut board, layout, mv, depth))
}

fn split(
    moves: &MoveList,
    depth: u32,
    mut count: impl FnMut(Move, u32) -> u64,
) -> Vec<(Move, u64)> {
    match depth {
        0 => Vec::new(),
        _ => moves.iter().map(|&mv| (mv, count(mv, depth - 1))).collect(),
    }
}

fn chance(board: &mut Board, pools: [Pool; 2], depth: u32) -> u64 {
    match depth {
        0 => 1,
        1 => u64::from(board.count_outcomes(pools[board.turn().index()].distinct())),
        _ => {
            let mut moves = MoveList::new();
            board.generate(Moves::All, &mut moves);
            moves.iter().map(|&mv| chance_after(board, pools, mv, depth - 1)).sum()
        }
    }
}

fn chance_after(board: &mut Board, pools: [Pool; 2], mv: Move, depth: u32) -> u64 {
    let side = board.turn().index();
    if !board.is_dark(mv.from()) {
        let undo = board.make_move(mv, None);
        let count = chance(board, pools, depth);
        board.unmake_move(undo);
        return count;
    }
    let mut count = 0;
    for (identity, _) in pools[side].iter() {
        let mut pools = pools;
        pools[side].remove(identity);
        let undo = board.make_move(mv, Some(identity));
        count += chance(board, pools, depth);
        board.unmake_move(undo);
    }
    count
}

fn fixed(board: &mut Board, layout: &Layout, depth: u32) -> u64 {
    match depth {
        0 => 1,
        1 => u64::from(board.count_legal_moves()),
        _ => {
            let mut moves = MoveList::new();
            board.generate(Moves::All, &mut moves);
            moves.iter().map(|&mv| fixed_after(board, layout, mv, depth - 1)).sum()
        }
    }
}

fn fixed_after(board: &mut Board, layout: &Layout, mv: Move, depth: u32) -> u64 {
    let undo = board.make_move(mv, layout.identity(mv.from()));
    let count = fixed(board, layout, depth);
    board.unmake_move(undo);
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_from_the_starting_position() {
        let start = Position::start();
        for (depth, count) in [(0, 1), (1, 259), (2, 66_462), (3, 13_862_869)] {
            assert_eq!(tree_count(&start, depth), count);
        }
        // While every dark piece matches its role, these are the counts of Xiangqi.
        let layout = Layout::unshuffled();
        for (depth, count) in [(0, 1), (1, 44), (2, 1_920), (3, 79_666), (4, 3_290_240)] {
            assert_eq!(tree_count_with_layout(&start, &layout, depth), count);
        }
    }

    #[test]
    fn counts_by_move_add_up() {
        let start = Position::start();
        let layout = Layout::unshuffled();
        for depth in 1..=2 {
            let by_move = tree_count_by_move(&start, depth);
            assert_eq!(by_move.len(), 44);
            assert_eq!(by_move.iter().map(|(_, n)| n).sum::<u64>(), tree_count(&start, depth));
            let by_move = tree_count_by_move_with_layout(&start, &layout, depth);
            let total = tree_count_with_layout(&start, &layout, depth);
            assert_eq!(by_move.iter().map(|(_, n)| n).sum::<u64>(), total);
        }
        assert!(tree_count_by_move(&start, 0).is_empty());
    }
}
