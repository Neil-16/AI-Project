"""
solver.py - A* and BFS Chess Puzzle Solvers
============================================
Implements two search algorithms to find forced checkmate:

  A* Search:  f(n) = g(n) + h(n)
    - g(n) = depth (number of half-moves from start)
    - h(n) = custom chess heuristic (material, check, mobility)

  BFS:  Breadth-first search (no heuristic, explores level by level)

Both solvers run in background threads and report explored states
back to the UI via a callback queue for real-time visualization.
"""

import chess
import heapq
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import List, Optional, Callable


# ---------------------------------------------------------------------------
# Search result container
# ---------------------------------------------------------------------------
@dataclass
class SearchResult:
    """Holds the outcome of a search algorithm run."""
    algorithm: str = ""             # "A*" or "BFS"
    found: bool = False             # Did we find checkmate?
    nodes_explored: int = 0         # Total states visited
    time_taken: float = 0.0         # Wall-clock seconds
    solution_moves: List[str] = field(default_factory=list)  # UCI move strings
    path_cost: int = 0              # Length of solution path (half-moves)


# ---------------------------------------------------------------------------
# Chess Heuristic for A*
# ---------------------------------------------------------------------------

# Standard piece values (pawns = 1 unit)
PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def chess_heuristic(board: chess.Board, solving_color: chess.Color) -> float:
    """
    Compute h(n): estimated 'distance' to checkmate (lower = closer to goal).

    Combines three factors:
      1. Material advantage — more material for solver is better
      2. Check bonus — giving check restricts the opponent
      3. Mobility penalty — fewer legal moves for opponent = closer to mate

    Returns a non-negative float. Returns 0 for checkmate positions.
    """
    # ----- Checkmate: goal state, h = 0 -----
    if board.is_checkmate():
        # If the side to move is checkmated and it's the OPPONENT, that's our goal
        if board.turn != solving_color:
            return 0.0
        else:
            # WE are checkmated — worst case, very high h
            return 999.0

    # ----- Stalemate or draw: dead end, penalize -----
    if board.is_stalemate() or board.is_insufficient_material():
        return 500.0

    # ----- 1. Material advantage -----
    material_score = 0.0
    for piece_type in PIECE_VALUES:
        our_count = len(board.pieces(piece_type, solving_color))
        opp_count = len(board.pieces(piece_type, not solving_color))
        material_score += (our_count - opp_count) * PIECE_VALUES[piece_type]

    # ----- 2. Check bonus -----
    # If opponent is in check (it's their turn and they're in check), reward it
    check_bonus = 0.0
    if board.is_check() and board.turn != solving_color:
        check_bonus = 4.0  # Significant bonus for giving check

    # ----- 3. Mobility (opponent's legal move count) -----
    # Fewer opponent moves = closer to mate (mate = 0 moves)
    if board.turn != solving_color:
        opponent_moves = len(list(board.legal_moves))
    else:
        # It's our turn — estimate opponent mobility by peeking ahead
        opponent_moves = 15  # neutral default

    # Mobility score: lower opponent_moves → lower h (closer to mate)
    mobility_score = opponent_moves * 0.5

    # ----- Combine into h(n) -----
    # Higher material + check bonus → subtract (closer to goal)
    # Higher opponent mobility → add (further from goal)
    h = max(0.0, 10.0 - material_score - check_bonus + mobility_score)

    return h


# ---------------------------------------------------------------------------
# A* Search Solver
# ---------------------------------------------------------------------------
def astar_solve(
    board: chess.Board,
    solving_color: chess.Color,
    max_depth: int = 6,
    max_nodes: int = 50000,
    callback: Optional[Callable] = None,
    stop_event: Optional[threading.Event] = None,
) -> SearchResult:
    """
    A* search for checkmate from the given board position.

    Parameters:
      board         : Starting board position
      solving_color : The side trying to deliver checkmate
      max_depth     : Maximum search depth (half-moves)
      callback      : fn(board_fen, move_uci, nodes) called per expansion for UI
      stop_event    : Threading event to cancel the search early

    Returns:
      SearchResult with solution details
    """
    result = SearchResult(algorithm="A*")
    start_time = time.time()

    # Priority queue entries: (f_cost, tie_breaker, fen, move_history)
    start_fen = board.fen()
    h0 = chess_heuristic(board, solving_color)
    counter = 0  # Tie-breaker for equal f-costs

    # Each entry: (f, counter, fen, [list of UCI move strings])
    open_set = [(h0, counter, start_fen, [])]
    visited = set()

    while open_set:
        # --- Check for cancellation or node limit ---
        if stop_event and stop_event.is_set():
            break
        if result.nodes_explored >= max_nodes:
            break

        f_cost, _, fen, move_history = heapq.heappop(open_set)

        # Skip already-visited states
        if fen in visited:
            continue
        visited.add(fen)
        result.nodes_explored += 1

        # Reconstruct the board from FEN
        current = chess.Board(fen)

        # --- Goal test: is the opponent checkmated? ---
        if current.is_checkmate() and current.turn != solving_color:
            result.found = True
            result.solution_moves = move_history
            result.path_cost = len(move_history)
            result.time_taken = time.time() - start_time
            return result

        # --- Depth limit ---
        g = len(move_history)
        if g >= max_depth:
            continue

        # --- Expand: try every legal move ---
        for move in current.legal_moves:
            new_board = current.copy()
            new_board.push(move)
            new_fen = new_board.fen()

            if new_fen not in visited:
                # Notify UI about this exploration
                if callback:
                    callback(new_fen, move.uci(), result.nodes_explored)

                new_g = g + 1
                new_h = chess_heuristic(new_board, solving_color)
                new_f = new_g + new_h

                counter += 1
                heapq.heappush(
                    open_set,
                    (new_f, counter, new_fen, move_history + [move.uci()])
                )

    # Search exhausted without finding mate
    result.time_taken = time.time() - start_time
    return result


# ---------------------------------------------------------------------------
# BFS Solver (for comparison)
# ---------------------------------------------------------------------------
def bfs_solve(
    board: chess.Board,
    solving_color: chess.Color,
    max_depth: int = 6,
    max_nodes: int = 50000,
    callback: Optional[Callable] = None,
    stop_event: Optional[threading.Event] = None,
) -> SearchResult:
    """
    Breadth-first search for checkmate. Explores all states at depth d
    before moving to depth d+1. No heuristic guidance.

    Parameters:
      board         : Starting board position
      solving_color : The side trying to deliver checkmate
      max_depth     : Maximum search depth (half-moves)
      callback      : fn(board_fen, move_uci, nodes) called per expansion
      stop_event    : Threading event to cancel the search early

    Returns:
      SearchResult with solution details
    """
    result = SearchResult(algorithm="BFS")
    start_time = time.time()

    start_fen = board.fen()
    # Queue entries: (fen, [list of UCI move strings])
    queue = deque([(start_fen, [])])
    visited = set([start_fen])

    while queue:
        if stop_event and stop_event.is_set():
            break
        if result.nodes_explored >= max_nodes:
            break

        fen, move_history = queue.popleft()
        result.nodes_explored += 1

        current = chess.Board(fen)

        # --- Goal test ---
        if current.is_checkmate() and current.turn != solving_color:
            result.found = True
            result.solution_moves = move_history
            result.path_cost = len(move_history)
            result.time_taken = time.time() - start_time
            return result

        # --- Depth limit ---
        g = len(move_history)
        if g >= max_depth:
            continue

        # --- Expand ---
        for move in current.legal_moves:
            new_board = current.copy()
            new_board.push(move)
            new_fen = new_board.fen()

            if new_fen not in visited:
                visited.add(new_fen)

                if callback:
                    callback(new_fen, move.uci(), result.nodes_explored)

                queue.append((new_fen, move_history + [move.uci()]))

    result.time_taken = time.time() - start_time
    return result


# ---------------------------------------------------------------------------
# Threaded solver runner
# ---------------------------------------------------------------------------
class SolverThread(threading.Thread):
    """
    Runs A* and then BFS in a background thread.
    Communicates exploration steps to the UI via a callback.

    Usage:
        solver = SolverThread(puzzle, on_explore=my_callback)
        solver.start()
        # ... later ...
        result_astar, result_bfs = solver.astar_result, solver.bfs_result
    """

    def __init__(self, puzzle, on_explore=None):
        super().__init__(daemon=True)
        self.puzzle = puzzle
        self.on_explore = on_explore    # fn(algorithm, fen, move_uci, nodes)

        self.astar_result: Optional[SearchResult] = None
        self.bfs_result: Optional[SearchResult] = None
        self.phase = "idle"             # "astar", "bfs", "done"
        self.stop_event = threading.Event()
        self.finished = False

    def _astar_callback(self, fen, move_uci, nodes):
        """Relay A* exploration to the UI."""
        if self.on_explore:
            self.on_explore("A*", fen, move_uci, nodes)
        # Small delay so the UI can animate (adjustable)
        time.sleep(0.005)

    def _bfs_callback(self, fen, move_uci, nodes):
        """Relay BFS exploration to the UI."""
        if self.on_explore:
            self.on_explore("BFS", fen, move_uci, nodes)
        time.sleep(0.002)

    def run(self):
        """Execute A* then BFS on the puzzle."""
        board = self.puzzle.get_board()
        color = self.puzzle.solving_color
        depth = self.puzzle.mate_in * 2  # half-moves needed

        # --- Phase 1: A* Search ---
        self.phase = "astar"
        self.astar_result = astar_solve(
            board.copy(), color, max_depth=depth,
            callback=self._astar_callback,
            stop_event=self.stop_event,
        )

        if self.stop_event.is_set():
            self.finished = True
            return

        # Brief pause between algorithms
        time.sleep(0.5)

        # --- Phase 2: BFS Search ---
        self.phase = "bfs"
        self.bfs_result = bfs_solve(
            board.copy(), color, max_depth=depth,
            callback=self._bfs_callback,
            stop_event=self.stop_event,
        )

        self.phase = "done"
        self.finished = True

    def cancel(self):
        """Signal the solver to stop."""
        self.stop_event.set()


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Simple test: Scholar's mate position
    # After 1.e4 e5 2.Qh5 Nc6 3.Bc4 Nf6?? → 4.Qxf7# is mate in 1
    test_board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4")
    print("Board:")
    print(test_board)
    print()

    print("--- A* Search ---")
    r1 = astar_solve(test_board, chess.WHITE, max_depth=4)
    print(f"  Found: {r1.found}")
    print(f"  Nodes: {r1.nodes_explored}")
    print(f"  Time:  {r1.time_taken:.4f}s")
    print(f"  Moves: {r1.solution_moves}")
    print()

    print("--- BFS Search ---")
    r2 = bfs_solve(test_board, chess.WHITE, max_depth=4)
    print(f"  Found: {r2.found}")
    print(f"  Nodes: {r2.nodes_explored}")
    print(f"  Time:  {r2.time_taken:.4f}s")
    print(f"  Moves: {r2.solution_moves}")
