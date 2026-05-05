"""Generate and verify puzzle positions for the fallback dataset."""
import chess
from solver import astar_solve

candidates = [
    ('Arabian mate', '7k/5R1p/8/8/8/8/8/4K1N1 b - - 0 1', 'h8g8', 'mateIn2'),
    ('Corridor mate', '6k1/5ppp/6N1/8/8/8/8/4K2R b - - 0 1', 'g8h8', 'mateIn2'),
    ('Hook mate', '5rk1/5p1p/5NpQ/8/8/8/8/6K1 b - - 0 1', 'f8e8', 'mateIn2'),
    ('Greco mate', '5rk1/5Npp/8/8/8/8/1B3PPP/6K1 b - - 0 1', 'f8f7', 'mateIn2'),
    ('Opera mate', '3k4/8/3K4/8/8/8/8/R7 b - - 0 1', 'd8e8', 'mateIn2'),
    ('2Q mate', '6k1/8/8/8/8/8/8/Q3QK2 b - - 0 1', 'g8h8', 'mateIn2'),
    ('Q+R battery', '6k1/5ppp/8/8/8/8/5PPP/3QR1K1 b - - 0 1', 'g8h8', 'mateIn2'),
    ('Reti mate', '6k1/5pBp/8/8/8/8/5P1P/R5K1 b - - 0 1', 'g8h8', 'mateIn2'),
    ('Pillsbury', '5rk1/5ppp/8/8/1B6/8/8/RR4K1 b - - 0 1', 'f8e8', 'mateIn2'),
    ('Dovetail', '3k4/3P4/3K4/8/8/8/8/5Q2 b - - 0 1', 'd8c8', 'mateIn2'),
    ('Epaulette', '3qk3/4P3/4K3/8/8/8/8/7Q b - - 0 1', 'd8c7', 'mateIn2'),
    ('Support mate', '6k1/5pRp/8/6K1/8/8/8/8 b - - 0 1', 'g8h8', 'mateIn2'),
    ('Ladder mate', '7k/R7/1R6/8/8/8/8/6K1 b - - 0 1', 'h8g8', 'mateIn2'),
    ('Damiano Q', '5rk1/4Qppp/8/8/8/8/5PPP/5BK1 b - - 0 1', 'f8e8', 'mateIn2'),
    ('R+B mate', '5k2/8/5K2/8/8/8/8/R4B2 b - - 0 1', 'f8g8', 'mateIn2'),
    ('Q vs pawns', '6k1/5pp1/6p1/8/8/8/8/3Q2K1 b - - 0 1', 'g8h8', 'mateIn2'),
    ('Anastasia', '1k6/1P6/1K6/8/8/8/8/7R b - - 0 1', 'b8a8', 'mateIn2'),
    ('QN combo', '3k4/8/3NK3/8/8/8/8/7Q b - - 0 1', 'd8e8', 'mateIn2'),
    ('Boden mate', '2k5/pp6/8/8/8/8/8/2B1KB2 b - - 0 1', 'c8d8', 'mateIn2'),
    ('QR corner', 'k7/8/1K6/8/8/8/8/R6Q b - - 0 1', 'a8b8', 'mateIn2'),
    ('Two R rank', '6k1/8/8/8/8/8/8/RR4K1 b - - 0 1', 'g8f8', 'mateIn2'),
    ('R+K edge', '8/8/8/8/8/8/1k6/KR6 b - - 0 1', 'b2a3', 'mateIn2'),
    ('Back rank Q', 'r3k2r/5ppp/8/8/8/8/5PPP/3QR1K1 b kq - 0 1', 'a8b8', 'mateIn2'),
    ('Dis check', '3k4/8/3K4/8/8/8/8/4R2B b - - 0 1', 'd8c8', 'mateIn2'),
    ('Q fork', '4k3/8/4K3/8/8/8/8/Q7 b - - 0 1', 'e8f8', 'mateIn2'),
    ('RN mate', '5k2/8/4NK2/8/8/8/8/7R b - - 0 1', 'f8g8', 'mateIn2'),
    ('BB mate', '7k/8/5K1B/8/8/8/8/6B1 b - - 0 1', 'h8g8', 'mateIn2'),
    # From first batch (already verified)
    ('Back rank 2R', '5rk1/5ppp/8/8/8/8/8/RR4K1 b - - 0 1', 'f8e8', 'mateIn2'),
    ('Smothered N', 'r4rk1/5Npp/8/8/8/8/Q4PPP/5RK1 b - - 0 1', 'a8b8', 'mateIn2'),
    ('Q+B diag', '4k3/8/8/8/8/5B2/8/3QK3 b - - 0 1', 'e8f8', 'mateIn2'),
    ('Staircase', '6k1/8/8/8/8/8/8/RR4K1 b - - 0 1', 'g8f8', 'mateIn2'),
]

print('Verifying all candidates...\n')
valid = []
for desc, fen, setup, theme in candidates:
    try:
        board = chess.Board(fen)
        move = chess.Move.from_uci(setup)
        if move not in board.legal_moves:
            print(f'  SKIP {desc}: {setup} not legal in {fen}')
            continue
        board.push(move)
        solving_color = board.turn
        result = astar_solve(board.copy(), solving_color, max_depth=4, max_nodes=20000)
        if result.found:
            sol = result.solution_moves
            print(f'  OK   {desc}: {sol} ({result.nodes_explored} nodes)')
            all_moves = setup + ' ' + ' '.join(sol)
            valid.append((desc, fen, all_moves, theme))
        else:
            print(f'  FAIL {desc}: ({result.nodes_explored} nodes explored)')
    except Exception as e:
        print(f'  ERR  {desc}: {e}')

print(f'\n=== {len(valid)} verified puzzles ===\n')

# Output as CSV for embedding
print('--- CSV DATA ---')
for i, (desc, fen, moves, theme) in enumerate(valid, 1):
    pid = f'VP{i:03d}'
    print(f'{pid},{fen},{moves},1200,,,,{theme} short,,')
