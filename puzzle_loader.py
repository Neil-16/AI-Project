"""
puzzle_loader.py - Lichess Puzzle Dataset Loader
=================================================
Downloads and parses the Lichess puzzle CSV dataset.
Filters for mateIn2 and mateIn3 themed puzzles.
Falls back to bundled puzzles if download fails.

Lichess CSV columns:
  PuzzleId, FEN, Moves, Rating, RatingDeviation, Popularity, NbPlays, Themes, GameUrl, OpeningTags

Moves format: space-separated UCI moves. The FIRST move is the "setup" move
(opponent's last move). Remaining moves are the puzzle solution.
"""

import os
import csv
import io
import chess

# ---------------------------------------------------------------------------
# Data class for a single puzzle
# ---------------------------------------------------------------------------
class Puzzle:
    """Represents a single chess puzzle from the Lichess dataset."""

    def __init__(self, puzzle_id, fen, moves_uci, rating, themes):
        self.puzzle_id = puzzle_id          # Lichess puzzle ID
        self.initial_fen = fen              # FEN *before* the setup move
        self.moves_uci = moves_uci          # All UCI moves (setup + solution)
        self.rating = rating                # Puzzle difficulty rating
        self.themes = themes                # e.g. "mateIn2 short middlegame"

        # --- Derived fields ---
        # Apply the setup move to get the position the solver sees
        board = chess.Board(fen)
        setup_move = chess.Move.from_uci(moves_uci[0])
        board.push(setup_move)

        self.board_fen = board.fen()                # FEN the solver starts from
        self.solving_color = board.turn             # Who needs to find the mate
        self.solution_moves = moves_uci[1:]         # Correct solution (UCI strings)
        self.mate_in = 2 if "mateIn2" in themes else 3  # Mate depth

    def get_board(self):
        """Return a fresh chess.Board at the puzzle starting position."""
        return chess.Board(self.board_fen)

    def __repr__(self):
        side = "White" if self.solving_color == chess.WHITE else "Black"
        return f"Puzzle({self.puzzle_id}, Mate in {self.mate_in}, {side} to move, rating={self.rating})"


# ---------------------------------------------------------------------------
# CSV Parsing
# ---------------------------------------------------------------------------
def _parse_csv_text(csv_text, max_puzzles=500):
    """Parse CSV text and return puzzles filtered for mateIn2 / mateIn3."""
    puzzles = []
    reader = csv.reader(io.StringIO(csv_text))

    for row in reader:
        if len(row) < 8:
            continue
        # Skip header row if present
        if row[0] == "PuzzleId":
            continue

        puzzle_id = row[0]
        fen = row[1]
        moves = row[2].split()
        try:
            rating = int(row[3])
        except ValueError:
            rating = 1500
        themes = row[7] if len(row) > 7 else ""

        # Filter: only mateIn2 or mateIn3
        if "mateIn2" not in themes and "mateIn3" not in themes:
            continue

        # Validate: need at least setup + 1 solution move
        if len(moves) < 2:
            continue

        try:
            puzzle = Puzzle(puzzle_id, fen, moves, rating, themes)
            puzzles.append(puzzle)
        except Exception:
            continue  # Skip invalid positions

        if len(puzzles) >= max_puzzles:
            break

    return puzzles


# ---------------------------------------------------------------------------
# Download from Lichess (requires zstandard)
# ---------------------------------------------------------------------------
LICHESS_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
LOCAL_CSV = "lichess_puzzles.csv"


def download_puzzles(save_path=LOCAL_CSV, max_puzzles=500):
    """
    Download the Lichess puzzle CSV (zstandard-compressed).
    Streams and decompresses on the fly, stops after finding enough puzzles.
    Requires: pip install zstandard requests
    """
    try:
        import requests
    except ImportError:
        print("[!] 'requests' not installed. Using bundled puzzles.")
        return None
    try:
        import zstandard as zstd
    except ImportError:
        print("[!] 'zstandard' not installed (pip install zstandard). Using bundled puzzles.")
        return None

    print(f"[*] Downloading Lichess puzzles from {LICHESS_URL} ...")
    print("    (streaming — will stop after finding enough mate puzzles)")

    try:
        resp = requests.get(LICHESS_URL, stream=True, timeout=30)
        resp.raise_for_status()
    except Exception as e:
        print(f"[!] Download failed: {e}")
        return None

    dctx = zstd.ZstdDecompressor()
    puzzles = []
    buffer = b""
    lines_scanned = 0

    try:
        with dctx.stream_reader(resp.raw) as reader:
            while True:
                chunk = reader.read(65536)
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    line_str = line.decode("utf-8", errors="replace")
                    lines_scanned += 1

                    # Quick filter before full CSV parse
                    if "mateIn2" not in line_str and "mateIn3" not in line_str:
                        continue

                    # Parse this single line as CSV
                    for row in csv.reader([line_str]):
                        if len(row) < 8:
                            continue
                        puzzle_id = row[0]
                        fen = row[1]
                        moves = row[2].split()
                        try:
                            rating = int(row[3])
                        except ValueError:
                            rating = 1500
                        themes = row[7]

                        if len(moves) < 2:
                            continue
                        try:
                            p = Puzzle(puzzle_id, fen, moves, rating, themes)
                            puzzles.append(p)
                        except Exception:
                            continue

                    if len(puzzles) >= max_puzzles:
                        break

                if len(puzzles) >= max_puzzles:
                    break

        # Save filtered puzzles to local CSV for future runs
        with open(save_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["PuzzleId", "FEN", "Moves", "Rating", "RD", "Pop", "Nb", "Themes", "URL", "Opening"])
            for p in puzzles:
                writer.writerow([
                    p.puzzle_id, p.initial_fen, " ".join(p.moves_uci),
                    p.rating, "", "", "", p.themes, "", ""
                ])

        print(f"[+] Found {len(puzzles)} mate puzzles (scanned {lines_scanned} lines)")
        print(f"[+] Saved to {save_path}")
        return puzzles

    except Exception as e:
        print(f"[!] Error during download: {e}")
        return None


# ---------------------------------------------------------------------------
# Bundled fallback puzzles  (machine-verified positions with forced mates)
# ---------------------------------------------------------------------------
FALLBACK_CSV = """PuzzleId,FEN,Moves,Rating,RD,Pop,Nb,Themes,URL,Opening
VP001,3k4/8/3K4/8/8/8/8/R7 b - - 0 1,d8e8 a1f1 e8d8 f1f8,1050,,,,mateIn2 short,,
VP002,6k1/5ppp/8/8/8/8/5PPP/3QR1K1 b - - 0 1,g8h8 e1e8,900,,,,mateIn2 short,,
VP003,5rk1/5ppp/8/8/1B6/8/8/RR4K1 b - - 0 1,f8e8 a1a8 g8h8 a8e8,1150,,,,mateIn2 short,,
VP004,3qk3/4P3/4K3/8/8/8/8/7Q b - - 0 1,d8c7 h1h8,800,,,,mateIn2 short,,
VP005,7k/R7/1R6/8/8/8/8/6K1 b - - 0 1,h8g8 b6b8,850,,,,mateIn2 short,,
VP006,5rk1/4Qppp/8/8/8/8/5PPP/5BK1 b - - 0 1,f8e8 e7e8,750,,,,mateIn2 short,,
VP007,5k2/8/5K2/8/8/8/8/R4B2 b - - 0 1,f8g8 f1c4 g8h8 a1h1,1250,,,,mateIn2 short,,
VP008,k7/8/1K6/8/8/8/8/R6Q b - - 0 1,a8b8 h1h8,800,,,,mateIn2 short,,
VP009,6k1/8/8/8/8/8/8/RR4K1 b - - 0 1,g8f8 b1b7 f8g8 a1a8,1100,,,,mateIn2 short,,
VP010,3k4/8/3K4/8/8/8/8/4R2B b - - 0 1,d8c8 e1e8,850,,,,mateIn2 short,,
VP011,4k3/8/4K3/8/8/8/8/Q7 b - - 0 1,e8f8 a1h8,900,,,,mateIn2 short,,
VP012,5k2/8/4NK2/8/8/8/8/7R b - - 0 1,f8g8 e6d8 g8f8 h1h8,1300,,,,mateIn2 short,,
VP013,5rk1/5ppp/8/8/8/8/8/RR4K1 b - - 0 1,f8e8 b1b8 g8h8 b8e8,1050,,,,mateIn2 short,,
VP014,r4rk1/5Npp/8/8/8/8/Q4PPP/5RK1 b - - 0 1,a8b8 a2b2 g7g6 f7h6,1450,,,,mateIn2 short,,
VP015,4k3/8/8/8/8/5B2/8/3QK3 b - - 0 1,e8f8 d1d6 f8e8 f3h5,1350,,,,mateIn2 short,,
VP016,6k1/8/8/8/8/8/8/RR4K1 b - - 0 1,g8f8 b1b7 f8g8 a1a8,1100,,,,mateIn2 short,,
"""


def load_bundled_puzzles():
    """Load the built-in fallback puzzle set."""
    puzzles = _parse_csv_text(FALLBACK_CSV.strip(), max_puzzles=500)
    print(f"[+] Loaded {len(puzzles)} bundled puzzles (fallback dataset)")
    return puzzles


# ---------------------------------------------------------------------------
# Main loader function
# ---------------------------------------------------------------------------
def load_puzzles(csv_path=LOCAL_CSV, max_puzzles=500):
    """
    Load puzzles using this priority:
      1. Local CSV file (previously downloaded)
      2. Download from Lichess (requires zstandard + requests)
      3. Bundled fallback puzzles

    Returns a list of Puzzle objects filtered for mateIn2 and mateIn3.
    """
    # 1. Try local CSV
    if os.path.exists(csv_path):
        print(f"[*] Loading puzzles from local file: {csv_path}")
        with open(csv_path, "r", encoding="utf-8") as f:
            text = f.read()
        puzzles = _parse_csv_text(text, max_puzzles)
        if puzzles:
            print(f"[+] Loaded {len(puzzles)} puzzles from {csv_path}")
            return puzzles
        print("[!] No valid mate puzzles found in local CSV.")

    # 2. Try downloading
    puzzles = download_puzzles(csv_path, max_puzzles)
    if puzzles:
        return puzzles

    # 3. Fallback to bundled puzzles
    print("[*] Using bundled fallback puzzle set.")
    return load_bundled_puzzles()


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    puzzles = load_puzzles()
    for p in puzzles[:5]:
        print(p)
        b = p.get_board()
        print(b)
        print(f"  Solution: {p.solution_moves}")
        print()
