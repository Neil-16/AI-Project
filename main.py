"""
main.py - Chess Puzzle Solver with A* vs BFS Visualization
===========================================================
Pygame-based UI that lets users select mate-in-2/3 puzzles,
watch A* search animate through candidates, then compare with BFS.

Run:  pip install python-chess pygame requests
      python main.py
"""

import pygame
import chess
import sys
import threading
import queue
from puzzle_loader import load_puzzles
from solver import SolverThread

# ── Constants ──────────────────────────────────────────────────────────────
SQUARE = 72                       # Square size in pixels
BOARD_PX = SQUARE * 8             # Board width/height
PANEL_W = 380                     # Right panel width
WIN_W = BOARD_PX + PANEL_W
WIN_H = BOARD_PX
FPS = 60

# ── Colors ─────────────────────────────────────────────────────────────────
BG         = (30, 30, 36)
LIGHT_SQ   = (234, 216, 185)
DARK_SQ    = (169, 122, 80)
HL_FROM    = (255, 255, 100, 120)  # move-from highlight
HL_TO      = (100, 255, 100, 120)  # move-to highlight
HL_EXPLORE = (100, 160, 255, 90)   # explored square
PANEL_BG   = (38, 38, 48)
WHITE_C    = (240, 240, 240)
GRAY       = (160, 160, 170)
ACCENT     = (80, 200, 255)
GREEN      = (80, 220, 120)
ORANGE     = (255, 180, 60)
RED        = (255, 90, 90)
BTN_COLOR  = (60, 130, 220)
BTN_HOVER  = (80, 160, 255)
SCROLL_BG  = (50, 50, 60)

# ── Unicode chess pieces ───────────────────────────────────────────────────
PIECE_UNICODE = {
    (chess.KING,   True): "\u2654", (chess.QUEEN,  True): "\u2655",
    (chess.ROOK,   True): "\u2656", (chess.BISHOP, True): "\u2657",
    (chess.KNIGHT, True): "\u2658", (chess.PAWN,   True): "\u2659",
    (chess.KING,   False): "\u265A", (chess.QUEEN,  False): "\u265B",
    (chess.ROOK,   False): "\u265C", (chess.BISHOP, False): "\u265D",
    (chess.KNIGHT, False): "\u265E", (chess.PAWN,   False): "\u265F",
}


# ══════════════════════════════════════════════════════════════════════════
# Application
# ══════════════════════════════════════════════════════════════════════════
class ChessPuzzleApp:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIN_W, WIN_H))
        pygame.display.set_caption("Chess Puzzle Solver — A* vs BFS")
        self.clock = pygame.time.Clock()

        # Fonts
        self.font_piece = pygame.font.SysFont("segoeuisymbol", SQUARE - 10)
        self.font_lg = pygame.font.SysFont("segoeui", 22, bold=True)
        self.font_md = pygame.font.SysFont("segoeui", 17)
        self.font_sm = pygame.font.SysFont("segoeui", 14)

        # Puzzle data
        self.puzzles = load_puzzles()
        self.selected = None          # Current Puzzle object
        self.board = chess.Board()    # Display board

        # UI state: "select", "ready", "solving", "results", "playback"
        self.state = "select"
        self.scroll_offset = 0
        self.hover_idx = -1

        # Solver
        self.solver_thread = None
        self.explore_queue = queue.Queue()
        self.explored_squares = []    # [(from_sq, to_sq, alpha)]
        self.solving_algo = ""
        self.astar_result = None
        self.bfs_result = None

        # Playback
        self.playback_moves = []
        self.playback_idx = 0
        self.playback_timer = 0
        self.playback_board = None

    # ── Main loop ──────────────────────────────────────────────────────
    def run(self):
        while True:
            dt = self.clock.tick(FPS)
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    self._cleanup()
                    return
                self._handle_event(ev)
            self._update(dt)
            self._draw()
            pygame.display.flip()

    def _cleanup(self):
        if self.solver_thread:
            self.solver_thread.cancel()
        pygame.quit()

    # ── Event handling ─────────────────────────────────────────────────
    def _handle_event(self, ev):
        if self.state == "select":
            self._handle_select(ev)
        elif self.state == "ready":
            self._handle_ready(ev)
        elif self.state == "results":
            self._handle_results(ev)

    def _handle_select(self, ev):
        if ev.type == pygame.MOUSEWHEEL:
            self.scroll_offset = max(0, self.scroll_offset - ev.y * 30)
        elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            mx, my = ev.pos
            # Each puzzle row is 52px tall, starting at y=60
            idx = (my - 60 + self.scroll_offset) // 52
            if 0 <= idx < len(self.puzzles) and mx < WIN_W - 20:
                self._select_puzzle(idx)

    def _handle_ready(self, ev):
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            # Check "Solve" button click
            bx, by, bw, bh = self._solve_btn_rect()
            if bx <= ev.pos[0] <= bx + bw and by <= ev.pos[1] <= by + bh:
                self._start_solving()
            # Check "Back" button click
            bx2, by2, bw2, bh2 = self._back_btn_rect()
            if bx2 <= ev.pos[0] <= bx2 + bw2 and by2 <= ev.pos[1] <= by2 + bh2:
                self.state = "select"

    def _handle_results(self, ev):
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
            # "Play Solution" button
            bx, by, bw, bh = self._play_btn_rect()
            if bx <= ev.pos[0] <= bx + bw and by <= ev.pos[1] <= by + bh:
                self._start_playback()
            # "Back" button
            bx2, by2, bw2, bh2 = self._back_btn_rect()
            if bx2 <= ev.pos[0] <= bx2 + bw2 and by2 <= ev.pos[1] <= by2 + bh2:
                self.state = "select"
                self.astar_result = None
                self.bfs_result = None

    # ── Actions ────────────────────────────────────────────────────────
    def _select_puzzle(self, idx):
        self.selected = self.puzzles[idx]
        self.board = self.selected.get_board()
        self.explored_squares.clear()
        self.astar_result = None
        self.bfs_result = None
        self.state = "ready"

    def _start_solving(self):
        self.state = "solving"
        self.explored_squares.clear()
        while not self.explore_queue.empty():
            self.explore_queue.get()

        def on_explore(algo, fen, move_uci, nodes):
            self.explore_queue.put((algo, fen, move_uci, nodes))

        self.solver_thread = SolverThread(self.selected, on_explore=on_explore)
        self.solver_thread.start()

    def _start_playback(self):
        # Play the A* solution on the board
        if self.astar_result and self.astar_result.found:
            self.playback_moves = self.astar_result.solution_moves
        elif self.selected:
            self.playback_moves = self.selected.solution_moves
        else:
            return
        self.playback_board = self.selected.get_board()
        self.board = self.playback_board.copy()
        self.playback_idx = 0
        self.playback_timer = 0
        self.explored_squares.clear()
        self.state = "playback"

    # ── Update ─────────────────────────────────────────────────────────
    def _update(self, dt):
        if self.state == "solving":
            self._update_solving()
        elif self.state == "playback":
            self._update_playback(dt)

    def _update_solving(self):
        # Drain the exploration queue and update highlights
        count = 0
        while not self.explore_queue.empty() and count < 20:
            algo, fen, move_uci, nodes = self.explore_queue.get()
            self.solving_algo = algo
            # Parse the move to get from/to squares
            try:
                m = chess.Move.from_uci(move_uci)
                self.explored_squares.append((m.from_square, m.to_square))
                # Keep only last 30 for visual clarity
                if len(self.explored_squares) > 30:
                    self.explored_squares.pop(0)
            except Exception:
                pass
            count += 1

        # Check if solver finished
        if self.solver_thread and self.solver_thread.finished:
            self.astar_result = self.solver_thread.astar_result
            self.bfs_result = self.solver_thread.bfs_result
            self.board = self.selected.get_board()
            self.explored_squares.clear()
            self.state = "results"

    def _update_playback(self, dt):
        self.playback_timer += dt
        if self.playback_timer >= 1200:  # 1.2s per move
            self.playback_timer = 0
            if self.playback_idx < len(self.playback_moves):
                uci = self.playback_moves[self.playback_idx]
                try:
                    move = chess.Move.from_uci(uci)
                    self.explored_squares = [(move.from_square, move.to_square)]
                    self.playback_board.push(move)
                    self.board = self.playback_board.copy()
                except Exception:
                    pass
                self.playback_idx += 1
            else:
                self.state = "results"

    # ── Drawing ────────────────────────────────────────────────────────
    def _draw(self):
        self.screen.fill(BG)
        if self.state == "select":
            self._draw_select_screen()
        else:
            self._draw_board()
            self._draw_panel()

    # ── Puzzle selection screen ────────────────────────────────────────
    def _draw_select_screen(self):
        # Title
        title = self.font_lg.render("♚ Chess Puzzle Solver — Select a Puzzle", True, ACCENT)
        self.screen.blit(title, (30, 18))
        sub = self.font_sm.render(
            f"{len(self.puzzles)} mate-in-2/3 puzzles loaded  •  Click to select  •  Scroll for more",
            True, GRAY)
        self.screen.blit(sub, (30, 44))

        # Puzzle list (clipped to window)
        clip = pygame.Rect(0, 60, WIN_W, WIN_H - 60)
        self.screen.set_clip(clip)
        mx, my = pygame.mouse.get_pos()

        for i, p in enumerate(self.puzzles):
            y = 60 + i * 52 - self.scroll_offset
            if y > WIN_H or y + 52 < 60:
                continue
            rect = pygame.Rect(15, y + 2, WIN_W - 30, 48)
            hovered = rect.collidepoint(mx, my)
            color = (55, 55, 70) if hovered else (42, 42, 54)
            pygame.draw.rect(self.screen, color, rect, border_radius=6)

            side = "White" if p.solving_color == chess.WHITE else "Black"
            tag = f"Mate in {p.mate_in}"
            line1 = self.font_md.render(
                f"#{i+1}  {p.puzzle_id}   {tag}   ({side} to move)", True, WHITE_C)
            line2 = self.font_sm.render(
                f"Rating: {p.rating}   FEN: {p.board_fen[:40]}…", True, GRAY)
            self.screen.blit(line1, (rect.x + 12, rect.y + 5))
            self.screen.blit(line2, (rect.x + 12, rect.y + 28))

        self.screen.set_clip(None)

        # Scrollbar
        if self.puzzles:
            total_h = len(self.puzzles) * 52
            view_h = WIN_H - 60
            if total_h > view_h:
                bar_h = max(30, int(view_h * view_h / total_h))
                bar_y = 60 + int(self.scroll_offset / total_h * view_h)
                pygame.draw.rect(self.screen, (80, 80, 100),
                                 (WIN_W - 12, bar_y, 8, bar_h), border_radius=4)

    # ── Chess board ────────────────────────────────────────────────────
    def _draw_board(self):
        for sq in chess.SQUARES:
            file = chess.square_file(sq)
            rank = chess.square_rank(sq)
            x = file * SQUARE
            y = (7 - rank) * SQUARE
            color = LIGHT_SQ if (file + rank) % 2 == 0 else DARK_SQ
            pygame.draw.rect(self.screen, color, (x, y, SQUARE, SQUARE))

        # Exploration highlights (semi-transparent overlays)
        hl_surface = pygame.Surface((SQUARE, SQUARE), pygame.SRCALPHA)
        for i, (fsq, tsq) in enumerate(self.explored_squares):
            alpha = max(40, 180 - (len(self.explored_squares) - 1 - i) * 8)
            # Highlight from-square
            ff, fr = chess.square_file(fsq), chess.square_rank(fsq)
            hl_surface.fill((100, 160, 255, alpha // 2))
            self.screen.blit(hl_surface, (ff * SQUARE, (7 - fr) * SQUARE))
            # Highlight to-square
            tf, tr = chess.square_file(tsq), chess.square_rank(tsq)
            hl_surface.fill((100, 255, 130, alpha))
            self.screen.blit(hl_surface, (tf * SQUARE, (7 - tr) * SQUARE))

        # Pieces
        for sq in chess.SQUARES:
            piece = self.board.piece_at(sq)
            if piece:
                file = chess.square_file(sq)
                rank = chess.square_rank(sq)
                x = file * SQUARE
                y = (7 - rank) * SQUARE
                ch = PIECE_UNICODE.get((piece.piece_type, piece.color), "?")
                # Render with shadow for depth
                shadow = self.font_piece.render(ch, True, (0, 0, 0))
                self.screen.blit(shadow, (x + 7, y + 1))
                col = (255, 255, 255) if piece.color == chess.WHITE else (40, 40, 50)
                surf = self.font_piece.render(ch, True, col)
                self.screen.blit(surf, (x + 5, y - 1))

        # File/rank labels
        for i in range(8):
            lbl_f = self.font_sm.render("abcdefgh"[i], True, GRAY)
            self.screen.blit(lbl_f, (i * SQUARE + SQUARE // 2 - 4, BOARD_PX - 16))
            lbl_r = self.font_sm.render(str(8 - i), True, GRAY)
            self.screen.blit(lbl_r, (2, i * SQUARE + 2))

    # ── Right panel ────────────────────────────────────────────────────
    def _draw_panel(self):
        px = BOARD_PX
        pygame.draw.rect(self.screen, PANEL_BG, (px, 0, PANEL_W, WIN_H))
        pygame.draw.line(self.screen, (60, 60, 75), (px, 0), (px, WIN_H), 2)

        if self.state == "ready":
            self._draw_ready_panel(px)
        elif self.state == "solving":
            self._draw_solving_panel(px)
        elif self.state in ("results", "playback"):
            self._draw_results_panel(px)

    def _draw_ready_panel(self, px):
        p = self.selected
        y = 20
        self._panel_text("♚ Puzzle Info", px + 20, y, self.font_lg, ACCENT); y += 35
        side = "White" if p.solving_color == chess.WHITE else "Black"
        self._panel_text(f"ID: {p.puzzle_id}", px + 20, y, self.font_md, WHITE_C); y += 25
        self._panel_text(f"Mate in {p.mate_in}  •  {side} to move", px + 20, y, self.font_md, ORANGE); y += 25
        self._panel_text(f"Rating: {p.rating}", px + 20, y, self.font_md, WHITE_C); y += 25
        self._panel_text(f"Themes: {p.themes}", px + 20, y, self.font_sm, GRAY); y += 40

        self._panel_text("Expected solution:", px + 20, y, self.font_md, WHITE_C); y += 22
        for i, m in enumerate(p.solution_moves):
            self._panel_text(f"  {i+1}. {m}", px + 20, y, self.font_md, GREEN); y += 20
        y += 30

        # Solve button
        self._draw_button(*self._solve_btn_rect(), "▶ Solve with A* + BFS", BTN_COLOR)
        # Back button
        self._draw_button(*self._back_btn_rect(), "← Back to Puzzles", (80, 80, 95))

    def _draw_solving_panel(self, px):
        y = 20
        self._panel_text("⟳ Solving…", px + 20, y, self.font_lg, ACCENT); y += 35
        algo = self.solver_thread.phase.upper() if self.solver_thread else "..."
        self._panel_text(f"Algorithm: {algo}", px + 20, y, self.font_md, ORANGE); y += 28

        # Live node count
        r = None
        if self.solver_thread:
            if self.solver_thread.phase == "astar" and self.solver_thread.astar_result is None:
                r = None  # still running
            elif self.solver_thread.phase == "bfs" and self.solver_thread.bfs_result is None:
                r = self.solver_thread.astar_result

        nodes_astar = "running…"
        nodes_bfs = "waiting…"
        if self.solver_thread and self.solver_thread.astar_result:
            nodes_astar = f"{self.solver_thread.astar_result.nodes_explored} nodes"
        if self.solver_thread and self.solver_thread.bfs_result:
            nodes_bfs = f"{self.solver_thread.bfs_result.nodes_explored} nodes"

        self._panel_text(f"A* nodes: {nodes_astar}", px + 20, y, self.font_md, WHITE_C); y += 22
        self._panel_text(f"BFS nodes: {nodes_bfs}", px + 20, y, self.font_md, WHITE_C); y += 40

        # Animated dots
        dots = "." * ((pygame.time.get_ticks() // 400) % 4)
        self._panel_text(f"Searching{dots}", px + 20, y, self.font_md, GRAY)

    def _draw_results_panel(self, px):
        y = 15
        self._panel_text("✓ Results", px + 20, y, self.font_lg, GREEN); y += 35

        for label, res, col in [("A* Search", self.astar_result, ACCENT),
                                 ("BFS Search", self.bfs_result, ORANGE)]:
            self._panel_text(f"━━ {label} ━━", px + 20, y, self.font_md, col); y += 24
            if res:
                status = "✓ Mate found!" if res.found else "✗ No mate found"
                sc = GREEN if res.found else RED
                self._panel_text(status, px + 20, y, self.font_md, sc); y += 22
                self._panel_text(f"Nodes explored: {res.nodes_explored}", px + 20, y, self.font_md, WHITE_C); y += 20
                self._panel_text(f"Time taken: {res.time_taken:.4f}s", px + 20, y, self.font_md, WHITE_C); y += 20
                self._panel_text(f"Path cost: {res.path_cost} half-moves", px + 20, y, self.font_md, WHITE_C); y += 22
                if res.solution_moves:
                    self._panel_text("Moves: " + " → ".join(res.solution_moves),
                                     px + 20, y, self.font_sm, GRAY); y += 20
            else:
                self._panel_text("(not run)", px + 20, y, self.font_md, GRAY); y += 20
            y += 15

        # Comparison summary
        if self.astar_result and self.bfs_result:
            y += 5
            self._panel_text("━━ Comparison ━━", px + 20, y, self.font_md, WHITE_C); y += 24
            a_n = self.astar_result.nodes_explored
            b_n = self.bfs_result.nodes_explored
            if b_n > 0:
                ratio = b_n / max(a_n, 1)
                self._panel_text(f"BFS explored {ratio:.1f}x more nodes than A*",
                                 px + 20, y, self.font_md, ACCENT); y += 22
            a_t = self.astar_result.time_taken
            b_t = self.bfs_result.time_taken
            if a_t > 0:
                speedup = b_t / max(a_t, 0.0001)
                self._panel_text(f"A* was {speedup:.1f}x faster",
                                 px + 20, y, self.font_md, GREEN); y += 22

        y += 10
        # Play solution button
        if self.state == "results":
            self._draw_button(*self._play_btn_rect(), "▶ Play Solution", GREEN)
            self._draw_button(*self._back_btn_rect(), "← Back to Puzzles", (80, 80, 95))

        if self.state == "playback":
            step = min(self.playback_idx, len(self.playback_moves))
            self._panel_text(
                f"Playing move {step}/{len(self.playback_moves)}…",
                px + 20, WIN_H - 50, self.font_md, ORANGE)

    # ── UI helpers ─────────────────────────────────────────────────────
    def _panel_text(self, text, x, y, font, color):
        surf = font.render(text, True, color)
        self.screen.blit(surf, (x, y))

    def _draw_button(self, bx, by, bw, bh, text, color):
        mx, my = pygame.mouse.get_pos()
        hovered = bx <= mx <= bx + bw and by <= my <= by + bh
        c = tuple(min(v + 30, 255) for v in color) if hovered else color
        pygame.draw.rect(self.screen, c, (bx, by, bw, bh), border_radius=8)
        lbl = self.font_md.render(text, True, WHITE_C)
        self.screen.blit(lbl, (bx + (bw - lbl.get_width()) // 2,
                               by + (bh - lbl.get_height()) // 2))

    def _solve_btn_rect(self):
        return (BOARD_PX + 30, WIN_H - 120, PANEL_W - 60, 42)

    def _play_btn_rect(self):
        return (BOARD_PX + 30, WIN_H - 120, PANEL_W - 60, 42)

    def _back_btn_rect(self):
        return (BOARD_PX + 30, WIN_H - 65, PANEL_W - 60, 38)


# ══════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 55)
    print("  Chess Puzzle Solver — A* vs BFS Comparison")
    print("=" * 55)
    app = ChessPuzzleApp()
    app.run()
