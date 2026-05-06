"""Pygame-based real-time intersection simulator."""

import math
import random
import sys
from typing import Dict, List, Optional, Tuple

import pygame


# ---------------------------------------------------------------------------
# Colours
# ---------------------------------------------------------------------------
BG = (30, 30, 30)
ROAD = (60, 60, 60)
LANE_MARK = (200, 200, 200)
CROSSWALK = (220, 220, 220)
CAR_COLOURS = [(220, 80, 80), (80, 200, 80), (80, 120, 220),
               (220, 200, 60), (180, 100, 220), (60, 200, 200)]
RED_LIGHT = (220, 40, 40)
YELLOW_LIGHT = (220, 200, 40)
GREEN_LIGHT = (40, 200, 80)
OFF_LIGHT = (50, 50, 50)
PANEL_BG = (20, 20, 45)
WHITE = (255, 255, 255)
GRAY = (150, 150, 150)
DARK = (15, 15, 15)


# ---------------------------------------------------------------------------
# Vehicle sprite
# ---------------------------------------------------------------------------
class Vehicle:
    WIDTH = 16
    HEIGHT = 28

    def __init__(self, lane: str, screen_w: int, screen_h: int):
        self.lane = lane
        self.colour = random.choice(CAR_COLOURS)
        cx, cy = screen_w // 2, screen_h // 2
        offset = 22  # distance from center line

        if lane == "N":
            self.x = cx + offset
            self.y = -self.HEIGHT
            self.dx, self.dy = 0, 1
        elif lane == "S":
            self.x = cx - offset
            self.y = screen_h + self.HEIGHT
            self.dx, self.dy = 0, -1
        elif lane == "E":
            self.x = -self.HEIGHT
            self.y = cy + offset
            self.dx, self.dy = 1, 0
        else:  # W
            self.x = screen_w + self.HEIGHT
            self.y = cy - offset
            self.dx, self.dy = -1, 0

        self.stopped = False

    def update(self, speed: float, signal: str, screen_w: int, screen_h: int) -> bool:
        """Return False when the vehicle has left the screen."""
        cx, cy = screen_w // 2, screen_h // 2
        stop_line = 60  # pixels from center

        if signal in ("red", "clearance", "yellow"):
            # Stop before intersection
            if self.lane == "N" and self.dy > 0 and cy - self.y < stop_line:
                self.stopped = True
            elif self.lane == "S" and self.dy < 0 and self.y - cy < stop_line:
                self.stopped = True
            elif self.lane == "E" and self.dx > 0 and cx - self.x < stop_line:
                self.stopped = True
            elif self.lane == "W" and self.dx < 0 and self.x - cx < stop_line:
                self.stopped = True

        if signal == "green":
            self.stopped = False

        if not self.stopped:
            self.x += self.dx * speed
            self.y += self.dy * speed

        return (
            -200 <= self.x <= screen_w + 200
            and -200 <= self.y <= screen_h + 200
        )

    def draw(self, surface: pygame.Surface) -> None:
        if self.dx == 0:  # vertical travel
            rect = pygame.Rect(self.x - self.WIDTH // 2,
                               self.y - self.HEIGHT // 2,
                               self.WIDTH, self.HEIGHT)
        else:              # horizontal travel
            rect = pygame.Rect(self.x - self.HEIGHT // 2,
                               self.y - self.WIDTH // 2,
                               self.HEIGHT, self.WIDTH)
        pygame.draw.rect(surface, self.colour, rect, border_radius=3)
        pygame.draw.rect(surface, DARK, rect, 1, border_radius=3)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------
class IntersectionSimulation:
    PANEL_W = 260

    def __init__(self, config: dict):
        sim_cfg = config.get("simulation", {})
        self.fps: int = sim_cfg.get("fps", 30)
        self.screen_w: int = sim_cfg.get("width", 900)
        self.screen_h: int = sim_cfg.get("height", 700)
        self.vehicle_speed: float = sim_cfg.get("vehicle_speed", 3)
        self.spawn_interval: int = sim_cfg.get("spawn_interval", 60)

        pygame.init()
        pygame.display.set_caption("AI Traffic Management System")
        self.screen = pygame.display.set_mode((self.screen_w, self.screen_h))
        self.clock = pygame.time.Clock()
        self.font_sm = pygame.font.SysFont("consolas", 13)
        self.font_md = pygame.font.SysFont("consolas", 16, bold=True)
        self.font_lg = pygame.font.SysFont("consolas", 20, bold=True)

        self._vehicles: List[Vehicle] = []
        self._spawn_counters: Dict[str, int] = {"N": 0, "S": 0, "E": 0, "W": 0}
        self._frame: int = 0

        # State set from outside each frame
        self.counts: Dict[str, int] = {"N": 0, "S": 0, "E": 0, "W": 0}
        self.predictions: Dict[str, float] = {"N": 0.0, "S": 0.0, "E": 0.0, "W": 0.0}
        self.signal_state: dict = {}
        self.metrics: dict = {}

    # ------------------------------------------------------------------
    # Main update / render
    # ------------------------------------------------------------------

    def update(self, counts: Dict[str, int], predictions: Dict[str, float],
               signal_state: dict, metrics: dict = None) -> bool:
        """Process events and render one frame. Returns False to quit."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False

        self.counts = counts
        self.predictions = predictions
        self.signal_state = signal_state
        self.metrics = metrics or {}

        self._spawn_vehicles()
        self._update_vehicles()
        self._render()
        self.clock.tick(self.fps)
        self._frame += 1
        return True

    # ------------------------------------------------------------------
    # Spawning
    # ------------------------------------------------------------------

    def _spawn_vehicles(self) -> None:
        signals = self.signal_state.get("signals", {})
        for lane in ("N", "S", "E", "W"):
            demand = self.counts.get(lane, 0)
            interval = max(10, self.spawn_interval - demand * 3)
            self._spawn_counters[lane] += 1
            if self._spawn_counters[lane] >= interval:
                self._spawn_counters[lane] = 0
                self._vehicles.append(Vehicle(lane, self.screen_w, self.screen_h))

    def _update_vehicles(self) -> None:
        signals = self.signal_state.get("signals", {})
        alive = []
        for v in self._vehicles:
            sig = signals.get(v.lane, "red")
            if v.update(self.vehicle_speed, sig, self.screen_w, self.screen_h):
                alive.append(v)
        self._vehicles = alive

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render(self) -> None:
        self.screen.fill(BG)
        self._draw_intersection()
        for v in self._vehicles:
            v.draw(self.screen)
        self._draw_traffic_lights()
        self._draw_panel()
        pygame.display.flip()

    def _draw_intersection(self) -> None:
        cx, cy = self.screen_w // 2, self.screen_h // 2
        road_w = 80

        # Road surfaces
        pygame.draw.rect(self.screen, ROAD,
                         (cx - road_w // 2, 0, road_w, self.screen_h))
        pygame.draw.rect(self.screen, ROAD,
                         (0, cy - road_w // 2, self.screen_w, road_w))

        # Center dashed lane markings (vertical)
        for y in range(0, self.screen_h, 20):
            pygame.draw.line(self.screen, LANE_MARK,
                             (cx, y), (cx, y + 10), 2)
        # Center dashed lane markings (horizontal)
        for x in range(0, self.screen_w, 20):
            pygame.draw.line(self.screen, LANE_MARK,
                             (x, cy), (x + 10, cy), 2)

        # Crosswalks
        cw_size = 40
        cw_stripe = 5
        for i in range(0, cw_size, cw_stripe * 2):
            # North crosswalk
            pygame.draw.rect(self.screen, CROSSWALK,
                             (cx - road_w // 2, cy - road_w // 2 - cw_size + i, road_w, cw_stripe))
            # South crosswalk
            pygame.draw.rect(self.screen, CROSSWALK,
                             (cx - road_w // 2, cy + road_w // 2 + i, road_w, cw_stripe))
            # East crosswalk
            pygame.draw.rect(self.screen, CROSSWALK,
                             (cx + road_w // 2 + i, cy - road_w // 2, cw_stripe, road_w))
            # West crosswalk
            pygame.draw.rect(self.screen, CROSSWALK,
                             (cx - road_w // 2 - cw_size + i, cy - road_w // 2, cw_stripe, road_w))

    def _draw_traffic_lights(self) -> None:
        signals = self.signal_state.get("signals", {})
        cx, cy = self.screen_w // 2, self.screen_h // 2
        r = 10
        pad = 50

        positions = {
            "N": (cx + 55, cy - pad),
            "S": (cx - 55, cy + pad),
            "E": (cx + pad, cy + 55),
            "W": (cx - pad, cy - 55),
        }

        for lane, pos in positions.items():
            sig = signals.get(lane, "red")
            colour = (GREEN_LIGHT if sig == "green"
                      else YELLOW_LIGHT if sig == "yellow"
                      else RED_LIGHT)
            pygame.draw.circle(self.screen, (40, 40, 40), pos, r + 4)
            pygame.draw.circle(self.screen, colour, pos, r)

    def _draw_panel(self) -> None:
        panel_rect = pygame.Rect(self.screen_w - self.PANEL_W, 0,
                                 self.PANEL_W, self.screen_h)
        pygame.draw.rect(self.screen, PANEL_BG, panel_rect)
        pygame.draw.line(self.screen, GRAY,
                         (self.screen_w - self.PANEL_W, 0),
                         (self.screen_w - self.PANEL_W, self.screen_h), 2)

        x = self.screen_w - self.PANEL_W + 10
        y = 15

        def text(msg, font=None, colour=WHITE):
            nonlocal y
            surf = (font or self.font_sm).render(msg, True, colour)
            self.screen.blit(surf, (x, y))
            y += surf.get_height() + 4

        text("AI TRAFFIC SYSTEM", self.font_lg, (100, 220, 255))
        y += 6
        pygame.draw.line(self.screen, GRAY,
                         (x, y), (self.screen_w - 10, y), 1)
        y += 8

        # Signal state
        state = self.signal_state
        if state:
            active = state.get("phase", "—")
            stage = state.get("stage", "—")
            remaining = state.get("remaining", 0)
            text(f"Active Phase : {active}", self.font_md, (200, 255, 200))
            text(f"Stage        : {stage.upper()}")
            text(f"Remaining    : {remaining:.1f}s")
            text(f"Cycle #      : {state.get('cycle', 0)}")

        y += 10
        pygame.draw.line(self.screen, GRAY,
                         (x, y), (self.screen_w - 10, y), 1)
        y += 8

        text("LANE  COUNT  PRED", self.font_md, (255, 220, 100))
        signals = state.get("signals", {})
        for lane in ("N", "S", "E", "W"):
            sig = signals.get(lane, "red")
            light_col = (GREEN_LIGHT if sig == "green"
                         else YELLOW_LIGHT if sig == "yellow"
                         else RED_LIGHT)
            cnt = self.counts.get(lane, 0)
            pred = self.predictions.get(lane, 0.0)
            row = f"  {lane}     {cnt:3d}   {pred:5.1f}"
            text(row, colour=light_col)

        y += 10
        pygame.draw.line(self.screen, GRAY,
                         (x, y), (self.screen_w - 10, y), 1)
        y += 8

        text("METRICS", self.font_md, (255, 180, 100))
        for k, v in self.metrics.items():
            if isinstance(v, float):
                text(f"  {k}: {v:.2f}")
            else:
                text(f"  {k}: {v}")

        # FPS
        fps = self.clock.get_fps()
        fps_surf = self.font_sm.render(f"FPS: {fps:.0f}", True, GRAY)
        self.screen.blit(fps_surf, (x, self.screen_h - 20))

    def quit(self) -> None:
        pygame.quit()
