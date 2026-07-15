#!/usr/bin/env python3
import argparse
import json
import math
import queue
import random
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path

import serial


WIDTH = 920
HEIGHT = 520
GROUND_Y = 410

DOUBLE_MIN = 0.18
DOUBLE_MAX = 0.70
SINGLE_TIMEOUT = 0.75
SECRET_MIN_GAP = 0.75
SECRET_MAX_GAP = 1.45
BASE_SPEED = 1.65
STEP_BOOST = 1.9
COIN_RADIUS = 13
BARRIER_WIDTH = 34
BARRIER_HEIGHT = 54
PIT_WIDTH = 44
MAX_HEALTH = 3
POWER_COST = 100


class SerialReader(threading.Thread):
    def __init__(self, port, baud, actions, status, commands, telemetry):
        super().__init__(daemon=True)
        self.port = port
        self.baud = baud
        self.actions = actions
        self.status = status
        self.commands = commands
        self.telemetry = telemetry
        self.running = True

    def handle_line(self, line):
        if line:
            self.telemetry.put(("serial", {"line": line, "received_monotonic": time.monotonic()}))
        if line.startswith("action,"):
            parts = line.split(",")
            if len(parts) >= 2 and parts[1] in {"dash", "jump", "shield", "power", "reject"}:
                self.actions.put((parts[1], time.monotonic()))
                self.status.put(line)
        elif line.startswith("result,"):
            fields = line.split(",")
            best = next((x.split("=", 1)[1] for x in fields if x.startswith("best=")), "?")
            confidence = next((x.split("=", 1)[1] for x in fields if x.startswith("confidence=")), "?")
            self.status.put(f"model {best} {confidence}")
        elif line.startswith("knock,"):
            self.status.put("knock detected")
        elif line.startswith("power,"):
            self.status.put("board power active")
        elif line.startswith("decision_wait"):
            self.status.put("warming model window")
        elif line.startswith("ready"):
            self.status.put("board ready")
        elif line.startswith("power_led"):
            self.status.put("board power flash")
        elif line.startswith("inference_us,"):
            pass
        elif line:
            self.status.put(line[:48])

    def run(self):
        while self.running:
            try:
                with serial.Serial(self.port, self.baud, timeout=0.05) as ser:
                    time.sleep(2.0)
                    ser.reset_input_buffer()
                    self.status.put(f"connected {self.port}")
                    while self.running:
                        try:
                            command = self.commands.get_nowait()
                            ser.write(command.encode("ascii"))
                        except queue.Empty:
                            pass
                        line = ser.readline().decode("utf-8", errors="replace").strip()
                        self.handle_line(line)
            except Exception as exc:
                self.status.put(f"serial retry: {exc}")
                time.sleep(1.0)


class Game:
    def __init__(self, root, port, log_dir, seed):
        self.root = root
        self.root.title("KnockKey Dash")
        self.canvas = tk.Canvas(root, width=WIDTH, height=HEIGHT, bg="#101820", highlightthickness=0)
        self.canvas.pack()

        self.actions = queue.Queue()
        self.status = queue.Queue()
        self.commands = queue.Queue()
        self.telemetry = queue.Queue()
        self.session_started = time.monotonic()
        self.seed = seed
        self.spawn_rng = random.Random(seed)
        self.effect_rng = random.Random(seed ^ 0x5A17)
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = log_dir / f"knock_game_{stamp}.jsonl"
        self.log_file = self.log_path.open("w", buffering=1)
        self.reader = SerialReader(port, 115200, self.actions, self.status, self.commands, self.telemetry)
        self.reader.start()

        self.player_x = 80
        self.player_y = GROUND_Y
        self.vy = 0.0
        self.distance = 0.0
        self.score = 0
        self.streak = 0
        self.coins = 0
        self.enemies = 0
        self.health = MAX_HEALTH
        self.power_meter = 0
        self.power = 0.0
        self.shield = 0.0
        self.power_flash = 0
        self.step_flash = 0
        self.step_charge = 0.0
        self.stab_timer = 0.0
        self.invulnerable = 0.0
        self.items = []
        self.particles = []
        self.popups = []
        self.shake = 0.0
        self.frame = 0
        self.next_item = 7
        self.spawn_index = 0
        self.last_time = time.monotonic()
        self.last_snapshot = self.last_time
        self.message = "Jump pits. Shield or dash incoming enemies."
        self.board_status = "connecting..."
        self.log_event("session_start", port=port, seed=seed, model="int8_sequence_softmax_augmented")
        self.ensure_items()

        self.bind_keys()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.tick()

    def bind_keys(self):
        self.root.bind("<space>", lambda _: self.actions.put(("jump", time.monotonic())))
        self.root.bind("<Up>", lambda _: self.actions.put(("dash", time.monotonic())))
        self.root.bind("s", lambda _: self.actions.put(("shield", time.monotonic())))
        self.root.bind("p", lambda _: self.actions.put(("power", time.monotonic())))

    def close(self):
        self.log_event("session_end")
        self.reader.running = False
        self.log_file.close()
        self.root.destroy()

    def log_event(self, event, **details):
        record = {
            "event": event,
            "elapsed_s": round(time.monotonic() - self.session_started, 4),
            "distance": round(getattr(self, "distance", 0.0), 3),
            "score": getattr(self, "score", 0),
            "health": getattr(self, "health", MAX_HEALTH),
            "power_meter": getattr(self, "power_meter", 0),
            **details,
        }
        self.log_file.write(json.dumps(record, separators=(",", ":")) + "\n")

    def nearby_items(self):
        nearby = []
        for item in self.items:
            delta = item["pos"] - self.distance
            if -2.0 <= delta <= 12.0 and not item["done"]:
                nearby.append({"type": item["type"], "delta": round(delta, 3), "pos": round(item["pos"], 3)})
        return nearby

    def action_dash(self):
        self.distance += STEP_BOOST
        self.score += 2
        self.step_charge = 0.75
        self.stab_timer = 0.55
        self.step_flash = 12
        self.message = "DASH"
        self.log_event("game_action", action="dash", nearby=self.nearby_items())
        self.emit_particles(self.player_x - 15, self.player_y - 8, "#73d2de", 9)
        self.ensure_items()

    def action_jump(self):
        if self.player_y >= GROUND_Y - 1:
            self.vy = -15.5
            self.message = "JUMP"
            self.log_event("game_action", action="jump", nearby=self.nearby_items())
        else:
            self.log_event("action_ignored", action="jump", reason="already_airborne", nearby=self.nearby_items())
            self.emit_particles(self.player_x, GROUND_Y, "#d8f3dc", 7)

    def action_shield(self):
        self.shield = 3.0
        self.message = "SHIELD"
        self.log_event("game_action", action="shield", duration_s=3.0, nearby=self.nearby_items())
        self.emit_particles(self.player_x, self.player_y - 24, "#4cc9f0", 14)

    def action_power(self):
        if self.power_meter < POWER_COST:
            self.message = f"POWER NEEDS {POWER_COST - self.power_meter}%"
            self.log_event("action_ignored", action="power", reason="meter_not_full", nearby=self.nearby_items())
            return
        self.power_meter = 0
        self.power = 5.0
        self.power_flash = 70
        self.score += 10
        self.message = "SUPER POWER ENGAGED"
        self.log_event("game_action", action="power", duration_s=5.0, nearby=self.nearby_items())
        self.emit_particles(self.player_x, self.player_y - 24, "#ffd166", 28)
        self.commands.put("p\n")

    def take_hit(self, message):
        if self.power > 0 or self.invulnerable > 0:
            return
        if self.shield > 0:
            self.message = "SHIELD BLOCKED HIT"
            self.log_event("hit_blocked", reason=message, shield_remaining=round(self.shield, 3))
            return
        self.health -= 1
        self.shake = 0.35
        self.emit_particles(self.player_x, self.player_y - 24, "#ff5d8f", 16)
        self.invulnerable = 1.2
        self.streak = 0
        self.message = message
        self.log_event("damage", reason=message, nearby=self.nearby_items())
        if self.health <= 0:
            self.health = MAX_HEALTH
            self.power_meter = 0
            self.score = max(0, self.score - 30)
            self.distance = max(0, self.distance - 12)
            self.message = "RESPAWN"
            self.log_event("respawn")

    def emit_particles(self, x, y, color, count):
        for _ in range(count):
            self.particles.append({
                "x": x + self.effect_rng.uniform(-12, 12), "y": y + self.effect_rng.uniform(-8, 8),
                "vx": self.effect_rng.uniform(-3.5, 3.5), "vy": self.effect_rng.uniform(-5.0, -1.0),
                "life": self.effect_rng.uniform(0.35, 0.8), "color": color,
            })

    def popup(self, text, x, y, color):
        self.popups.append({"text": text, "x": x, "y": y, "life": 0.9, "color": color})

    def process_actions(self):
        while True:
            try:
                kind, details = self.telemetry.get_nowait()
            except queue.Empty:
                break
            self.log_event(kind, **details)
        while True:
            try:
                action, _ = self.actions.get_nowait()
            except queue.Empty:
                break
            self.log_event("model_action_received", model_label=action, nearby=self.nearby_items())
            if action == "dash":
                self.action_dash()
            elif action == "jump":
                self.action_jump()
            elif action == "shield":
                self.action_shield()
            elif action == "power":
                self.action_power()
            elif action == "reject":
                self.message = "reject"
                self.streak = 0
                self.log_event("model_reject", nearby=self.nearby_items())

        while True:
            try:
                self.board_status = self.status.get_nowait()
            except queue.Empty:
                break

    def ensure_items(self):
        while self.next_item < self.distance + 28:
            slot = self.spawn_index % 6
            if slot == 5:
                item = {"type": "pit", "pos": self.next_item, "done": False, "flash": 0}
                self.items.append(item)
                self.log_event("spawn", item_type="pit", item_pos=self.next_item)
                self.next_item += self.spawn_rng.choice([7, 8])
            elif slot == 2:
                item = {
                    "type": "enemy",
                    "pos": self.next_item,
                    "speed": self.spawn_rng.uniform(0.45, 0.75),
                    "done": False,
                    "flash": 0,
                }
                self.items.append(item)
                self.log_event("spawn", item_type="enemy", item_pos=self.next_item, approach_speed=round(item["speed"], 3))
                self.next_item += self.spawn_rng.choice([6, 7, 8])
            else:
                item = {
                    "type": "coin",
                    "pos": self.next_item,
                    "y": self.spawn_rng.choice([285, 305, 325]),
                    "done": False,
                    "flash": 0,
                }
                self.items.append(item)
                self.log_event("spawn", item_type="coin", item_pos=self.next_item, item_y=item["y"])
                self.next_item += self.spawn_rng.choice([4, 5])
            self.spawn_index += 1

    def update_physics(self, dt):
        self.vy += 34.0 * dt
        self.player_y += self.vy
        if self.player_y > GROUND_Y:
            self.player_y = GROUND_Y
            self.vy = 0.0

        self.step_charge = max(0.0, self.step_charge - dt)
        self.stab_timer = max(0.0, self.stab_timer - dt)
        self.invulnerable = max(0.0, self.invulnerable - dt)
        terrain_level = min(2, int(self.distance // 40))
        speed = (BASE_SPEED + terrain_level * 0.16) * (2.0 if self.power > 0 else 1.0)
        self.distance += dt * speed
        for item in self.items:
            if item["type"] == "enemy" and not item["done"]:
                item["pos"] -= item["speed"] * dt
        self.ensure_items()

        if self.power > 0:
            self.power -= dt
        if self.shield > 0:
            self.shield -= dt
        self.shake = max(0.0, self.shake - dt)
        for p in self.particles:
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            p["vy"] += 9.0 * dt
            p["life"] -= dt
        self.particles = [p for p in self.particles if p["life"] > 0]
        for popup in self.popups:
            popup["y"] -= 30 * dt
            popup["life"] -= dt
        self.popups = [popup for popup in self.popups if popup["life"] > 0]
        self.items = [item for item in self.items if item["pos"] > self.distance - 4 and not (item["done"] and item.get("flash", 0) <= 0)]

    def check_targets(self):
        px1 = self.player_x - 18
        py1 = self.player_y - 46
        px2 = self.player_x + 18
        py2 = self.player_y
        for item in self.items:
            if item["done"]:
                item["flash"] = max(0, item.get("flash", 0) - 1)
                continue
            x = self.world_to_screen(item["pos"])
            if item["type"] == "coin":
                y = item["y"]
                close = abs((self.player_x + 4) - x) <= 34
                airborne = self.player_y < GROUND_Y - 22
                if close and airborne and py1 < y + COIN_RADIUS and py2 > y - COIN_RADIUS:
                    item["done"] = True
                    item["flash"] = 18
                    self.coins += 1
                    self.power_meter = min(POWER_COST, self.power_meter + 20)
                    self.streak += 1
                    self.score += 8 + min(self.streak, 8)
                    self.message = "coin"
                    self.log_event("coin_collected", item_pos=item["pos"], streak=self.streak)
                    self.emit_particles(x, y, "#ffd166", 12)
                    self.popup(f"+{8 + min(self.streak, 8)}", x, y - 18, "#ffe66d")
                elif x < self.player_x - 42:
                    item["done"] = True
                    item["flash"] = 0
                    self.streak = 0
                    self.message = "coin missed"
                    self.log_event("coin_missed", item_pos=item["pos"])
            elif item["type"] == "enemy":
                ox1 = x
                ox2 = x + BARRIER_WIDTH
                oy1 = GROUND_Y - BARRIER_HEIGHT
                oy2 = GROUND_Y
                touches = px1 < ox2 and px2 > ox1 and py1 < oy2 and py2 > oy1
                # Enemies engage at close range even if the player jumps; they
                # must be stabbed, shielded, or cleared by superpower.
                near = ox1 < self.player_x + 18 and ox2 > self.player_x - 26
                if (touches or near) and (self.step_charge > 0 or self.power > 0):
                    item["done"] = True
                    item["flash"] = 16
                    self.enemies += 1
                    self.streak += 1
                    self.score += 10 + min(self.streak, 8)
                    self.message = "ENEMY DASHED"
                    self.log_event("enemy_defeated", item_pos=item["pos"], approach_speed=round(item["speed"], 3), step_charge=round(self.step_charge, 3), power_remaining=round(self.power, 3))
                    self.emit_particles(x + 17, GROUND_Y - 28, "#06d6a0", 18)
                    self.popup("SMASH!", x, GROUND_Y - 72, "#80ffdb")
                elif touches or near:
                    item["done"] = True
                    item["flash"] = 8
                    self.take_hit("ENEMY HIT")
                elif x < self.player_x - 30:
                    item["done"] = True
                    self.log_event("enemy_passed", item_pos=item["pos"])
            else:
                pit_left = x
                pit_right = x + PIT_WIDTH
                near = pit_left < self.player_x + 18 and pit_right > self.player_x - 18
                if near and self.player_y >= GROUND_Y - 12:
                    item["done"] = True
                    item["flash"] = 8
                    self.take_hit("FELL IN PIT")
                elif pit_right < self.player_x - 28:
                    item["done"] = True
                    self.log_event("pit_cleared", item_pos=item["pos"])

    def world_to_screen(self, pos):
        return self.player_x + (pos - self.distance) * 54

    def draw(self):
        self.canvas.delete("all")
        self.frame += 1
        terrain_level = min(2, int(self.distance // 40))
        terrain_colors = [("#102a43", "#243b53"), ("#211f3b", "#42405f"), ("#32133d", "#62364f")]
        bg, ground = terrain_colors[terrain_level]
        if self.power > 0:
            bg = "#1d1434"
        self.canvas.configure(bg=bg)
        shake_x = random.uniform(-5, 5) if self.shake > 0 else 0
        shake_y = random.uniform(-3, 3) if self.shake > 0 else 0

        # Layered scenery gives a sense of speed without requiring image assets.
        moon = (735, 92, 48, ("#fff1b6", "#c4b5fd", "#ff9f1c")[terrain_level])
        self.canvas.create_oval(moon[0]-moon[2], moon[1]-moon[2], moon[0]+moon[2], moon[1]+moon[2], fill=moon[3], outline="")
        for i in range(8):
            x = (i * 137 - self.distance * 9) % (WIDTH + 120) - 60
            h = 55 + (i * 31) % 100
            self.canvas.create_polygon(x-90, GROUND_Y, x, GROUND_Y-h, x+95, GROUND_Y, fill=("#183b56", "#302e55", "#47244f")[terrain_level], outline="")
        for i in range(11):
            x = (i * 103 - self.distance * 22) % (WIDTH + 100) - 50
            h = 28 + (i * 19) % 58
            if terrain_level == 0:
                self.canvas.create_rectangle(x-3, GROUND_Y-h, x+3, GROUND_Y, fill="#206a5d", outline="")
                self.canvas.create_oval(x-19, GROUND_Y-h-15, x+19, GROUND_Y-h+18, fill="#2a9d6f", outline="")
            elif terrain_level == 1:
                self.canvas.create_rectangle(x-18, GROUND_Y-h, x+18, GROUND_Y, fill="#514f73", outline="")
                self.canvas.create_rectangle(x-24, GROUND_Y-h-8, x+24, GROUND_Y-h, fill="#77739e", outline="")
            else:
                self.canvas.create_polygon(x-18, GROUND_Y, x, GROUND_Y-h, x+18, GROUND_Y, fill="#9a3f54", outline="")
        self.canvas.create_rectangle(0, GROUND_Y, WIDTH, HEIGHT, fill=ground, outline="")
        self.canvas.create_rectangle(0, GROUND_Y, WIDTH, GROUND_Y + 8, fill=("#52b788", "#8d86c9", "#e76f51")[terrain_level], outline="")
        for x in range(-40, WIDTH, 60):
            offset = (self.distance * 54) % 60
            self.canvas.create_line(x - offset, GROUND_Y + 28, x + 30 - offset, GROUND_Y + 28, fill="#59636b", width=3)

        for item in self.items:
            x = self.world_to_screen(item["pos"])
            if x < -40 or x > WIDTH + 40:
                continue
            if item["type"] == "coin":
                if item["done"]:
                    if item.get("flash", 0) > 0:
                        r = COIN_RADIUS + item["flash"]
                        self.canvas.create_oval(x - r, item["y"] - r, x + r, item["y"] + r, outline="#ffd166", width=2)
                    continue
                pulse = 2 * math.sin(self.frame * 0.12 + x * 0.02)
                self.canvas.create_oval(
                    x - COIN_RADIUS - pulse, item["y"] - COIN_RADIUS - pulse,
                    x + COIN_RADIUS + pulse, item["y"] + COIN_RADIUS + pulse,
                    fill="#ffd166",
                    outline="#f77f00",
                    width=3,
                )
                self.canvas.create_oval(x - 4, item["y"] - 4, x + 4, item["y"] + 4, fill="#fff3b0", outline="")
            elif item["type"] == "enemy":
                if item["done"]:
                    if item.get("flash", 0) > 0:
                        burst = 10 + item["flash"]
                        self.canvas.create_oval(x + 17 - burst, GROUND_Y - 28 - burst, x + 17 + burst, GROUND_Y - 28 + burst, outline="#80ffdb", width=3)
                    continue
                fill = "#06d6a0" if self.step_charge > 0 or self.power > 0 else "#ef476f"
                bob = 2 * math.sin(self.frame * 0.15 + x)
                ey = GROUND_Y + bob
                enemy_skin = "#ffcf99"
                # Humanoid opponent: animated legs, armored torso, arms, and head.
                stride = 3 * math.sin(self.frame * 0.18 + x)
                self.canvas.create_line(x + 12, ey - 12, x + 8 - stride, ey, fill="#202738", width=7, capstyle=tk.ROUND)
                self.canvas.create_line(x + 23, ey - 12, x + 27 + stride, ey, fill="#202738", width=7, capstyle=tk.ROUND)
                self.canvas.create_polygon(x + 6, ey - 36, x + 28, ey - 36, x + 31, ey - 12, x + 3, ey - 12, fill=fill, outline="#101820", width=2)
                self.canvas.create_line(x + 6, ey - 31, x - 3, ey - 18 + stride, fill=enemy_skin, width=6, capstyle=tk.ROUND)
                self.canvas.create_line(x + 28, ey - 31, x + 37, ey - 20 - stride, fill=enemy_skin, width=6, capstyle=tk.ROUND)
                self.canvas.create_oval(x + 7, ey - 55, x + 27, ey - 35, fill=enemy_skin, outline="#101820", width=2)
                self.canvas.create_arc(x + 6, ey - 59, x + 28, ey - 36, start=0, extent=180, fill="#202738", outline="#202738", width=5)
                self.canvas.create_oval(x + 11, ey - 48, x + 14, ey - 44, fill="#101820", outline="")
                self.canvas.create_oval(x + 21, ey - 48, x + 24, ey - 44, fill="#101820", outline="")
                self.canvas.create_line(x + 14, ey - 40, x + 21, ey - 40, fill="#9b334f", width=2)
            else:
                self.canvas.create_polygon(
                    x, GROUND_Y - 4,
                    x + 6, GROUND_Y + 13,
                    x + PIT_WIDTH - 6, GROUND_Y + 13,
                    x + PIT_WIDTH, GROUND_Y - 4,
                    fill="#070b10", outline="#0b1015", width=2,
                )

        color = "#80ffdb" if self.power > 0 else ("#ff5d8f" if self.invulnerable > 0 else "#ffd166")
        px, py = self.player_x + shake_x, self.player_y + shake_y
        run = math.sin(self.frame * 0.28) * 5 if self.player_y >= GROUND_Y - 1 else 0
        self.canvas.create_oval(px - 16, py - 50, px + 16, py - 18, fill=color, outline="#101820", width=2)
        self.canvas.create_rectangle(px - 15, py - 22, px + 15, py - 3, fill=color, outline="#101820", width=2)
        self.canvas.create_line(px-7, py-4, px-13-run, py+3, fill=color, width=7, capstyle=tk.ROUND)
        self.canvas.create_line(px+7, py-4, px+13+run, py+3, fill=color, width=7, capstyle=tk.ROUND)
        self.canvas.create_oval(px+4, py-41, px+9, py-36, fill="#102a43", outline="")
        if self.stab_timer > 0:
            thrust = 5 * math.sin((0.55 - self.stab_timer) / 0.55 * math.pi)
            hand_x = px + 30 + thrust
            self.canvas.create_line(px + 13, py - 18, hand_x, py - 21, fill=color, width=7, capstyle=tk.ROUND)
            self.canvas.create_line(hand_x - 3, py - 26, hand_x + 3, py - 16, fill="#6c4b3e", width=4)
            self.canvas.create_polygon(
                hand_x + 2, py - 24,
                hand_x + 30 + thrust, py - 21,
                hand_x + 2, py - 18,
                fill="#e8edf2", outline="#8292a2", width=2,
            )
        else:
            self.canvas.create_line(px+13, py-18, px+24, py-25-run/2, fill=color, width=6, capstyle=tk.ROUND)

        if self.step_flash > 0:
            self.step_flash -= 1
            self.canvas.create_line(self.player_x - 48, self.player_y - 20, self.player_x - 82, self.player_y - 20, fill="#8ecae6", width=5)
            self.canvas.create_line(self.player_x - 40, self.player_y - 34, self.player_x - 66, self.player_y - 34, fill="#8ecae6", width=3)

        if self.power_flash > 0:
            self.power_flash -= 1
            r = 70 + 8 * math.sin(self.power_flash)
            self.canvas.create_oval(self.player_x - r, self.player_y - r, self.player_x + r, self.player_y + r, outline="#bdb2ff", width=4)

        if self.shield > 0:
            pulse = 3 * math.sin(self.frame * 0.18)
            self.canvas.create_oval(px - 38-pulse, py - 66-pulse, px + 38+pulse, py + 12+pulse, outline="#4cc9f0", width=4)

        for p in self.particles:
            r = max(2, int(p["life"] * 7))
            self.canvas.create_oval(p["x"]-r, p["y"]-r, p["x"]+r, p["y"]+r, fill=p["color"], outline="")
        for popup in self.popups:
            self.canvas.create_text(popup["x"], popup["y"], text=popup["text"], fill=popup["color"], font=("Helvetica", 14, "bold"))

        self.canvas.create_rectangle(14, 14, 330, 128, fill="#0b1724", outline="#36566f", width=2)
        self.canvas.create_text(30, 30, text=f"{self.score:05d}", anchor="w", fill="#f8fafc", font=("Helvetica", 24, "bold"))
        self.canvas.create_text(30, 62, text=f"DIST {int(self.distance):03d}m", anchor="w", fill="#8ecae6", font=("Helvetica", 12, "bold"))
        for i in range(MAX_HEALTH):
            fill = "#ff5d8f" if i < self.health else "#343b4a"
            x = 30 + i * 27
            self.canvas.create_oval(x, 83, x+15, 98, fill=fill, outline="")
            self.canvas.create_oval(x+10, 83, x+25, 98, fill=fill, outline="")
            self.canvas.create_polygon(x, 91, x+25, 91, x+12, 108, fill=fill, outline="")
        self.canvas.create_text(130, 95, text=f"COINS {self.coins:02d}   KO {self.enemies:02d}", anchor="w", fill="#dce8f2", font=("Helvetica", 12, "bold"))
        self.canvas.create_rectangle(20, 145, 222, 165, fill="#0b1724", outline="#ffd166", width=2)
        self.canvas.create_rectangle(22, 147, 22 + 1.98 * self.power_meter, 163, fill="#ffd166", outline="")
        self.canvas.create_text(232, 155, text=f"POWER {self.power_meter}%", anchor="w", fill="#ffd166", font=("Helvetica", 12, "bold"))
        self.canvas.create_text(WIDTH/2, 34, text=self.message.upper(), fill="#ffffff", font=("Helvetica", 17, "bold"))
        if self.power > 0:
            self.canvas.create_rectangle(20, 136, 270, 170, fill="#06d6a0", outline="")
            self.canvas.create_text(32, 153, text=f"SUPER POWER ENGAGED {self.power:0.1f}s", anchor="w", fill="#101820", font=("Helvetica", 13, "bold"))
        elif self.shield > 0:
            self.canvas.create_rectangle(20, 136, 235, 170, fill="#4cc9f0", outline="")
            self.canvas.create_text(32, 153, text=f"SHIELD {self.shield:0.1f}s", anchor="w", fill="#101820", font=("Helvetica", 13, "bold"))
        self.canvas.create_rectangle(WIDTH-270, 14, WIDTH-14, 82, fill="#0b1724", outline="#36566f", width=2)
        status_color = "#80ffdb" if self.board_status.startswith(("connected", "board ready")) else "#a8b3bd"
        self.canvas.create_oval(WIDTH-252, 28, WIDTH-242, 38, fill=status_color, outline="")
        self.canvas.create_text(WIDTH - 232, 33, text=self.board_status[:29], anchor="w", fill="#dce8f2", font=("Helvetica", 10))
        self.canvas.create_text(WIDTH - 28, 62, text=("MEADOW", "RUINS", "VOLCANIC RUN")[terrain_level], anchor="e", fill="#ffd166", font=("Helvetica", 12, "bold"))
        self.canvas.create_text(WIDTH - 18, HEIGHT - 14, text="SPACE jump  |  UP dash  |  S shield  |  P power", anchor="e", fill="#8091a5", font=("Helvetica", 10))

    def tick(self):
        now = time.monotonic()
        dt = min(0.05, now - self.last_time)
        self.last_time = now
        self.process_actions()
        self.update_physics(dt)
        self.check_targets()
        if now - self.last_snapshot >= 1.0:
            self.last_snapshot = now
            self.log_event(
                "snapshot",
                player_y=round(self.player_y, 2),
                velocity_y=round(self.vy, 2),
                shield_remaining=round(self.shield, 3),
                power_remaining=round(self.power, 3),
                nearby=self.nearby_items(),
            )
        self.draw()
        self.root.after(16, self.tick)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default="/dev/cu.usbmodem1201")
    parser.add_argument("--log-dir", type=Path, default=Path("logs/game_sessions"))
    parser.add_argument("--seed", type=int, default=20260715)
    args = parser.parse_args()
    root = tk.Tk()
    game = Game(root, args.port, args.log_dir, args.seed)
    print(f"Session log: {game.log_path}")
    root.mainloop()


if __name__ == "__main__":
    main()
