import tkinter as tk
from tkinter import ttk
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
import matplotlib.colors as mcolors

PLANET_DATA = [
    ("Mercury", "#b5b5b5",   0.35,    3.8,      4.74,   "Closest to the Sun"),
    ("Venus",   "#e8c97e",   0.65,    6.5,      1.85,   "Hottest planet"),
    ("Earth",   "#4fa3e0",   0.70,    9.5,      1.00,   "Our home"),
    ("Mars",    "#c1440e",   0.50,   13.5,      0.53,   "The Red Planet"),
    ("Jupiter", "#c88b3a",   1.60,   20.0,      0.084,  "Largest planet"),
    ("Saturn",  "#e4d191",   1.35,   27.5,      0.034,  "Lord of the Rings"),
    ("Uranus",  "#7de8e8",   1.00,   34.0,      0.012,  "Ice giant"),
    ("Neptune", "#4b70dd",   0.95,   40.5,      0.006,  "Windiest planet"),
]

STAR_LAYERS = [
    (320, 0.3, 0.8, 0.35),
    (180, 0.5, 1.2, 0.55),
    (60,  1.0, 2.0, 0.80),
]

TRAIL_POINTS   = 300
AXIS_LIMIT     = 46
CANVAS_BG      = "#000000"
PANEL_BG       = "#0d0d0d"
PANEL_FG       = "#cccccc"
ACCENT         = "#f0a500"
BTN_BG         = "#1a1a2e"
BTN_ACTIVE     = "#22223b"
MOON_COLORS    = ["#d0d0d0", "#c8bfaa", "#a0c4d8", "#ddc9a3",
                  "#b8d4b8", "#d4b8d4", "#b8c8d4", "#d4c8b8"]


class Moon:
    def __init__(self, parent, moon_idx):
        self.parent    = parent
        self.radius    = np.random.uniform(0.10, 0.22)
        self.orbit_r   = parent.radius * 2.8 + moon_idx * 0.70 + np.random.uniform(0.2, 0.5)
        self.ang_vel   = np.random.uniform(6.0, 14.0) * (1 if np.random.rand() > 0.2 else -1)
        self.angle     = np.random.uniform(0, 2 * np.pi)
        self.color     = MOON_COLORS[moon_idx % len(MOON_COLORS)]
        self.trail     = []

    @property
    def x(self):
        return self.parent.x + self.orbit_r * np.cos(self.angle)

    @property
    def y(self):
        return self.parent.y + self.orbit_r * np.sin(self.angle)

    def step(self, dt):
        self.angle += self.ang_vel * dt
        self.trail.append((self.x, self.y))
        if len(self.trail) > 80:
            self.trail.pop(0)


class Planet:
    def __init__(self, name, color, radius, orbit_r, ang_vel, description):
        self.name        = name
        self.color       = color
        self.radius      = radius
        self.description = description
        self.a = orbit_r
        self.e = np.random.uniform(0.0, 0.25)
        self.b = self.a * np.sqrt(1 - self.e**2)
        self.theta       = np.random.uniform(0, 2*np.pi)
        self.mean_motion = ang_vel * 0.3
        self.trail = []
        self.moons = []

    @property
    def x(self):
        return self.a * np.cos(self.theta) - self.a * self.e

    @property
    def y(self):
        return self.b * np.sin(self.theta)

    def step(self, dt):
        r = np.sqrt(self.x**2 + self.y**2)

        omega = self.mean_motion * (self.a / r)**2

        self.theta += omega * dt

        pos = (self.x, self.y)
        self.trail.append(pos)

        if len(self.trail) > TRAIL_POINTS:
            self.trail.pop(0)

        for moon in self.moons:
            moon.step(dt)


    def add_moon(self):
        self.moons.append(Moon(self, len(self.moons)))


    def reset(self):
        self.theta = np.random.uniform(0, 2*np.pi)
        self.trail = []
        self.moons = []


class SolarSystem:
    def __init__(self):
        self.planets = [Planet(*d) for d in PLANET_DATA]
        self.time    = 0.0
        self.speed   = 1.0


    def step(self, dt):
        self.time += dt
        for p in self.planets:
            p.step(dt * self.speed)


    def reset(self):
        self.time = 0.0
        for p in self.planets:
            p.reset()


class Renderer:

    def __init__(self, fig, ax, system: SolarSystem):
        self.fig    = fig
        self.ax     = ax
        self.system = system
        self._stars = []
        self._init_canvas()
        self._build_static()
        self._build_artists()

    def _init_canvas(self):
        self.ax.set_facecolor(CANVAS_BG)
        self.fig.patch.set_facecolor(CANVAS_BG)
        self.ax.set_xlim(-AXIS_LIMIT, AXIS_LIMIT)
        self.ax.set_ylim(-AXIS_LIMIT, AXIS_LIMIT)
        self.ax.set_aspect("equal")
        self.ax.axis("off")
        self.ax.set_position([0, 0, 1, 1])

    def _build_static(self):
        rng = np.random.default_rng(42)
        for count, smin, smax, alpha in STAR_LAYERS:
            xs = rng.uniform(-AXIS_LIMIT, AXIS_LIMIT, count)
            ys = rng.uniform(-AXIS_LIMIT, AXIS_LIMIT, count)
            ss = rng.uniform(smin, smax, count)
            self._stars.append(
                self.ax.scatter(xs, ys, s=ss**2, c="white", alpha=alpha,
                                linewidths=0, zorder=0)
            )

        theta = np.linspace(0, 2 * np.pi, 360)
        for p in self.system.planets:
            x = p.a * np.cos(theta) - p.a * p.e
            y = p.b * np.sin(theta)

            self.ax.plot(
                x, y,
                color="#ffffff", alpha=0.04, lw=0.6, zorder=1
            )

        for r, a in [(2.8, 0.04), (2.0, 0.08), (1.4, 0.13), (1.0, 0.9)]:
            c = plt.Circle((0, 0), r, color="#ffcc33", alpha=a, zorder=3)
            self.ax.add_patch(c)
        self.ax.add_patch(plt.Circle((0, 0), 1.0, color="#ffe066", zorder=4))


    def _build_artists(self):
        self._trail_lines  = {}
        self._planet_dots  = {}
        self._planet_labels= {}
        self._moon_dots    = {}
        self._moon_trails  = {}

        for p in self.system.planets:
            self._trail_lines[p.name] = self.ax.add_collection(
                LineCollection([], linewidths=0.9, zorder=5)
            )
            glow = plt.Circle((p.x, p.y), p.radius * 1.9,
                               color=p.color, alpha=0.15, zorder=6)
            core = plt.Circle((p.x, p.y), p.radius,
                               color=p.color, alpha=1.0, zorder=7)
            self.ax.add_patch(glow)
            self.ax.add_patch(core)
            self._planet_dots[p.name] = (glow, core)
            lbl = self.ax.text(p.x, p.y + p.radius + 0.7, p.name,
                               color=p.color, fontsize=5.5, ha="center",
                               va="bottom", alpha=0.85, zorder=8,
                               fontfamily="monospace")
            self._planet_labels[p.name] = lbl
            if p.name == "Saturn":
                self._saturn_ring = self.ax.add_patch(
                    patches.Ellipse((p.x, p.y),
                                    width=p.radius * 4.4,
                                    height=p.radius * 1.1,
                                    angle=0, fill=False,
                                    edgecolor="#c8b46a", linewidth=1.4,
                                    alpha=0.75, zorder=6)
                )
            self._moon_dots[p.name]  = []
            self._moon_trails[p.name] = []


    def draw(self):
        for p in self.system.planets:
            self._draw_planet(p)


    def _draw_planet(self, p: Planet):
        px, py = p.x, p.y

        trail = p.trail
        if len(trail) > 2:
            n   = len(trail)
            pts = np.array(trail)
            segs   = np.stack([pts[:-1], pts[1:]], axis=1)
            alphas = np.linspace(0.01, 0.7, len(segs))
            col    = mcolors.to_rgb(p.color)
            colors = [(*col, a) for a in alphas]
            lc = self._trail_lines[p.name]
            lc.set_segments(segs)
            lc.set_colors(colors)

        glow, core = self._planet_dots[p.name]
        glow.center = (px, py)
        core.center = (px, py)

        lbl = self._planet_labels[p.name]
        lbl.set_position((px, py + p.radius + 0.7))

        if p.name == "Saturn":
            self._saturn_ring.set_center((px, py))

        for patch in self._moon_dots[p.name]:
            patch.remove()
        self._moon_dots[p.name].clear()
        for lc in self._moon_trails[p.name]:
            lc.remove()
        self._moon_trails[p.name].clear()

        for moon in p.moons:
            if len(moon.trail) > 2:
                mpts  = np.array(moon.trail)
                msegs = np.stack([mpts[:-1], mpts[1:]], axis=1)
                malph = np.linspace(0.01, 0.45, len(msegs))
                mcol  = mcolors.to_rgb(moon.color)
                mcolors2 = [(*mcol, a) for a in malph]
                mlc = LineCollection(msegs, colors=mcolors2, linewidths=0.5, zorder=5)
                self.ax.add_collection(mlc)
                self._moon_trails[p.name].append(mlc)
            mc = plt.Circle((moon.x, moon.y), moon.radius,
                             color=moon.color, alpha=0.9, zorder=7)
            self.ax.add_patch(mc)
            self._moon_dots[p.name].append(mc)


class App:
    DT = 0.016

    def __init__(self, root: tk.Tk):
        self.root   = root
        self.system = SolarSystem()
        self._paused = False
        self._selected_planet = tk.StringVar(value=self.system.planets[2].name)

        root.title("✦ Solar System Simulator")
        root.configure(bg=PANEL_BG)
        root.resizable(True, True)

        self._build_layout()
        self._build_controls()

        self.renderer = Renderer(self.fig, self.ax, self.system)

        self.anim = FuncAnimation(
            self.fig,
            self._animate,
            interval=16,
            blit=False,
            cache_frame_data=False
        )
        self.canvas_widget.draw()

        root.protocol("WM_DELETE_WINDOW", self._on_close)


    def _build_layout(self):
        self.fig, self.ax = plt.subplots(figsize=(8.2, 8.2), dpi=100)
        frame_canvas = tk.Frame(self.root, bg=CANVAS_BG, bd=0,
                                highlightthickness=0)
        frame_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas_widget = FigureCanvasTkAgg(self.fig, master=frame_canvas)
        self.canvas_widget.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.panel = tk.Frame(self.root, bg=PANEL_BG, width=230,
                              padx=14, pady=18)
        self.panel.pack(side=tk.RIGHT, fill=tk.Y)
        self.panel.pack_propagate(False)


    def _build_controls(self):
        p = self.panel

        tk.Label(p, text="☀  SOLAR SYSTEM", bg=PANEL_BG,
                 fg=ACCENT, font=("Courier New", 13, "bold"),
                 pady=6).pack(anchor="w")

        _sep(p)

        tk.Label(p, text="SIMULATION SPEED", bg=PANEL_BG, fg="#888888",
                 font=("Courier New", 7, "bold")).pack(anchor="w", pady=(10, 2))

        self.speed_var = tk.DoubleVar(value=1.0)
        speed_frame = tk.Frame(p, bg=PANEL_BG)
        speed_frame.pack(fill=tk.X)
        self.speed_label = tk.Label(speed_frame, text="1.0×", bg=PANEL_BG,
                                    fg=ACCENT, font=("Courier New", 9, "bold"),
                                    width=5)
        self.speed_label.pack(side=tk.RIGHT)
        speed_slider = ttk.Scale(speed_frame, from_=0.1, to=10.0,
                                 orient=tk.HORIZONTAL,
                                 variable=self.speed_var,
                                 command=self._on_speed)
        speed_slider.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self._style_slider()

        _sep(p)

        self.pause_btn = _btn(p, "⏸  PAUSE", self._toggle_pause)
        self.pause_btn.pack(fill=tk.X, pady=(10, 4))
        _btn(p, "↺  RESET", self._reset).pack(fill=tk.X, pady=4)

        _sep(p)

        tk.Label(p, text="SELECT PLANET", bg=PANEL_BG, fg="#888888",
                 font=("Courier New", 7, "bold")).pack(anchor="w", pady=(10, 4))

        rb_frame = tk.Frame(p, bg=PANEL_BG)
        rb_frame.pack(fill=tk.X)
        for planet in self.system.planets:
            row = tk.Frame(rb_frame, bg=PANEL_BG)
            row.pack(fill=tk.X, pady=1)
            dot = tk.Label(row, text="●", fg=planet.color, bg=PANEL_BG,
                           font=("Courier New", 9))
            dot.pack(side=tk.LEFT)
            rb = tk.Radiobutton(row,
                                text=planet.name,
                                variable=self._selected_planet,
                                value=planet.name,
                                bg=PANEL_BG, fg=PANEL_FG,
                                selectcolor="#1a1a2e",
                                activebackground=PANEL_BG,
                                activeforeground=ACCENT,
                                font=("Courier New", 9),
                                cursor="hand2",
                                bd=0, highlightthickness=0)
            rb.pack(side=tk.LEFT)

        _sep(p)

        tk.Label(p, text="MOON SYSTEM", bg=PANEL_BG, fg="#888888",
                 font=("Courier New", 7, "bold")).pack(anchor="w", pady=(10, 4))
        _btn(p, "🌙  ADD MOON", self._add_moon).pack(fill=tk.X, pady=4)
        _btn(p, "✕  REMOVE MOONS", self._remove_moons).pack(fill=tk.X, pady=4)

        _sep(p)

        self.info_var = tk.StringVar(value="Click a planet radio\nto select it.")
        tk.Label(p, textvariable=self.info_var, bg="#0a0a1a",
                 fg="#7ab3e0", font=("Courier New", 8),
                 justify=tk.LEFT, wraplength=190,
                 padx=8, pady=8,
                 relief=tk.FLAT,
                 bd=0).pack(fill=tk.X, pady=(8, 0))

        _sep(p)

        tk.Label(p, text="PLANET GUIDE", bg=PANEL_BG, fg="#888888",
                 font=("Courier New", 7, "bold")).pack(anchor="w", pady=(10, 4))
        for planet in self.system.planets:
            row = tk.Frame(p, bg=PANEL_BG)
            row.pack(fill=tk.X, pady=0)
            tk.Label(row, text="─", fg=planet.color, bg=PANEL_BG,
                     font=("Courier New", 8)).pack(side=tk.LEFT)
            tk.Label(row, text=f"  {planet.name}", fg="#aaaaaa",
                     bg=PANEL_BG, font=("Courier New", 7)).pack(side=tk.LEFT)
            tk.Label(row, text=planet.description, fg="#555555",
                     bg=PANEL_BG, font=("Courier New", 6)).pack(side=tk.RIGHT)

    def _style_slider(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Horizontal.TScale",
                        background=PANEL_BG,
                        troughcolor="#1a1a2e",
                        sliderthickness=14,
                        sliderrelief="flat")


    def _animate(self, frame):
        if not self._paused:
            self.system.step(self.DT)
        self.renderer.draw()
        self._update_info()


    def _update_info(self):
        name = self._selected_planet.get()
        for p in self.system.planets:
            if p.name == name:
                angle_deg = np.degrees(p.theta) % 360
                self.info_var.set(
                    f"▸ {p.name}\n"
                    f"  Semi-major a : {p.a:.1f} AU\n"
                    f"  Eccentricity : {p.e:.2f}\n"
                    f"  Mean motion  : {p.mean_motion:.3f}\n"
                    f"  Angle        : {angle_deg:.1f}°\n"
                    f"  Moons        : {len(p.moons)}"
                )
                break


    def _on_speed(self, val):
        v = float(val)
        self.system.speed = v
        self.speed_label.config(text=f"{v:.1f}×")


    def _toggle_pause(self):
        self._paused = not self._paused
        self.pause_btn.config(text="▶  RESUME" if self._paused else "⏸  PAUSE")


    def _reset(self):
        self.system.reset()


    def _add_moon(self):
        name = self._selected_planet.get()
        for p in self.system.planets:
            if p.name == name:
                if len(p.moons) < 8:
                    p.add_moon()
                break


    def _remove_moons(self):
        name = self._selected_planet.get()
        for p in self.system.planets:
            if p.name == name:
                p.moons.clear()
                break


    def _on_close(self):
        self.anim.event_source.stop()
        plt.close(self.fig)
        self.root.destroy()


def _sep(parent):
    tk.Frame(parent, bg="#1e1e2e", height=1).pack(fill=tk.X, pady=6)


def _btn(parent, text, command):
    b = tk.Button(
        parent, text=text, command=command,
        bg=BTN_BG, fg=PANEL_FG,
        activebackground=BTN_ACTIVE, activeforeground=ACCENT,
        font=("Courier New", 9, "bold"),
        relief=tk.FLAT, bd=0,
        padx=10, pady=6,
        cursor="hand2",
        highlightthickness=1,
        highlightbackground="#2a2a4a",
        highlightcolor=ACCENT,
    )
    return b


def main():
    root = tk.Tk()

    sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
    w, h   = min(1200, sw - 80), min(860, sh - 80)
    x, y   = (sw - w) // 2, (sh - h) // 2
    root.geometry(f"{w}x{h}+{x}+{y}")
    root.minsize(900, 700)

    app = App(root)
    root.mainloop()


if __name__ == "__main__":
    main()