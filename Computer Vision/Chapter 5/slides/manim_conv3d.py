"""The 3 x 3 x 3 filter, in real 3D, rendered by manim.

The arithmetic is not done here. `depth_gifs.py` computes it with cv2, asserts it against
cv2.filter2D, and writes conv3d_data.json; this file only draws what that file says. Run
it through the manim environment:

    ~/anaconda3/envs/manim/bin/manim -ql --format=gif -o conv3d.gif manim_conv3d.py ConvDepth

Nothing else in the course needs manim: if the environment is missing the build skips
this one figure and keeps the rest.
"""
import json
import os

from manim import (DEGREES, BLACK, Cube, Scene, ThreeDScene, Text, VGroup, FadeIn, Write,
                   UP, DOWN, LEFT, RIGHT, OUT, IN, ORIGIN, config)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = json.load(open(os.path.join(HERE, "conv3d_data.json")))

FIELD = "#f7f8f9"
INK = "#16242e"
QUIET = "#5a6b76"
MARK = "#2a78d6"
FLAG = "#c8393f"
CHANNEL = {"R": "#c64a3c", "G": "#4c945c", "B": "#3a6cb8"}


class ConvDepth(ThreeDScene):
    """One window of a convolution, seen from outside, with the real numbers on it."""

    def construct(self):
        self.camera.background_color = FIELD
        n = DATA["n"]                      # the patch is n x n x 3
        k = DATA["k"]
        cell = 0.42
        gap = 0.04

        def at(i, j, c):
            return ((j - (n - 1) / 2) * (cell + gap) * RIGHT
                    + ((n - 1) / 2 - i) * (cell + gap) * UP
                    + (c - 1) * (cell + gap) * 3.4 * OUT)      # channels well apart, so it reads as depth

        volume, window = VGroup(), VGroup()
        for c, name in enumerate(("B", "G", "R")):         # back to front: R nearest
            for i in range(n):
                for j in range(n):
                    inside = (DATA["top"] <= i < DATA["top"] + k
                              and DATA["left"] <= j < DATA["left"] + k)
                    v = DATA["patch"][c][i][j] / 255.0
                    cube = Cube(side_length=cell, fill_color=CHANNEL[name],
                                fill_opacity=(0.55 + 0.42 * v) if inside else (0.10 + 0.10 * v),
                                stroke_color=FLAG if inside else "#cbd4d9",
                                stroke_width=1.6 if inside else 0.3)
                    cube.move_to(at(i, j, c))
                    (window if inside else volume).add(cube)

        self.set_camera_orientation(phi=62 * DEGREES, theta=-54 * DEGREES, zoom=1.30)
        self.add(volume)
        self.play(FadeIn(window, shift=OUT * 0.3), run_time=0.8)

        title = Text("a 3 x 3 filter is 3 x 3 x 3", font="DejaVu Serif", color=INK, weight="BOLD")
        title.scale(0.45).to_corner(UP + LEFT)
        lines = VGroup(*[
            Text(t, font="DejaVu Sans Mono", color=col).scale(0.30)
            for t, col in ((DATA["line_r"], CHANNEL["R"]),
                           (DATA["line_g"], CHANNEL["G"]),
                           (DATA["line_b"], CHANNEL["B"]),
                           (DATA["line_sum"], INK),
                           (DATA["line_relu"], MARK))
        ]).arrange(DOWN, aligned_edge=LEFT, buff=0.16).to_corner(DOWN + LEFT)
        self.add_fixed_in_frame_mobjects(title, lines)
        title.to_corner(UP + LEFT)
        lines.to_corner(DOWN + LEFT)

        # rock the camera instead of orbiting it: a volume turned edge-on teaches nothing
        for line in lines:
            self.play(Write(line), run_time=0.40)
        self.move_camera(theta=-28 * DEGREES, phi=56 * DEGREES, run_time=1.6)
        self.move_camera(theta=-72 * DEGREES, phi=68 * DEGREES, run_time=2.2)
        self.move_camera(theta=-54 * DEGREES, phi=62 * DEGREES, run_time=1.4)
        self.wait(0.6)
