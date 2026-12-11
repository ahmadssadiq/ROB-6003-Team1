"""The final presentation as a 10-slide PowerPoint (16:9, NYU violet), with speaker notes.

    python3 experiments/build_pptx.py      # needs python-pptx and numpy

Reads the figures from ~/roomrunner_data/presentation/{fig_nyu,upload,diagrams} (nyu_figures.py makes fig_nyu)
and the imitation-learning numbers from act_eval/act_eval.npz (act_offline_eval.py).
Writes ~/roomrunner_data/presentation/RoomRunner_final_presentation.pptx
"""
from pathlib import Path

import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

ROOT = Path.home() / "roomrunner_data/presentation"
FIG, UP, DIA = ROOT / "fig_nyu", ROOT / "upload", ROOT / "diagrams"
VIOLET, ULTRA, DEEP = RGBColor(0x57, 0x06, 0x8C), RGBColor(0x89, 0x00, 0xE1), RGBColor(0x33, 0x00, 0x66)
INK, BODY, MUTED = RGBColor(0x2B, 0x0A, 0x3D), RGBColor(0x3D, 0x34, 0x47), RGBColor(0x6B, 0x5B, 0x78)
TINT, TINT2, WHITE, LAV = RGBColor(0xF4, 0xEE, 0xF8), RGBColor(0xE6, 0xDB, 0xEE), RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0xD9, 0xC4, 0xEA)
FONT = "Arial"
W, H = 1920, 1080                     # slide in "px"; 1 px = 6350 EMU (13.333 in x 7.5 in)
px = lambda v: Emu(int(v * 6350))

prs = Presentation()
prs.slide_width, prs.slide_height = px(W), px(H)
BLANK = prs.slide_layouts[6]
count = [0]


def rect(s, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None):
    r = s.shapes.add_shape(shape, px(x), px(y), px(w), px(h))
    if radius is not None:
        r.adjustments[0] = radius
    r.fill.solid()
    r.fill.fore_color.rgb = fill
    if line is None:
        r.line.fill.background()
    else:
        r.line.color.rgb = line
        r.line.width = Pt(1.25)
    r.shadow.inherit = False
    return r


def text(s, x, y, w, h, paras, size=26, color=BODY, bold=False, align=None, spacing=1.12, anchor=None, after=0):
    """paras: a string, or a list of paragraphs; each paragraph a string or a list of (text, bold[, colour]) parts."""
    tb = s.shapes.add_textbox(px(x), px(y), px(w), px(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    if anchor:
        tf.vertical_anchor = anchor
    for i, para in enumerate([paras] if isinstance(paras, str) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = spacing
        p.space_after = Pt(after)
        if align:
            p.alignment = align
        for part in ([(para, bold)] if isinstance(para, str) else para):
            r = p.add_run()
            r.text = part[0]
            r.font.size, r.font.bold, r.font.name = Pt(size * 0.75), part[1], FONT
            r.font.color.rgb = part[2] if len(part) > 2 else color
    return tb


def image(s, path, x, y, w, h):
    """Place an image inside the box (x, y, w, h), keeping its aspect ratio, centred."""
    iw, ih = Image.open(path).size
    k = min(w / iw, h / ih)
    s.shapes.add_picture(str(path), px(x + (w - iw * k) / 2), px(y + (h - ih * k) / 2), px(iw * k), px(ih * k))


def slide(group, title, notes):
    """A content slide: violet group label, title, footer with the slide number."""
    count[0] += 1
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = WHITE
    rect(s, 0, 0, W, 14, VIOLET)
    text(s, 96, 58, 1500, 36, group.upper(), size=22, color=ULTRA, bold=True)
    text(s, 96, 96, 1728, 80, title, size=48, color=INK, bold=True, spacing=1.0)
    rect(s, 0, H - 56, W, 56, TINT)
    text(s, 96, H - 42, 1200, 30, "RoomRunner  ·  ROB-GY 6003  ·  NYU Tandon", size=18, color=MUTED)
    text(s, W - 196, H - 42, 100, 30, str(count[0]), size=18, color=VIOLET, bold=True, align=PP_ALIGN.RIGHT)
    s.notes_slide.notes_text_frame.text = notes
    return s


def cards(s, items, y=200, h=230, x=96, w=1728):
    """Why / how / result cards in a row: items [(label, text)]."""
    gap = 28
    cw = (w - gap * (len(items) - 1)) / len(items)
    for i, (label, body) in enumerate(items):
        cx = x + i * (cw + gap)
        rect(s, cx, y, cw, h, TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
        rect(s, cx, y, 10, h, VIOLET)
        text(s, cx + 34, y + 20, cw - 60, 34, label.upper(), size=21, color=VIOLET, bold=True)
        text(s, cx + 34, y + 60, cw - 60, h - 70, body, size=24, color=BODY, spacing=1.1)


def arrow(s, x1, y1, x2, y2, colour=VIOLET):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, px(x1), px(y1), px(x2), px(y2))
    c.line.color.rgb = colour
    c.line.width = Pt(2.5)
    c.line._get_or_add_ln().append(c.line._get_or_add_ln().makeelement(
        "{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd", {"type": "triangle", "w": "med", "len": "med"}))


def table(s, rows, x, y, widths, row_h=62, size=20):
    t = s.shapes.add_table(len(rows), len(widths), px(x), px(y), px(sum(widths)), px(row_h * len(rows))).table
    for j, w in enumerate(widths):
        t.columns[j].width = px(w)
    t.rows[0].height = px(60)
    for row in list(t.rows)[1:]:
        row.height = px(row_h)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.text = v
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            for p in c.text_frame.paragraphs:
                for r in p.runs:
                    r.font.size, r.font.name, r.font.bold = Pt(size * 0.75), FONT, i == 0
                    r.font.color.rgb = WHITE if i == 0 else INK
            c.fill.solid()
            c.fill.fore_color.rgb = VIOLET if i == 0 else (WHITE if i % 2 else TINT)


# imitation-learning numbers from the offline check
ev = np.load(ROOT / "act_eval/act_eval.npz")
err = ev["errors"]
arm = np.nanmean(err[:, :, :5], axis=(0, 2))                  # arm joints, along the chunk
il = dict(mean=float(np.nanmean(err[:, :, :5])), grip=float(np.nanmean(err[:, :, 5])), start=float(arm[:10].mean()),
          end=float(arm[-10:].mean()), latency=float(np.median(ev["latency"])), chunk_s=err.shape[1] / float(ev["fps"]))

# 1 · title
count[0] += 1
s = prs.slides.add_slide(BLANK)
s.background.fill.solid()
s.background.fill.fore_color.rgb = VIOLET
image(s, FIG / "cover_crop.jpg", 1060, 0, 860, 1080)
shade = rect(s, 1060, 0, 860, 1080, DEEP)
colour = shade.fill._xPr.find(qn("a:solidFill")).find(qn("a:srgbClr"))
colour.append(colour.makeelement(qn("a:alpha"), {"val": "45000"}))      # 45 % opaque: the photo shows through
text(s, 110, 250, 900, 40, "ROB-GY 6003 FOUNDATIONS OF ROBOTICS · FINAL PROJECT · TEAM 1", size=22, color=LAV, bold=True)
text(s, 110, 290, 900, 160, "RoomRunner", size=110, color=WHITE, bold=True)
text(s, 110, 460, 880, 200, "Type a request. The robot plans it, finds its way, picks the cube and brings it back.",
     size=40, color=WHITE, spacing=1.15)
text(s, 110, 760, 900, 120, ["Ahmad Sadiq · Aditya Mourya · Aditya Saravanagupta",
                             "NYU Tandon School of Engineering · December 11, 2026"], size=26, color=LAV, spacing=1.4)
s.notes_slide.notes_text_frame.text = (
    "RoomRunner: you type a request like 'go to violet, pick it up and bring it home'. An LLM plans it, the robot "
    "localizes on wall ArUco markers, drives with A*, and picks the cube with an imitation-learned policy. "
    "Ahmad: planning. Aditya Mourya: perception, localization, control. Aditya Saravanagupta: manipulation and "
    "imitation learning.")

# 2 · problem and pipeline
s = slide("Problem and approach", "From a typed sentence to a cube in the gripper",
          "Input: a typed request plus the robot's cameras and wheel odometry. Output: the base and arm commands, "
          "until the cube is fetched or dropped and the robot is home. Three parts, and the rest of the talk follows "
          "them in order: planning turns the sentence into steps, localization and navigation get the robot to the "
          "cube, and the imitation-learned policy picks it up.")
text(s, 96, 200, 1728, 50, [[("Input: ", True, VIOLET), ("a typed request + front, wrist and overhead cameras + wheel odometry", False),
                             ("     Output: ", True, VIOLET), ("base and arm commands until the task is done", False)]], size=26)
lanes = [("Planning", ["Typed request", "LLM writes a PDDL goal [2]", "BFS planner: go_to / pick / place",
                       "Mission state machine"]),
         ("Localization & navigation", ["Wall ArUco markers [4] + wheel odometry", "EKF pose [3], re-seeded by the overhead camera",
                                        "Room map [7] → A* path [6]", "Waypoint follower → omni base"]),
         ("Imitation learning", ["Front + wrist images, arm joints", "Turn + creep until the cube is centred",
                                 "ACT policy [1]: 100 joint targets", "Pick / drop → next step"])]
for i, (lane, boxes) in enumerate(lanes):
    y = 300 + i * 225
    rect(s, 96, y, 300, 170, VIOLET, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.08)
    text(s, 116, y, 260, 170, lane, size=28, color=WHITE, bold=True, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
    for j, b in enumerate(boxes):
        bx = 450 + j * 350
        rect(s, bx, y + 20, 300, 130, TINT, line=LAV, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
        text(s, bx + 18, y + 20, 264, 130, b, size=23, color=INK, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)
        if j:
            arrow(s, bx - 48, y + 85, bx - 4, y + 85)
    arrow(s, 400, y + 85, 446, y + 85)

# 3 · setup
s = slide("Setup", "A $500 robot, a phone on the ceiling and paper markers",
          "One map frame on the floor below wall marker M2. Five wall markers give the robot absolute position; "
          "four floor tags calibrate the overhead phone so its pixels map to the floor. The robot is a LeKiwi "
          "omni base with an SO-101 arm, and everything runs on a four-core mini PC without a GPU.")
image(s, DIA / "frames_nyu.png", 96, 200, 760, 790)
rows = [("Robot", "LeKiwi omni base + SO-101 arm (5 joints + gripper), 4-core mini PC, no GPU"),
        ("Cameras", "front (markers, cubes) · wrist (grasp) · overhead phone, 2.41 m up (map, cubes, robot)"),
        ("Map frame", "floor below wall marker M2 · 5 wall ArUco markers · 4 floor tags (30–33)"),
        ("Data", "279 teleoperated pick demos · a ROS bag of every real run · MuJoCo model of the room")]
for i, (k, v) in enumerate(rows):
    y = 220 + i * 190
    rect(s, 920, y, 904, 165, TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06)
    rect(s, 920, y, 10, 165, VIOLET)
    text(s, 960, y + 20, 840, 36, k.upper(), size=21, color=VIOLET, bold=True)
    text(s, 960, y + 62, 840, 100, v, size=26, color=INK)

# 4 · localization
s = slide("Localization · why, how, what we got", "EKF on wall markers: 2.9 cm in simulation, 7.8 cm on the real robot",
          "Why: the robot can start anywhere and the wheels slip, and both A* and the pick need a good pose. How: an "
          "EKF fuses odometry with the range, bearing and facing of known wall markers; the overhead camera re-seeds it "
          "when they disagree by more than 12 cm. Result: in simulation the EKF stays within 2.9 cm RMSE of the ground "
          "truth. On the real robot there is no ground truth, so we compare with the overhead camera at every stop of the "
          "last five runs: median 6.5 cm, RMSE 7.8 cm over 45 stops. The plot shows it is mostly a fixed offset "
          "that depends on the marker in view: about 5 cm one way when the robot sees M4, about 6 cm the other way with "
          "M2. That points at small errors in the marker map and marker range, not filter noise; and the overhead "
          "reference itself finds the robot's body on a 5 cm grid.")
cards(s, [("Why", "Robot starts anywhere, wheels slip; A* and the pick need a pose good to a few cm."),
          ("How", "EKF [3]: odometry + range, bearing, facing of 5 known markers [4]; the overhead camera re-seeds it."),
          ("What we got", "Sim: 2.9 cm RMSE vs ground truth. Real, last 5 runs: 7.8 cm vs the overhead camera, "
                          "mostly a fixed offset per marker in view (plot).")])
image(s, FIG / "loc_sim_vs_real.png", 650, 445, 620, 575)
for x, label, big, small in ((96, "SIMULATION", "2.9 cm", "EKF RMSE vs ground truth\nmedian 2.6 cm, max 5.5 cm"),
                             (1310, "REAL ROBOT · LAST 5 RUNS", "7.8 cm", "EKF RMSE vs overhead camera\nmedian 6.5 cm, 45 stops")):
    rect(s, x, 470, 514, 500, TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.05)
    rect(s, x, 470, 10, 500, VIOLET)
    text(s, x + 40, 510, 450, 40, label, size=22, color=VIOLET, bold=True)
    text(s, x + 40, 570, 450, 140, big, size=96, color=INK, bold=True)
    text(s, x + 40, 720, 450, 200, small.split("\n"), size=24, color=BODY, spacing=1.3)

# 5 · task planning
s = slide("Task planning · why, how, what we got", "The LLM states the goal; a classical planner finds the steps",
          "Why: users say goals, and an LLM writing the steps itself sometimes skips or invents steps. How: the LLM "
          "only writes a PDDL goal, and a breadth-first planner finds the go_to, pick and place steps; it knows which "
          "cube is held, so 'drop it at red' works. Result: 60 of 60 requests gave valid plans, against 53 of 60 when "
          "the LLM writes the steps and 14 of 20 for a rule-based parser. Live planning took 8 to 16 seconds.")
cards(s, [("Why", "Users give goals, not steps. An LLM writing steps directly skips or invents some."),
          ("How", "LLM+P [2]: the LLM writes only a PDDL goal; BFS finds go_to / pick / place. It knows the held "
                  "cube, so drops work."),
          ("What we got", "60/60 valid plans (LLM steps 53/60, rules 14/20). Live: 8–16 s, every request right the "
                          "first time.")])
image(s, FIG / "e2_planning.png", 96, 455, 1728, 560)

# 6 · navigation
s = slide("Navigation · why, how, what we got", "A* path following: 2.0 cm in simulation, 2.2 cm on the real robot",
          "Why: the room has chairs and tables, and the robot must stop where the arm can reach the cube. How: the "
          "overhead camera and the front camera build an occupancy grid, A* plans with a clearance cost, and a "
          "holonomic waypoint follower drives. Left: the planned path and the driven path, in simulation (true pose) "
          "and on the real robot (EKF pose). Right: distance from the A* path while driving: 2.0 cm for the simulated "
          "mission and 2.2 cm over all legs of the last five real runs. At the cube, one turn and a short creep put it "
          "in the gripper's reach.")
cards(s, [("Why", "Avoid furniture and stop where the arm reaches the cube."),
          ("How", "Overhead + front camera grid [7] → A* [6] with clearance → holonomic follower. At the cube: one "
                  "turn + creep."),
          ("What we got", "Off the A* path while driving: sim mission 2.0 cm, real (last 5 runs) 2.2 cm.")])
image(s, FIG / "path_sim_vs_real.png", 96, 450, 1130, 570)
image(s, FIG / "tracking_sim_vs_real.png", 1250, 450, 574, 570)

# 7 · imitation learning: why and how
s = slide("Imitation learning · why and how", "ACT learns the grasp from 279 demonstrations",
          "Why: a 3 cm cube with a cheap arm. Calibration and kinematic errors are larger than the cube, so a "
          "scripted grasp misses. How: 279 teleoperated demonstrations with a leader arm, about evenly across the three "
          "colours. ACT predicts the next 100 joint targets from the front and wrist images and the joint angles. "
          "Training: the loss keeps falling to the end; the normalized action error goes from about 0.10 to 0.054 "
          "between 147 thousand and 235 thousand updates, and we deploy the 235 thousand checkpoint.")
cards(s, [("Why", "3 cm cube, cheap arm: calibration and kinematic errors are bigger than the cube."),
          ("How", "ACT [1] (LeRobot [8]): front + wrist images and joints → next 100 joint targets (3.3 s)."),
          ("Training", "Action error 0.10 → 0.054 (normalized L1) from 147k to 235k updates, effective batch 8. "
                       "235k deployed.")], h=210)
image(s, FIG / "il_dataset.png", 96, 435, 470, 580)
image(s, FIG / "il_training_loss.png", 600, 435, 1224, 580)

# 8 · imitation learning: what we got
s = slide("Imitation learning · what we got", "Close to the demonstrations offline; 1 pick in 4 tries on the robot",
          f"Offline, on recorded demonstrations, the predicted joints follow the operator's: the arm joints are off "
          f"by {il['mean']:.1f} degrees on average, and the 235 thousand checkpoint beats the 200 thousand one on "
          f"shoulder pan, elbow and gripper. On the real robot, over the last five runs, ACT needed several tries: 4 "
          f"picks in 26 tries, and 3 in 12 with the room as in training (door closed). Each prediction takes about "
          f"{il['latency']:.1f} s on the CPU, and that, plus sensitivity to the scene, is what limits it.")
cards(s, [("Offline", f"Arm joints {il['mean']:.1f}° from the operator on average; 235k beats 200k on pan, "
                      f"elbow, gripper."),
          ("Real robot", "Last 5 runs: 4 picks in 26 tries; 3 in 12 with the door closed, as in training."),
          ("Why not more", f"CPU only: {il['latency']:.1f} s per prediction. Sensitive to the scene (door open "
                           f"or closed).")], h=210)
image(s, FIG / "il_offline.png", 96, 430, 1110, 590)
image(s, FIG / "act_last5.png", 1230, 445, 594, 570)

# 9 · full missions
s = slide("Full missions · simulation vs real", "Full missions: 7/7 in simulation, 3 of the last 5 real runs end to end",
          "Left, the simulator: the MuJoCo model of the robot and room running a typed, LLM-planned mission (red "
          "cube to the tray, then home). Right, the real robot during the drop mission: the live map with the A* path "
          "and pose, and the front and wrist camera views at the pick. The table is the last five real runs: runs 1 "
          "and 2 with the door open, 3 to 5 with the room as in training. Three finished end to end; run 2 never got "
          "the cube; run 5 picked and dropped it, then the battery sagged on the way home. Videos are in the "
          "recordings folder.")
for x, label, path, cap in ((96, "SIMULATION · MuJoCo model of the room", FIG / "sim_mission_frame.jpg",
                             "LLM-planned “red cube to the tray, then home”: true path (green) vs estimate (blue)."),
                            (984, "REAL ROBOT · LeKiwi + SO-101 in the classroom", UP / "live_view_pick.png",
                             "Run 5 at the pick: live map, A* path and pose; front and wrist cameras.")):
    text(s, x, 192, 840, 34, label, size=21, color=VIOLET, bold=True)
    rect(s, x, 230, 840, 300, TINT)
    image(s, path, x + 6, 236, 828, 288)
    text(s, x, 538, 840, 34, cap, size=18, color=MUTED)
table(s, [("Run", "Typed request", "Result", "Time", "ACT tries"),
          ("Sim", "7 requests: go to / bring a cube to the tray / go home", "7/7 done", "2–104 s", "scripted"),
          ("1", "Go to violet, pick it up, come back home (door open)", "done", "178 s", "1 pick / 5"),
          ("2", "Go to violet, pick it up, come back home (door open)", "no pick", "267 s", "0 / 9"),
          ("3", "Go to violet, pick it up, come back home", "done", "102 s", "1 / 2"),
          ("4", "Go to yellow, pick it up, go to red", "done", "152 s", "1 / 4"),
          ("5", "Go to violet, pick it, drop it at red, go home", "pick + drop; home: battery", "232 s", "1 / 6")],
      96, 588, [110, 820, 380, 170, 248], row_h=56, size=19)

# 10 · conclusions and references
s = slide("Conclusions", "What we take away",
          "Four takeaways. Let the LLM state the goal and a planner find the steps. Navigation transfers from "
          "simulation almost unchanged; localization loses accuracy on the real robot, measured against a reference "
          "that is itself good to a few centimetres. A phone on the ceiling is a cheap reference and re-seeding "
          "source. And the imitation-learned grasp is the bottleneck: close to the demonstrations offline, but it "
          "needs several tries on the robot.")
points = [("Plan goals, not steps. ", "LLM + PDDL: 60/60 plans."),
          ("Navigation transfers; localization doesn't fully. ", "Path following 2.0 vs 2.2 cm; EKF 2.9 → 7.8 cm "
                                                                  "against a ~5 cm reference."),
          ("An overhead phone is a cheap reference. ", "It re-seeds the EKF, maps the room and measured our results."),
          ("Imitation learning is the bottleneck. ", "1.9° from the demos offline, but 3 picks in 12 tries on the robot. "
                                                  "Next: more demos, a GPU.")]
for i, (a, b) in enumerate(points):
    y = 210 + i * 190
    rect(s, 96, y, 72, 72, VIOLET, shape=MSO_SHAPE.OVAL)
    text(s, 96, y, 72, 72, str(i + 1), size=34, color=WHITE, bold=True, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 196, y + 2, 880, 170, [[(a, True, INK)], [(b, False, BODY)]], size=27, spacing=1.1)
refs = ["[1] T. Z. Zhao, V. Kumar, S. Levine, and C. Finn, “Learning fine-grained bimanual manipulation with low-cost hardware,” in Proc. RSS, 2023.",
        "[2] B. Liu et al., “LLM+P: Empowering large language models with optimal planning proficiency,” arXiv:2304.11477, 2023.",
        "[3] S. Thrun, W. Burgard, and D. Fox, Probabilistic Robotics. MIT Press, 2005.",
        "[4] S. Garrido-Jurado et al., “Automatic generation and detection of highly reliable fiducial markers under occlusion,” Pattern Recognit., vol. 47, no. 6, 2014.",
        "[5] Z. Zhang, “A flexible new technique for camera calibration,” IEEE TPAMI, vol. 22, no. 11, 2000.",
        "[6] P. E. Hart, N. J. Nilsson, and B. Raphael, “A formal basis for the heuristic determination of minimum cost paths,” IEEE TSSC, vol. 4, no. 2, 1968.",
        "[7] A. Elfes, “Using occupancy grids for mobile robot perception and navigation,” Computer, vol. 22, no. 6, 1989.",
        "[8] R. Cadene et al., “LeRobot: State-of-the-art machine learning for real-world robotics in PyTorch,” GitHub, 2024."]
rect(s, 1130, 200, 694, 800, TINT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.03)
text(s, 1160, 222, 640, 36, "REFERENCES", size=20, color=VIOLET, bold=True)
text(s, 1160, 270, 640, 720, refs, size=20, color=BODY, spacing=1.05, after=7)

out = ROOT / "RoomRunner_final_presentation.pptx"
prs.save(out)
print(f"{len(prs.slides)} slides -> {out}")
print({k: round(v, 2) for k, v in il.items()})
