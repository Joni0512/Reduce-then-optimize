# 2026-11-23: single slide listing all Request-Pruner input features (name + explanation).
# Sources: rtv_solver/pipeline/request_pruner_dataset_builder.py (BASE/URGENCY/CONTEXT lists, DEPLOYABLE_FEATURE_NAMES),
#          rtv_solver/pipeline/request_graph_feature_builder.py (base feature definitions),
#          rtv_solver/pipeline/request_pruner_dataset_builder_cand.py (4 vehicle-related features).
import sys
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

NAVY, GREY, TINT, WHITE, DARK = (RGBColor.from_string(c) for c in ("1B2A5E", "5A6178", "EEF1F8", "FFFFFF", "222222"))

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
s = prs.slides.add_slide(prs.slide_layouts[6])


def text(x, y, w, h, runs, anchor=MSO_ANCHOR.TOP, name=None):
    """runs = list of paragraphs; paragraph = list of (text, size, bold, italic, color, font)"""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, para in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if isinstance(para, dict):
            p.space_after = Pt(para.get("after", 0))
            para = para["runs"]
        for t, size, bold, italic, color, font in para:
            r = p.add_run()
            r.text = t
            r.font.size, r.font.bold, r.font.italic, r.font.name = Pt(size), bold, italic, font
            r.font.color.rgb = color
    return tb


text(0.6, 0.35, 12, 0.7, [[("Request-Pruner Input Features", 34, True, False, NAVY, "Cambria")]], name="title")
text(0.6, 1.05, 12, 0.4, [[("13 pre-solve features per (window, request) row, plus 4 optional vehicle-related features", 15, False, True, GREY, "Calibri")]], name="subtitle")

rows = [
    ("Request", "pickup_lat", "Latitude of the pickup location"),
    ("Request", "pickup_lon", "Longitude of the pickup location"),
    ("Request", "dropoff_lat", "Latitude of the dropoff location"),
    ("Request", "dropoff_lon", "Longitude of the dropoff location"),
    ("Request", "earliest_pickup_time", "Start of the request's pickup time window"),
    ("Request", "pickup_window_length", "Latest minus earliest pickup time (window width)"),
    ("Request", "trip_distance_euclidean", "Direct pickup-to-dropoff distance (haversine, in m, for SF/NYC)"),
    ("Request", "wheelchair", "Wheelchair capacity the request needs"),
    ("Request", "local_request_count_10min *", "Other active requests with pickup ≤ 10 distance units away and earliest pickup within 600 time units"),
    ("Urgency", "time_until_latest_pickup", "Latest pickup time minus current window time (slack left)"),
    ("Urgency", "time_since_earliest_pickup", "Current window time minus earliest pickup time (time waiting)"),
    ("Context", "num_active_requests", "Number of requests under consideration in this window"),
    ("Context", "requests_per_vehicle", "num_active_requests divided by the fleet size"),
]
col_w = [0.95, 2.75, 4.8]
gt = s.shapes.add_table(len(rows) + 1, 3, Inches(0.6), Inches(1.65), Inches(sum(col_w)), Inches(0.33 * (len(rows) + 1)))
gt.name = "feature_table"
tbl = gt.table
tbl.first_row = False
tbl.horz_banding = False
for i, w in enumerate(col_w):
    tbl.columns[i].width = Inches(w)
for r in tbl.rows:
    r.height = Inches(0.33)


def cell(r, c, t, size, bold, color, fill):
    ce = tbl.cell(r, c)
    ce.fill.solid()
    ce.fill.fore_color.rgb = fill
    ce.vertical_anchor = MSO_ANCHOR.MIDDLE
    ce.margin_left = ce.margin_right = Inches(0.08)
    ce.margin_top = ce.margin_bottom = Inches(0.03)
    p = ce.text_frame.paragraphs[0]
    run = p.add_run()
    run.text = t
    run.font.size, run.font.bold, run.font.name = Pt(size), bold, "Calibri"
    run.font.color.rgb = color


for c, h in enumerate(("Group", "Feature", "Explanation")):
    cell(0, c, h, 12, True, WHITE, NAVY)
for i, (g, f, e) in enumerate(rows, start=1):
    fill = WHITE if i % 2 == 1 else TINT
    cell(i, 0, g, 11, False, GREY, fill)
    cell(i, 1, f, 12, True, NAVY, fill)
    cell(i, 2, e, 11, False, DARK, fill)

# right panel: vehicle-related features
panel = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.45), Inches(1.65), Inches(3.3), Inches(4.75))
panel.name = "vehicle_panel"
panel.adjustments[0] = 0.04
panel.fill.solid()
panel.fill.fore_color.rgb = TINT
panel.line.fill.background()
panel.shadow.inherit = False
text(9.65, 1.78, 2.95, 0.4, [[("Optional: vehicle-related", 16, True, False, NAVY, "Cambria")]], name="vehicle_title")
veh = [
    ("cand_min_veh_to_pickup", "Shortest travel time from a feasible vehicle to the pickup"),
    ("cand_min_added_cost", "Smallest extra route cost over all feasible vehicles"),
    ("cand_min_cost_ratio", "Added cost relative to the time to reach the pickup (minimum over vehicles)"),
    ("cand_n_feasible_vehicles", "Number of vehicles with a feasible insertion (0 = none)"),
]
paras = []
for n, e in veh:
    paras.append([(n, 12, True, False, NAVY, "Calibri")])
    paras.append({"runs": [(e, 11, False, False, DARK, "Calibri")], "after": 8})
text(9.65, 2.25, 2.95, 3.0, paras, name="vehicle_list")
text(9.65, 5.35, 2.95, 1.1, [[("Computed after the single-request trip costs and before the ILP, so trip generation has to run first.", 11, False, True, GREY, "Calibri")]], name="vehicle_note")

text(0.6, 6.82, 12.15, 0.4, [[("* Constant 0 for SF/NYC (geographic coordinates), so it carries no information there. Two further stored columns (num_idle_vehicles_proxy, requests_per_idle_vehicle) are NOT used: they derive from the ILP result and are not available before the decision.", 11, False, True, GREY, "Calibri")]], name="footnote")
text(0.6, 7.22, 12.15, 0.22, [[("Source: request_pruner_dataset_builder.py, request_graph_feature_builder.py, request_pruner_dataset_builder_cand.py", 10, False, False, GREY, "Calibri")]], name="source")

prs.save(sys.argv[1])
print("written", sys.argv[1])
