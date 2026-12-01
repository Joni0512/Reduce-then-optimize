# 2026-11-24: single slide listing all Pair-Pruner (RequestGraphPruner) input features: 10 edge features per request pair + 9 node features per request (name + explanation).
# Sources: rtv_solver/pipeline/request_graph_feature_builder.py (NODE_FEATURES, _BASE_EDGE_FEATURES, add_edge_features, _window_overlap, _direction_similarity),
#          rtv_solver/pipeline/request_graph_pruner.py (z-score normalisation per graph). Layout copied from make_request_pruner_features_slide.py.
import sys
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

NAVY, GREY, TINT, WHITE, DARK = (RGBColor.from_string(c) for c in ("1B2A5E", "5A6178", "EEF1F8", "FFFFFF", "222222"))

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
s = prs.slides.add_slide(prs.slide_layouts[6])


def text(x, y, w, h, runs, anchor=MSO_ANCHOR.TOP, name=None):
    """runs = list of paragraphs; paragraph = list of (text, size, bold, italic, color, font) or dict(runs=..., after=pt)"""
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


text(0.6, 0.35, 12, 0.7, [[("Pair-Pruner Input Features", 34, True, False, NAVY, "Cambria")]], name="title")
text(0.6, 1.05, 12, 0.4, [[("10 edge features per request pair, plus 9 node features per request; no vehicle information", 15, False, True, GREY, "Calibri")]], name="subtitle")

rows = [
    ("Space", "pickup_distance", "Distance between the two pickup locations"),
    ("Space", "dropoff_distance", "Distance between the two dropoff locations"),
    ("Time", "pickup_time_difference", "Absolute difference of the earliest pickup times"),
    ("Time", "latest_pickup_time_difference", "Absolute difference of the latest pickup times"),
    ("Time", "pickup_window_overlap_seconds", "Length of the overlap of the two pickup time windows"),
    ("Time", "pickup_window_overlap_ratio", "Pickup window overlap divided by the union of both windows"),
    ("Geometry", "direction_similarity", "Cosine similarity of the two pickup-to-dropoff direction vectors (0 if a vector has length 0)"),
    ("Geometry", "cross_pickup1_dropoff2_distance", "Distance from pickup of request 1 to dropoff of request 2"),
    ("Geometry", "cross_pickup2_dropoff1_distance", "Distance from pickup of request 2 to dropoff of request 1"),
    ("Geometry", "trip_distance_difference", "Absolute difference of the two direct pickup-to-dropoff distances"),
]
col_w = [1.0, 3.15, 4.6]
RH = 0.42
gt = s.shapes.add_table(len(rows) + 1, 3, Inches(0.6), Inches(1.65), Inches(sum(col_w)), Inches(RH * (len(rows) + 1)))
gt.name = "edge_feature_table"
tbl = gt.table
tbl.first_row = False
tbl.horz_banding = False
for i, w in enumerate(col_w):
    tbl.columns[i].width = Inches(w)
for r in tbl.rows:
    r.height = Inches(RH)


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


for c, h in enumerate(("Group", "Edge feature", "Explanation")):
    cell(0, c, h, 12, True, WHITE, NAVY)
for i, (g, f, e) in enumerate(rows, start=1):
    fill = WHITE if i % 2 == 1 else TINT
    cell(i, 0, g, 11, False, GREY, fill)
    cell(i, 1, f, 12, True, NAVY, fill)
    cell(i, 2, e, 11, False, DARK, fill)

# right panel: node features
panel = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.65), Inches(1.65), Inches(3.1), Inches(4.62))
panel.name = "node_panel"
panel.adjustments[0] = 0.04
panel.fill.solid()
panel.fill.fore_color.rgb = TINT
panel.line.fill.background()
panel.shadow.inherit = False
text(9.85, 1.78, 2.75, 0.4, [[("Node features", 16, True, False, NAVY, "Cambria")]], name="node_title")
nodes = ["pickup_lat", "pickup_lon", "dropoff_lat", "dropoff_lon", "earliest_pickup_time", "pickup_window_length",
         "trip_distance_euclidean", "wheelchair", "local_request_count_10min *"]
text(9.85, 2.3, 2.75, 2.7, [{"runs": [(n, 12, True, False, NAVY, "Calibri")], "after": 3} for n in nodes], name="node_list")
text(9.85, 5.15, 2.75, 1.05, [[("The same 9 base features as in the Request Pruner (without urgency and context features).", 11, False, True, GREY, "Calibri")]], name="node_note")

text(0.6, 6.55, 12.15, 0.6, [[("* Constant 0 for SF/NYC (geographic coordinates), so it carries no information there. Distances are haversine in m for SF/NYC and Euclidean in flat grid units for Li&Lim. All node and edge features are z-score normalised per request graph. Two optional edge features (dropoff_window_overlap_seconds/ratio) exist but are OFF by default (10 edge features).", 11, False, True, GREY, "Calibri")]], name="footnote")
text(0.6, 7.22, 12.15, 0.22, [[("Source: request_graph_feature_builder.py (NODE_FEATURES, _BASE_EDGE_FEATURES), request_graph_pruner.py", 10, False, False, GREY, "Calibri")]], name="source")

prs.save(sys.argv[1])
print("written", sys.argv[1])
