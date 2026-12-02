"""Generate the architecture diagram as an editable draw.io file and an SVG (same layout).

python docs/architecture/make_diagram.py  ->  architecture.drawio, architecture.svg
"""
import html
import os

OUT = os.path.dirname(os.path.abspath(__file__))
INK, INK2, LINE = "#191919", "#555555", "#8a8a8a"
STYLE = {  # fill, stroke
    "src": ("#f3f3f3", "#9c9c9c"),
    "compute": ("#e6f0fc", "#257de0"),
    "model": ("#ffffff", "#257de0"),
    "store": ("#e0f6f1", "#00a888"),
    "serve": ("#fdeee6", "#e76624"),
    "obs": ("#fdf4e0", "#d28e05"),
    "user": ("#f3f3f3", "#666666"),
    "opt": ("#ffffff", "#9c9c9c"),
}

# id: (x, y, w, h, kind, title, lines)
NODES = {
    "gcs": (30, 130, 190, 84, "src", "Google cluster trace 2011", ["GCS · 29 days · 45 GB", "task-level usage"]),
    "nab": (30, 505, 190, 84, "src", "NAB AWS CloudWatch", ["17 series with labelled", "anomaly windows"]),
    "ingest": (290, 140, 380, 64, "compute", "Ingest (init container)", ["stream 500 parts → machine × 5-min aggregates"]),
    "feat": (290, 240, 380, 64, "compute", "Feature engineering · Pandas", ["lags, rolling stats, horizon h, calendar, cluster load"]),
    "fc": (290, 340, 120, 130, "model", "Forecast", ["Pooled GBM 24h", "+ conformal band", "Prophet 7d", "vs baselines"]),
    "an": (420, 340, 120, 130, "model", "Anomaly", ["robust z-score", "IsolationForest", "residual CUSUM"]),
    "cap": (550, 340, 120, 130, "model", "Capacity", ["p95 rule:", "scale_up / watch", "+ breach classifier", "(logistic, 7d)"]),
    "eval": (290, 510, 380, 74, "compute", "Evaluation → model_metrics", ["rolling-origin backtest · NAB held-out series",
                                                                          "walk-forward classifier · interval coverage"]),
    "pg": (760, 300, 210, 200, "store", "PostgreSQL", ["raw_metrics", "forecasts", "anomalies", "capacity_advice",
                                                       "model_metrics", "model_runs → latest_run"]),
    "llm": (1010, 64, 200, 46, "opt", "Ollama (optional)", ["rephrases advice text only"]),
    "api": (1010, 130, 200, 110, "serve", "FastAPI × 2", ["/machines  /forecast", "/anomalies  /advisor", "/runs/latest  /metrics"]),
    "prom": (1010, 290, 200, 60, "obs", "Prometheus", ["pod discovery, 15s scrape"]),
    "graf": (1010, 400, 200, 90, "obs", "Grafana", ["Capacity dashboard (SQL)", "Service health (PromQL)"]),
    "user": (1290, 280, 150, 90, "user", "SRE / advisor", ["dashboards, API,", "capacity briefings"]),
}
GROUPS = [  # x, y, w, h, title, dashed
    (250, 30, 990, 590, "Kubernetes (kind) · Helm chart · Argo CD GitOps", False),
    (270, 92, 420, 510, "Batch pipeline · CronJob (hourly)", True),
]
# src, dst, label, dashed, polyline points, label (x, y, anchor)
EDGES = [
    ("gcs", "ingest", "", False, [(220, 172), (290, 172)], None),
    ("ingest", "feat", "", False, [(480, 204), (480, 240)], None),
    ("feat", "fc", "", False, [(350, 304), (350, 340)], None),
    ("feat", "an", "", False, [(480, 304), (480, 340)], None),
    ("feat", "cap", "", False, [(610, 304), (610, 340)], None),
    ("fc", "eval", "", False, [(350, 470), (350, 510)], None),
    ("an", "eval", "", False, [(480, 470), (480, 510)], None),
    ("cap", "eval", "", False, [(610, 470), (610, 510)], None),
    ("nab", "eval", "labels", False, [(220, 547), (290, 547)], (255, 540, "middle")),
    ("cap", "pg", "write · run_id", False, [(670, 405), (760, 405)], (715, 398, "middle")),
    ("pg", "api", "read latest_run", False, [(865, 300), (865, 185), (1010, 185)], (940, 178, "middle")),
    ("pg", "graf", "SQL", False, [(970, 445), (1010, 445)], (990, 438, "middle")),
    ("prom", "api", "scrape /metrics", False, [(1110, 290), (1110, 240)], (1118, 270, "start")),
    ("prom", "graf", "PromQL", False, [(1110, 350), (1110, 400)], (1118, 380, "start")),
    ("api", "llm", "", True, [(1110, 130), (1110, 110)], None),
    ("api", "user", "", False, [(1210, 185), (1260, 185), (1260, 305), (1290, 305)], None),
    ("graf", "user", "", False, [(1210, 445), (1260, 445), (1260, 345), (1290, 345)], None),
]


# ---------------- SVG ----------------
def svg():
    W, H = 1460, 640
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           'font-family="Inter, Helvetica, Arial, sans-serif">',
           '<defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           f'<path d="M0,0 L10,5 L0,10 z" fill="{LINE}"/></marker></defs>',
           f'<rect width="{W}" height="{H}" fill="#ffffff"/>']
    for x, y, w, h, t, dashed in GROUPS:
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="none" stroke="#b8b8b8" stroke-width="1.5"{dash}/>')
        out.append(f'<text x="{x + 12}" y="{y + 22}" font-size="13" font-weight="600" fill="{INK2}">{html.escape(t)}</text>')
    for _, _, label, dashed, pts, lab in EDGES:
        dash = ' stroke-dasharray="5 4"' if dashed else ""
        pts_s = " ".join(f"{x},{y}" for x, y in pts)
        out.append(f'<polyline points="{pts_s}" fill="none" stroke="{LINE}" stroke-width="1.6" '
                   f'stroke-linejoin="round" marker-end="url(#a)"{dash}/>')
        if label and lab:
            lx, ly, anc = lab
            out.append(f'<text x="{lx}" y="{ly}" font-size="11" fill="{INK2}" text-anchor="{anc}" '
                       f'paint-order="stroke" stroke="#ffffff" stroke-width="4">{html.escape(label)}</text>')
    for n, (x, y, w, h, kind, title, lines) in NODES.items():
        fill, stroke = STYLE[kind]
        dash = ' stroke-dasharray="5 4"' if kind == "opt" else ""
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.6"{dash}/>')
        ty = y + 22
        out.append(f'<text x="{x + w / 2}" y="{ty}" font-size="13" font-weight="700" fill="{INK}" text-anchor="middle">{html.escape(title)}</text>')
        for i, ln in enumerate(lines):
            out.append(f'<text x="{x + w / 2}" y="{ty + 18 + i * 16}" font-size="11.5" fill="{INK2}" text-anchor="middle">{html.escape(ln)}</text>')
    out.append("</svg>")
    return "\n".join(out)


# ---------------- draw.io ----------------
def drawio():
    cells = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    for i, (x, y, w, h, t, dashed) in enumerate(GROUPS):
        st = ("rounded=1;arcSize=2;whiteSpace=wrap;html=1;fillColor=none;strokeColor=#b8b8b8;verticalAlign=top;"
              f"align=left;spacingLeft=10;fontStyle=1;fontColor={INK2};" + ("dashed=1;" if dashed else ""))
        cells.append(f'<mxCell id="g{i}" value="{html.escape(t)}" style="{st}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    for n, (x, y, w, h, kind, title, lines) in NODES.items():
        fill, stroke = STYLE[kind]
        val = html.escape(f"<b>{html.escape(title)}</b><br><font style='font-size:11px' color='{INK2}'>"
                          + "<br>".join(html.escape(l) for l in lines) + "</font>")
        st = (f"rounded=1;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};fontColor={INK};"
              "verticalAlign=top;spacingTop=4;" + ("dashed=1;" if kind == "opt" else ""))
        cells.append(f'<mxCell id="{n}" value="{val}" style="{st}" vertex="1" parent="1">'
                     f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    for i, (s, d, label, dashed, pts, _) in enumerate(EDGES):
        st = (f"rounded=1;html=1;strokeColor={LINE};endArrow=block;endFill=1;"
              f"fontSize=11;fontColor={INK2};labelBackgroundColor=#ffffff;" + ("dashed=1;" if dashed else ""))
        (sx, sy), (tx, ty) = pts[0], pts[-1]
        way = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in pts[1:-1])
        way = f'<Array as="points">{way}</Array>' if way else ""
        cells.append(f'<mxCell id="e{i}" value="{html.escape(label)}" style="{st}" edge="1" parent="1" '
                     f'source="{s}" target="{d}"><mxGeometry relative="1" as="geometry">'
                     f'<mxPoint x="{sx}" y="{sy}" as="sourcePoint"/><mxPoint x="{tx}" y="{ty}" as="targetPoint"/>'
                     f'{way}</mxGeometry></mxCell>')
    return ('<mxfile host="app.diagrams.net"><diagram name="architecture"><mxGraphModel dx="1460" dy="640" grid="1" '
            'gridSize="10" page="0"><root>' + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")


if __name__ == "__main__":
    with open(os.path.join(OUT, "architecture.svg"), "w") as f:
        f.write(svg())
    with open(os.path.join(OUT, "architecture.drawio"), "w") as f:
        f.write(drawio())
    print("written")
