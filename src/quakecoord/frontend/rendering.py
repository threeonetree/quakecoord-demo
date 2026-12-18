"""Dependency-free SVG renderer for the dashboard city topology."""

from html import escape

from quakecoord.frontend.models import DashboardFrame
from quakecoord.simulator.city_map import RoadStatus

ROAD_COLORS = {
    RoadStatus.OPEN: "#22c55e",
    RoadStatus.CONGESTED: "#f59e0b",
    RoadStatus.BLOCKED: "#ef4444",
}


def render_city_svg(frame: DashboardFrame, width: int = 760, height: int = 500) -> str:
    """Render roads, nodes and compact incident/resource badges as safe SVG."""
    if width < 300 or height < 240:
        raise ValueError("city canvas is too small")
    margin = 58
    xs = [node.x for node in frame.nodes]
    ys = [node.y for node in frame.nodes]
    x_span = max(xs) - min(xs) if xs else 1.0
    y_span = max(ys) - min(ys) if ys else 1.0
    x_span = x_span or 1.0
    y_span = y_span or 1.0

    def point(node_id: str) -> tuple[float, float]:
        node = next(item for item in frame.nodes if item.id == node_id)
        x = margin + (node.x - min(xs)) / x_span * (width - margin * 2)
        y = margin + (max(ys) - node.y) / y_span * (height - margin * 2)
        return x, y

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        'aria-label="Earthquake response city map" xmlns="http://www.w3.org/2000/svg">',
        '<rect width="100%" height="100%" rx="18" fill="#0f172a"/>',
    ]
    for road in frame.roads:
        x1, y1 = point(road.source)
        x2, y2 = point(road.target)
        color = ROAD_COLORS[road.status]
        dash = ' stroke-dasharray="9 7"' if road.status == RoadStatus.BLOCKED else ""
        parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="5" stroke-linecap="round"{dash}>'
            f"<title>{escape(road.source)}–{escape(road.target)} · {road.status.value} · "
            f"{road.travel_time} ticks</title></line>"
        )
    for node in frame.nodes:
        x, y = point(node.id)
        border = "#f87171" if node.active_incidents else "#38bdf8"
        parts.append(
            f'<g><circle cx="{x:.1f}" cy="{y:.1f}" r="23" fill="#1e293b" '
            f'stroke="{border}" stroke-width="4"><title>{escape(node.id)} · '
            f"incidents {node.active_incidents} · resources {node.resources}</title></circle>"
            f'<text x="{x:.1f}" y="{y + 5:.1f}" fill="#f8fafc" text-anchor="middle" '
            f'font-family="sans-serif" font-size="13" font-weight="700">{escape(node.id)}</text>'
        )
        if node.active_incidents:
            parts.append(
                f'<circle cx="{x + 21:.1f}" cy="{y - 21:.1f}" r="11" fill="#ef4444"/>'
                f'<text x="{x + 21:.1f}" y="{y - 17:.1f}" fill="white" text-anchor="middle" '
                f'font-family="sans-serif" font-size="11">{node.active_incidents}</text>'
            )
        if node.resources:
            parts.append(
                f'<rect x="{x - 31:.1f}" y="{y + 23:.1f}" width="62" height="18" rx="9" '
                f'fill="#2563eb"/><text x="{x:.1f}" y="{y + 36:.1f}" fill="white" '
                f'text-anchor="middle" font-family="sans-serif" font-size="10">'
                f"{node.resources} resources</text>"
            )
        parts.append("</g>")
    parts.append(
        '<g font-family="sans-serif" font-size="12" fill="#cbd5e1">'
        '<text x="18" y="22">Roads:</text>'
        '<text x="70" y="22" fill="#22c55e">OPEN</text>'
        '<text x="125" y="22" fill="#f59e0b">CONGESTED</text>'
        '<text x="220" y="22" fill="#ef4444">BLOCKED</text></g>'
    )
    parts.append("</svg>")
    return "".join(parts)
