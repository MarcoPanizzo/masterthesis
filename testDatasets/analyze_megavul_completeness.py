import json
from collections import Counter
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape


FIELDS = ("cvss_base_score", "cvss_base_severity")
SEVERITY_ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}


def display_value(value: Any) -> str:
    if value is None:
        return "<missing or null>"
    return str(value)


def graph_values(field: str, counts: Counter[Any]) -> list[tuple[Any, int]]:
    if field == "cvss_base_severity":
        return sorted(
            counts.items(),
            key=lambda item: (SEVERITY_ORDER.get(str(item[0]), len(SEVERITY_ORDER)), str(item[0])),
        )
    return sorted(counts.items(), key=lambda item: float(item[0]))


def print_field_report(field: str, entries: list[dict[str, Any]]) -> None:
    counts = Counter(entry.get(field) for entry in entries)
    missing_count = counts.pop(None, 0)
    present_count = len(entries) - missing_count

    print(f"\n{field}")
    print("-" * len(field))
    print(f"Entries checked: {len(entries)}")
    print(f"Entries with a value: {present_count}")
    print(f"Missing or null: {missing_count}")
    print(f"Unique values: {len(counts)}")
    print("\nValue                         Count")
    print("-" * 40)
    for value, count in counts.most_common():
        print(f"{display_value(value):<29} {count:>5}")


def write_graph(
    entries: list[dict[str, Any]], output_path: Path, dataset_name: str
) -> None:
    reports = []
    for field in FIELDS:
        counts = Counter(entry.get(field) for entry in entries)
        counts.pop(None, 0)
        reports.append((field, counts))

    width = 1400
    panel_height = 560
    height = 140 + panel_height * len(reports)
    chart_left = 230
    chart_right = 70
    chart_top = 100
    chart_bottom = 100
    chart_width = width - chart_left - chart_right
    colors = ("#2563eb", "#dc2626")
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">',
        "<style>text { font-family: sans-serif; fill: #222; } "
        ".title { font-size: 26px; font-weight: bold; } "
        ".axis-label { font-size: 18px; } .tick { font-size: 14px; } "
        ".bar-label { font-size: 12px; }</style>",
        f'<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="45" text-anchor="middle" class="title">'
        f"{escape(dataset_name)} CVSS value distribution</text>",
    ]

    for panel_index, (field, counts) in enumerate(reports):
        panel_y = 80 + panel_index * panel_height
        values = graph_values(field, counts)
        max_count = max(counts.values(), default=1)
        bar_width = chart_width / max(len(values), 1)
        chart_height = panel_height - chart_top - chart_bottom
        axis_y = panel_y + chart_top + chart_height

        svg.append(
            f'<text x="{chart_left}" y="{panel_y + 35}" class="title">'
            f"{escape(field)}</text>"
        )
        svg.append(
            f'<line x1="{chart_left}" y1="{panel_y + chart_top}" '
            f'x2="{chart_left}" y2="{axis_y}" stroke="#222"/>'
        )
        svg.append(
            f'<line x1="{chart_left}" y1="{axis_y}" '
            f'x2="{width - chart_right}" y2="{axis_y}" stroke="#222"/>'
        )

        for tick in range(5):
            value = max_count * tick / 4
            y = axis_y - chart_height * tick / 4
            svg.extend(
                (
                    f'<line x1="{chart_left - 6}" y1="{y:.1f}" '
                    f'x2="{chart_left}" y2="{y:.1f}" stroke="#222"/>',
                    f'<text x="{chart_left - 12}" y="{y + 5:.1f}" '
                    f'text-anchor="end" class="tick">{value:.0f}</text>',
                )
            )

        for index, (value, count) in enumerate(values):
            x = chart_left + index * bar_width + bar_width * 0.1
            bar_height = chart_height * count / max_count
            y = axis_y - bar_height
            bar_width_actual = bar_width * 0.8
            label = display_value(value)
            svg.extend(
                (
                    f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width_actual:.1f}" '
                    f'height="{bar_height:.1f}" fill="{colors[panel_index]}"/>',
                    f'<text x="{x + bar_width_actual / 2:.1f}" y="{axis_y + 22}" '
                    f'text-anchor="middle" class="bar-label" '
                    f'transform="rotate(-55 {x + bar_width_actual / 2:.1f} '
                    f'{axis_y + 22})">{escape(label)}</text>',
                )
            )

        svg.append(
            f'<text x="{chart_left / 2}" y="{panel_y + chart_top + chart_height / 2}" '
            f'text-anchor="middle" class="axis-label" '
            f'transform="rotate(-90 {chart_left / 2} '
            f'{panel_y + chart_top + chart_height / 2})">Number of entries</text>'
        )

    svg.append("</svg>")
    output_path.write_text("\n".join(svg), encoding="utf-8")


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Report CVSS field completeness and create a distribution graph."
    )
    parser.add_argument(
        "--graph-output",
        type=Path,
        default=Path("graph/megavul_completeness.svg"),
        help="path for the generated SVG graph (default: megavul_completeness.svg)",
    )
    args = parser.parse_args()

    json_path = Path(__file__).resolve().parent / "megavul.json"
    with json_path.open(encoding="utf-8") as file:
        entries = json.load(file)

    print(f"Dataset: {json_path.name}")
    print("=" * 80)
    print(f"Total entries: {len(entries)}")
    for field in FIELDS:
        print_field_report(field, entries)
    write_graph(entries, args.graph_output, json_path.name)
    print(f"\nGraph written to: {args.graph_output}")


if __name__ == "__main__":
    main()
