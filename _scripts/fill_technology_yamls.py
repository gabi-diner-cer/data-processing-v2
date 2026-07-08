import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from draft_technology_mapping import (
    FIXED_DATA_ROOT, TECHNOLOGY_ROOT, OUT_PATH, load_hierarchy,
    sector_hierarchy_leaf_map, resolve_hierarchy_path, read_csv_any_encoding, snake,
    GENERAL_SERVICE_KEYS, extract_region,
)

PARAMETER_BLOCK = [
    "available", "unavailable", "market_share_total", "market_share_new_max",
    "market_share_new_min", "lifetime", "output", "currency", "fcc",
    "capital_recovery", "fom", "service_request", "emissions",
    "emissions_biomass", "emissions_removal",
]
REPEATABLE = {"service_request", "emissions", "emissions_biomass", "emissions_removal"}
YEAR_COLUMNS = ["2000", "2005", "2010", "2015", "2020", "2025", "2030", "2035", "2040", "2045", "2050"]

# README.md: "csv: point to file in data/processed/; parameter, context, sub_context,
# target, by_year, and by_region will be used to index the value". One companion csv per
# technology, colocated in the same folder as its yaml file.


def clean_number(raw):
    raw = str(raw).strip().replace(",", "")
    if raw in ("", "-", "nan", "NaN"):
        return None
    try:
        val = float(raw)
    except ValueError:
        return None
    if val == int(val):
        return int(val)
    return val


def load_sector_all_regions(sector_name):
    sector_folder = FIXED_DATA_ROOT / sector_name
    frames = []
    for csv_path in sorted(sector_folder.glob("*.csv")):
        region = extract_region(csv_path.stem)
        df = read_csv_any_encoding(csv_path)
        if df is None or "Technology" not in df.columns:
            continue
        df = df[df["Technology"].str.strip() != ""].copy()
        df["Region"] = region
        prefix = f"CIMS.CAN.{region}."
        df["BranchSuffix"] = df["Branch"].apply(lambda b: b[len(prefix):] if b.startswith(prefix) else b)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def resolve_target(target_raw, hierarchy_by_sector):
    target_raw = target_raw.strip()
    if not target_raw or not target_raw.startswith("CIMS.CAN."):
        return target_raw
    parts = target_raw.split(".")
    if len(parts) < 4:
        return target_raw
    sector_name = parts[3]
    leaf_map = sector_hierarchy_leaf_map(hierarchy_by_sector, sector_name)
    segments, status, skipped = resolve_hierarchy_path(leaf_map, parts)
    if not segments:
        return target_raw
    segments = segments + [snake(s) for s in skipped]
    if len(segments) >= 3 and segments[1] == "service" and segments[2] in GENERAL_SERVICE_KEYS:
        segments = segments[2:]
    return "." + ".".join(segments)


def resolve_unit(unit_raw, tech_unit):
    """fixed_data marks a parameter's unit as the literal placeholder "node unit" when it
    should match the technology's own top-level unit (same convention as the output row)."""
    unit_raw = unit_raw.strip()
    if unit_raw.lower() == "node unit":
        return tech_unit
    return unit_raw


def summarize_instance(rows, hierarchy_by_sector, tech_filename_stem, branch, param, tech_unit):
    """One (Context, Sub_Context, Target) instance of a parameter across all regions/years.
    Returns (instance_dict, csv_rows). csv_rows is non-empty only when the value genuinely
    varies by region and/or year, per README.md's value_type: csv convention."""
    points = []  # (region, year, value)
    for _, row in rows.iterrows():
        for year in YEAR_COLUMNS:
            val = clean_number(row.get(year, ""))
            if val is not None:
                points.append((row["Region"], year, val))

    if not points:
        return None, []

    first_row = rows.iloc[0]
    context = first_row.get("Context", "").strip()
    sub_context = first_row.get("Sub_Context", "").strip()
    target = resolve_target(first_row.get("Target", ""), hierarchy_by_sector)
    source = first_row.get("Source", "").strip()
    note = first_row.get("Comments", "").strip()
    unit = resolve_unit(first_row.get("Unit", ""), tech_unit)

    distinct_values = {p[2] for p in points}
    if len(distinct_values) == 1:
        return {
            "context": context, "sub_context": sub_context, "target": target,
            "value_type": "fixed", "value": distinct_values.pop(), "unit": unit,
            "by_year": "", "by_region": "", "source": source, "note": note,
        }, []

    by_year = any(
        len({v for r, y, v in points if r == region}) > 1
        for region in {p[0] for p in points}
    )
    by_region = any(
        len({v for r, y, v in points if y == year}) > 1
        for year in {p[1] for p in points}
    )

    csv_source = f"{tech_filename_stem}.csv"
    csv_rows = [
        {
            "parameter": param, "context": context,
            "sub_context": sub_context, "target": target, "unit": unit,
            "region": region, "year": year, "value": value,
        }
        for region, year, value in points
    ]

    return {
        "context": context, "sub_context": sub_context, "target": target,
        "value_type": "csv", "value": "", "unit": unit,
        "by_year": "true" if by_year else "false",
        "by_region": "true" if by_region else "false",
        "source": csv_source, "note": note,
    }, csv_rows


def build_parameter_instances(tech_rows, hierarchy_by_sector, tech_filename_stem, branch, tech_unit):
    """{parameter_name: [instance_dict, ...]} plus this technology's companion csv rows."""
    instances = {}
    all_csv_rows = []
    # Target embeds the region code (CIMS.CAN.AB.... vs CIMS.CAN.BC....), so raw Target
    # differs per region even when it refers to the same logical branch. Resolve first so
    # grouping collapses same-target rows from different regions into one instance.
    tech_rows = tech_rows.copy()
    tech_rows["ResolvedTarget"] = tech_rows["Target"].apply(lambda t: resolve_target(t, hierarchy_by_sector))
    for param in PARAMETER_BLOCK:
        param_rows = tech_rows[tech_rows["Parameter"].str.strip().str.lower() == param]
        if param_rows.empty:
            continue
        group_cols = ["Context", "Sub_Context", "ResolvedTarget"]
        for _, group in param_rows.groupby(group_cols, sort=False, dropna=False):
            instance, csv_rows = summarize_instance(group, hierarchy_by_sector, tech_filename_stem, branch, param, tech_unit)
            if instance:
                instances.setdefault(param, []).append(instance)
            all_csv_rows.extend(csv_rows)
    return instances, all_csv_rows


def render_field_block(indent, instance):
    lines = []
    for field in ("context", "sub_context", "target", "value_type", "value", "unit", "by_year", "by_region", "source", "note"):
        value = instance.get(field, "") if instance else ""
        if value in ("", None):
            lines.append(f"{indent}{field}:")
        elif field in ("value", "by_year", "by_region") and not isinstance(value, str):
            lines.append(f"{indent}{field}: {value}")
        elif field in ("by_year", "by_region"):
            lines.append(f"{indent}{field}: {value}")
        else:
            lines.append(f'{indent}{field}: "{value}"')
    return lines


def render_yaml(technology, branch, unit, instances):
    lines = [
        f'technology: "{technology}"',
        f'branch: "{branch}"',
        f'unit: "{unit}"',
        "note:",
        "parameter:",
    ]
    for param in PARAMETER_BLOCK:
        param_instances = instances.get(param)
        if not param_instances:
            lines.append(f"    {param}:")
            lines.extend(render_field_block(" " * 8, None))
            continue
        for instance in param_instances:
            lines.append(f"    {param}:")
            lines.extend(render_field_block(" " * 8, instance))
    return "\n".join(lines) + "\n"


def is_already_filled(yaml_path):
    text = yaml_path.read_text(encoding="utf-8")
    return 'value_type: "fixed"' in text or 'value_type: "csv"' in text or 'value_type: "calculation"' in text


def main():
    sector_names = sys.argv[1:]
    if not sector_names:
        print("Usage: python fill_technology_yamls.py <Sector1> [Sector2 ...]")
        return

    hierarchy_by_sector = load_hierarchy()
    draft_df = pd.read_csv(OUT_PATH, dtype=str, keep_default_na=False)
    draft_df = draft_df[draft_df["sector"].isin(sector_names) & (draft_df["hierarchy_match"] == "matched")]

    filled, skipped_already_filled, skipped_missing_file = 0, 0, 0
    csv_row_count = 0

    for sector_name in sector_names:
        sector_df = load_sector_all_regions(sector_name)
        if sector_df.empty:
            print(f"[{sector_name}] no data loaded, skipping")
            continue

        sector_rows = draft_df[draft_df["sector"] == sector_name]
        for _, row in sector_rows.iterrows():
            yaml_path = Path(row["proposed_file"])
            if not yaml_path.exists():
                skipped_missing_file += 1
                continue
            if is_already_filled(yaml_path):
                skipped_already_filled += 1
                continue

            tech_rows = sector_df[
                (sector_df["BranchSuffix"] == row["source_branch_suffix"])
                & (sector_df["Technology"] == row["technology"])
            ]
            if tech_rows.empty:
                continue

            instances, csv_rows = build_parameter_instances(
                tech_rows, hierarchy_by_sector, yaml_path.stem, row["proposed_branch"], row["unit"]
            )

            content = render_yaml(row["technology"], row["proposed_branch"], row["unit"], instances)
            yaml_path.write_text(content, encoding="utf-8")
            filled += 1

            if csv_rows:
                out_csv = yaml_path.parent / f"{yaml_path.stem}.csv"
                pd.DataFrame(csv_rows).to_csv(out_csv, index=False)
                csv_row_count += len(csv_rows)

    print(f"\n{filled} filled, {skipped_already_filled} skipped (already filled), {skipped_missing_file} skipped (no file), {csv_row_count} processed-data rows written")


if __name__ == "__main__":
    main()
