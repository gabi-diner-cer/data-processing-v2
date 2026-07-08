import re
import sys
from pathlib import Path

import pandas as pd

# Read-only input source; nothing under c:\cims is ever written to by this script.
FIXED_DATA_ROOT = Path(r"C:\cims\data\raw_data\fixed_data")

TECHNOLOGY_ROOT = Path(r"c:\technology")
HIERARCHY_CSV = TECHNOLOGY_ROOT / "cims_hierarchy.csv"
OUT_PATH = TECHNOLOGY_ROOT / "_scripts" / "draft_technology_mapping.csv"

# Real demand-side sectors, from mappings_conversions/sector_map.csv.
# (Excludes non-sector reference folders like DCC/DIC/FIC, exogenous demand/prices,
# fuels, market share limits, transmission, CIMS_base.)
SECTORS = [
    "Agriculture", "Biodiesel", "Chemical Products", "Coal Mining", "Commercial",
    "Construction", "Electricity", "Ethanol", "Forestry", "Hydrogen",
    "Industrial Minerals", "Iron and Steel", "Light Industrial", "Metal Smelting",
    "Mining", "Natural Gas", "Petroleum Crude", "Petroleum Refining",
    "Pulp and Paper", "Residential", "Transportation Freight",
    "Transportation Passenger", "Waste",
]

# fixed_data folder name -> cims_hierarchy.csv sector prefix, where they differ.
SECTOR_HIERARCHY_PREFIX = {
    "Chemical Products": ".Chemicals",
    "Metal Smelting": ".Metal.Smelting",
}

# Service names that recur identically (same node name) across many sectors' ".Service."
# branches -- generic building/facility equipment rather than sector-specific production
# process. These live under general_services/ instead of being duplicated per sector.
# NOTE: "methane_blend" was deliberately excluded after checking real values -- its "NG"
# technology has wildly different output/fcc across sectors (Commercial output=10 vs Light
# Industrial output=482500), so despite the shared name it's sector-specific blend/consumption
# data, not shared equipment. Consolidating it would silently overwrite one sector's data
# with another's.
GENERAL_SERVICE_KEYS = {"steam", "hvac", "lighting", "machine_drive", "ccs"}

PREFERRED_REGIONS = ["AB", "ON", "BC", "QC"]


def snake(label):
    label = label.strip().lower()
    label = re.sub(r"[^a-z0-9]+", "_", label)
    return label.strip("_")


def load_hierarchy():
    """Load cims_hierarchy.csv into {sector_prefix: {last_segment_lower: [path_segments]}}."""
    nodes = pd.read_csv(HIERARCHY_CSV)["code"].dropna().tolist()
    by_sector = {}
    for node in nodes:
        segments = [seg for seg in node.split(".") if seg.strip()]
        if not segments:
            continue
        sector_prefix = "." + segments[0]
        leaf_map = by_sector.setdefault(sector_prefix, {})
        last = segments[-1].strip().lower()
        leaf_map.setdefault(last, []).append(segments)
    return by_sector


def sector_hierarchy_leaf_map(hierarchy_by_sector, sector_name):
    prefix = SECTOR_HIERARCHY_PREFIX.get(sector_name, "." + sector_name)
    return hierarchy_by_sector.get(prefix, {})


# Some sectors' fixed_data filenames have extra suffixes (e.g. Natural Gas's
# "natural gas_AB_fixed.csv"), so the region code isn't reliably the last "_"-split token.
# Search all underscore/space-separated tokens for a known region code instead.
REGION_CODES = {"AB", "BC", "MB", "NB", "NL", "NS", "NT", "NU", "ON", "PE", "QC", "SK", "YT", "CAN", "AT", "ROW"}


def extract_region(filename_stem):
    tokens = re.split(r"[_\s]+", filename_stem)
    for token in reversed(tokens):
        if token.upper() in REGION_CODES:
            return token
    return tokens[-1]


def find_region_file(sector_folder):
    csv_files = list(sector_folder.glob("*.csv"))
    by_region = {extract_region(p.stem).upper(): p for p in csv_files}
    for region in PREFERRED_REGIONS:
        if region in by_region:
            return by_region[region]
    candidates = sorted(csv_files)
    if candidates:
        return candidates[0]
    return None


def branch_to_path_segments(branch, region):
    prefix = f"CIMS.CAN.{region}."
    if branch.startswith(prefix):
        branch = branch[len(prefix):]
    return [snake(seg) for seg in branch.split(".") if seg.strip()]


# fixed_data occasionally uses a colloquial label for a concept the hierarchy names
# differently (verified against real branches, not guessed): "Production" is Biodiesel/
# Ethanol's word for the ".Product" branch itself, and "Motive Power" is some sectors'
# word for "Machine Drive".
LEAF_ALIASES = {"production": "product", "motive power": "machine drive"}


def resolve_hierarchy_path(leaf_map, branch_segments):
    """Match a fixed_data branch's innermost segment(s) to a leaf node in cims_hierarchy.csv.

    fixed_data wraps technologies in ad hoc grouping labels (e.g. "Process", or an extra
    sub-label like "Ventilation AC" under "HVAC") that don't exist in the real hierarchy, so
    this walks outward from the innermost segment until something matches. When a name is
    ambiguous (matches multiple hierarchy nodes), it disambiguates using how much of the
    fixed_data path's tail overlaps each candidate's own tail.

    Returns (matched_segments, status, skipped_segments). skipped_segments are the fixed_data
    segments dropped while walking outward (e.g. "General Area" under "Lighting") -- the
    caller re-appends these so distinct sub-contexts with genuinely different data (verified:
    Commercial's General Area vs High Bay lighting have different costs) don't collide into
    one file.
    """
    segments = [s.strip().lower() for s in branch_segments if s.strip()]
    if len(segments) < 2:
        return None, "no match: branch has no sub-sector segment", []

    candidates, trial = None, None
    for depth in range(1, min(4, len(segments)) + 1):
        trial = segments[: len(segments) - depth + 1]
        leaf_name = LEAF_ALIASES.get(trial[-1], trial[-1])
        candidates = leaf_map.get(leaf_name)
        if candidates:
            break

    if not candidates:
        return None, f"no match: '{branch_segments[-1]}' not found in hierarchy", []

    skipped = segments[len(trial):]

    if len(candidates) == 1:
        return [snake(s) for s in candidates[0]], "matched", skipped

    def tail_overlap(candidate_segments):
        cand = [s.strip().lower() for s in candidate_segments]
        n, i, j = 0, len(trial) - 1, len(cand) - 1
        while i >= 0 and j >= 0 and trial[i] == cand[j]:
            n += 1
            i -= 1
            j -= 1
        return n

    scored = [(tail_overlap(c), c) for c in candidates]
    best_score = max(s for s, _ in scored)
    best = [c for s, c in scored if s == best_score]
    if len(best) == 1:
        return [snake(s) for s in best[0]], "matched", skipped
    return [snake(s) for s in best[0]], f"ambiguous: {len(best)} hierarchy nodes named '{branch_segments[-1]}' (tied context)", skipped


def parent_service_provide_unit(full_df, branch):
    """The tech unit should match the parent branch's own service_provide unit
    (per c:\\technology\\README.md); fixed_data marks this explicitly as the
    literal placeholder "node unit" in a tech's output row."""
    parent_rows = full_df[
        (full_df["Branch"] == branch)
        & (full_df["Technology"].str.strip() == "")
        & (full_df["Parameter"].str.strip().str.lower() == "service_provide")
    ]
    units = [u for u in parent_rows["Unit"].astype(str).str.strip() if u and u.lower() != "nan"]
    return units[0] if units else ""


def technology_unit(full_df, branch, tech_rows):
    match = tech_rows[tech_rows["Parameter"].str.strip().str.lower() == "output"]
    units = [u for u in match["Unit"].astype(str).str.strip() if u and u.lower() != "nan"]
    if units and units[0].lower() != "node unit":
        return units[0], "own output row"

    parent_unit = parent_service_provide_unit(full_df, branch)
    if parent_unit:
        return parent_unit, "parent service_provide"
    return "", "unresolved"


def read_csv_any_encoding(path):
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return pd.read_csv(path, dtype=str, keep_default_na=False, encoding=encoding)
        except UnicodeDecodeError:
            continue
    return None


def discover_sector(sector_name, hierarchy_by_sector):
    sector_folder = FIXED_DATA_ROOT / sector_name
    region_file = find_region_file(sector_folder)
    if region_file is None:
        return None, f"No CSV files found in {sector_folder}"

    region = extract_region(region_file.stem)
    full_df = read_csv_any_encoding(region_file)
    if full_df is None:
        return None, f"Could not decode {region_file}"
    if "Technology" not in full_df.columns:
        return None, f"{region_file} missing expected 'Technology' column"
    df = full_df[full_df["Technology"].str.strip() != ""]

    if df.empty:
        return [], f"{sector_name} ({region_file.name}): no Technology rows found"

    leaf_map = sector_hierarchy_leaf_map(hierarchy_by_sector, sector_name)

    # Core parameters that indicate a genuinely complete technology definition, as opposed
    # to a thin "echo" row (e.g. fixed_data sometimes lists market_share_total/service_request
    # for a technology at its *parent's* branch too, redundant with the full definition one
    # level deeper -- seen concretely in Ethanol's Corn/Cellulosic).
    CORE_PARAMS = {"lifetime", "output", "available", "fcc"}

    candidates = []
    for (branch, technology), group in df.groupby(["Branch", "Technology"], sort=False):
        fixed_data_segments = branch_to_path_segments(branch, region)
        hierarchy_segments, match_status, skipped_segments = resolve_hierarchy_path(leaf_map, branch.split("."))
        # Skipped segments (e.g. "General Area" dropped while walking up to "Lighting") get
        # re-appended so distinct sub-contexts with genuinely different data don't collide.
        parent_segments = (hierarchy_segments + [snake(s) for s in skipped_segments]) if hierarchy_segments else fixed_data_segments

        # e.g. ["petroleum_crude", "service", "steam"] -> general_services/steam
        # (drop the sector name and the "service" segment; keep any sub-category, e.g. ccs/ccs_coal)
        if len(parent_segments) >= 3 and parent_segments[1] == "service" and parent_segments[2] in GENERAL_SERVICE_KEYS:
            final_segments = parent_segments[2:]
            proposed_folder = TECHNOLOGY_ROOT / "general_services" / Path(*final_segments)
        else:
            final_segments = parent_segments
            proposed_folder = TECHNOLOGY_ROOT / Path(*final_segments)

        # branch is the PARENT node only -- it never includes the technology's own name
        # (matches the hand-built examples, e.g. natural_gas_boiler.yaml's branch: ".steam").
        proposed_branch = "." + ".".join(final_segments)
        tech_segment = snake(technology)
        proposed_file = proposed_folder / f"{tech_segment}.yaml"
        unit, unit_source = technology_unit(full_df, branch, group)
        richness = len(set(group["Parameter"].str.strip().str.lower()) & CORE_PARAMS)
        candidates.append((
            richness,
            {
                "sector": sector_name,
                "source_branch_suffix": branch.split(".", 3)[-1] if branch.count(".") >= 3 else branch,
                "technology": technology,
                "hierarchy_match": match_status,
                "proposed_branch": proposed_branch,
                "proposed_file": str(proposed_file),
                "unit": unit,
                "unit_source": unit_source,
                "already_exists": proposed_file.exists(),
            },
        ))

    # Same technology name resolving to >1 branch AND one branch is an ancestor of the
    # other (e.g. ".ethanol.product" vs ".ethanol.product.corn") -- that's a thin parent-level
    # echo alongside the real definition one level deeper, so keep only the richest. Same
    # name at *unrelated* branches (e.g. two different "Boiler" technologies elsewhere in the
    # sector) is a legitimate coincidence, not a duplicate -- keep both.
    by_technology = {}
    for richness, row in candidates:
        by_technology.setdefault(row["technology"], []).append((richness, row))

    rows = []
    for technology, entries in by_technology.items():
        if len(entries) == 1:
            rows.append(entries[0][1])
            continue
        related, unrelated = [], []
        for richness, row in entries:
            segs = row["proposed_branch"].strip(".").split(".")
            is_related = any(
                segs != other_row["proposed_branch"].strip(".").split(".")
                and (
                    other_row["proposed_branch"].strip(".").split(".")[: len(segs)] == segs
                    or segs[: len(other_row["proposed_branch"].strip(".").split("."))] == other_row["proposed_branch"].strip(".").split(".")
                )
                for other_richness, other_row in entries
            )
            (related if is_related else unrelated).append((richness, row))
        if related:
            rows.append(max(related, key=lambda item: item[0])[1])
        rows.extend(row for richness, row in unrelated)
    return rows, None


def main():
    sector_names = sys.argv[1:] or SECTORS
    hierarchy_by_sector = load_hierarchy()
    all_rows = []
    for sector_name in sector_names:
        try:
            rows, err = discover_sector(sector_name, hierarchy_by_sector)
        except Exception as exc:
            print(f"[{sector_name}] ERROR: {exc}")
            continue
        if err:
            print(f"[{sector_name}] {err}")
        if rows:
            all_rows.extend(rows)

    if not all_rows:
        return

    out_df = pd.DataFrame(all_rows)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(out_df)} draft technology rows -> {OUT_PATH}")


if __name__ == "__main__":
    main()
