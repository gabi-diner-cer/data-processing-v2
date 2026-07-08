import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from draft_technology_mapping import OUT_PATH, TECHNOLOGY_ROOT

PARAMETER_BLOCK = [
    "available", "unavailable", "market_share_total", "market_share_new_max",
    "market_share_new_min", "lifetime", "output", "currency", "fcc",
    "capital_recovery", "fom", "service_request", "emissions",
    "emissions_biomass", "emissions_removal",
]
PARAMETER_FIELDS = ["context", "sub_context", "target", "value_type", "value", "unit", "by_year", "by_region", "source", "note"]


def render_yaml(technology, branch, unit):
    lines = [
        f'technology: "{technology}"',
        f'branch: "{branch}"',
        f'unit: "{unit}"',
        "note: ",
        "parameter: ",
    ]
    for param in PARAMETER_BLOCK:
        lines.append(f"    {param}: ")
        for field in PARAMETER_FIELDS:
            lines.append(f"        {field}: ")
    return "\n".join(lines) + "\n"


def main():
    sector_names = sys.argv[1:]
    if not sector_names:
        print("Usage: python generate_technology_yamls.py <Sector1> [Sector2 ...]")
        return

    df = pd.read_csv(OUT_PATH, dtype=str, keep_default_na=False)
    df = df[df["sector"].isin(sector_names) & (df["hierarchy_match"] == "matched")]
    if df.empty:
        print(f"No draft rows found for sectors: {sector_names}")
        return

    written, skipped_folder, skipped_unresolved = 0, 0, 0

    # transportation_passenger/product/urban is hand-curated with cleaned-up technology
    # names that don't match the mechanical snake_case of the raw fixed_data names, so a
    # plain per-file existence check wouldn't catch the overlap -- protect the whole folder.
    # general_services/* is intentionally additive (multiple sectors contribute distinct
    # technologies to the same folder, e.g. Petroleum Crude's boiler_ng.yaml alongside the
    # hand-built natural_gas_boiler.yaml), so it only needs a plain per-file check.
    PROTECTED_FOLDERS = {TECHNOLOGY_ROOT / "transportation_passenger" / "product" / "urban"}

    for _, row in df.iterrows():
        proposed_file = Path(row["proposed_file"])
        proposed_folder = proposed_file.parent

        if not row["unit"]:
            skipped_unresolved += 1
            continue

        if proposed_folder in PROTECTED_FOLDERS and proposed_folder.exists() and any(proposed_folder.glob("*.yaml")):
            skipped_folder += 1
            continue

        if proposed_file.exists():
            skipped_folder += 1
            continue

        proposed_folder.mkdir(parents=True, exist_ok=True)
        content = render_yaml(row["technology"], row["proposed_branch"], row["unit"])
        proposed_file.write_text(content, encoding="utf-8")
        written += 1

    print(f"{written} written, {skipped_folder} skipped (existing folder), {skipped_unresolved} skipped (unresolved)")


if __name__ == "__main__":
    main()
