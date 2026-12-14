"""Walk through the toy example end-to-end.

Reads rainfall at 2011 district boundaries and child-stunting at 2021
boundaries. Produces one harmonised table that can be merged, with two
options for the common base year.
"""

import pandas as pd

from harmonise import (
    harmonise_backward,
    harmonise_forward,
    validate_crosswalk,
)


def main() -> None:
    crosswalk = pd.read_csv('data/crosswalk_2011_to_2021.csv')
    rainfall_2011 = pd.read_csv('data/rainfall_2011.csv')
    health_2021 = pd.read_csv('data/health_2021.csv')
    pop_2011 = pd.read_csv('data/districts_2011.csv')[
        ['district_id_2011', 'population_2011']
    ]

    # 1. Sanity check: shares for each old district should sum to 1.
    broken = validate_crosswalk(crosswalk)
    if len(broken):
        raise SystemExit(f"Crosswalk broken:\n{broken}")

    # 2. Rebase rainfall (at 2011 boundaries) onto 2021 boundaries.
    #    Rainfall is extensive per area here: allocation uses the share.
    rainfall_at_2021 = harmonise_forward(
        rainfall_2011,
        crosswalk,
        value_cols=['rainfall_mm'],
    )

    # 3. Rebase stunting (at 2021 boundaries, a rate) back to 2011.
    #    Stunting is intensive: use a weighted average with 2011
    #    population as the weight.
    crosswalk_with_pop = crosswalk.merge(pop_2011, on='district_id_2011')
    stunting_at_2011 = harmonise_backward(
        health_2021,
        crosswalk_with_pop,
        value_cols=['stunting_rate'],
        weighted=True,
        weight_col='population_2011',
    )

    rainfall_at_2021.to_csv('output/rainfall_at_2021.csv', index=False)
    stunting_at_2011.to_csv('output/stunting_at_2011.csv', index=False)

    print("Rainfall at 2011 boundaries (input):")
    print(rainfall_2011.to_string(index=False))
    print()
    print("Rainfall rebased onto 2021 boundaries:")
    print(rainfall_at_2021.to_string(index=False))
    print()
    print("Stunting rate at 2021 boundaries (input):")
    print(health_2021.to_string(index=False))
    print()
    print("Stunting rate rebased onto 2011 boundaries "
          "(population-weighted):")
    print(stunting_at_2011.to_string(index=False))


if __name__ == '__main__':
    main()
