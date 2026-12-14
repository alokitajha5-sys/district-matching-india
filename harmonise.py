"""Harmonise Indian district panel data across boundary changes.

Two directions are supported:

  * ``harmonise_forward`` : rebase values recorded at the OLD district
    level onto NEW district boundaries. Splits are allocated using a
    share column (typically area or population share). Merges sum the
    component values. Renames pass through.

  * ``harmonise_backward`` : rebase values recorded at the NEW district
    level onto OLD boundaries. Merges are allocated using the share
    column, splits sum, renames pass through.

The crosswalk is a long table with columns
``district_id_2011``, ``district_id_2021``, ``share_of_2011_district``.
Each row says: this slice of the 2011 district corresponds to this
2021 district.

The functions are variable-agnostic. For extensive variables (counts,
totals: population, rainfall volume) the default aggregation is sum.
For intensive variables (rates, averages: stunting rate, mean
temperature) pass ``weighted=True`` with a weight column.
"""

from __future__ import annotations

import pandas as pd


def harmonise_forward(
    old_data: pd.DataFrame,
    crosswalk: pd.DataFrame,
    value_cols: list[str],
    old_id_col: str = 'district_id_2011',
    new_id_col: str = 'district_id_2021',
    share_col: str = 'share_of_2011_district',
    weighted: bool = False,
    weight_col: str | None = None,
) -> pd.DataFrame:
    """Rebase OLD-boundary values onto NEW boundaries.

    For an extensive variable (``weighted=False``), the crosswalk share
    acts as an allocation weight: a split sends share * value to each
    new district; a merge sums contributions. Values are additive.

    For an intensive variable (``weighted=True``, with ``weight_col``),
    a weighted average is computed using the share-scaled weight, so
    the mean survives aggregation.
    """
    merged = old_data.merge(crosswalk, on=old_id_col, how='left')
    if merged[new_id_col].isna().any():
        missing = merged.loc[merged[new_id_col].isna(), old_id_col].unique()
        raise ValueError(
            f"{len(missing)} old district(s) have no crosswalk entry: "
            f"{list(missing)[:5]}"
        )

    rows = []
    group_keys = [new_id_col]
    time_col = next(
        (c for c in old_data.columns if c in ('year', 'period', 'date')),
        None,
    )
    if time_col:
        group_keys.append(time_col)

    for keys, g in merged.groupby(group_keys, as_index=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_keys, keys))
        for v in value_cols:
            if weighted and weight_col:
                w = g[share_col] * g[weight_col]
                row[v] = (g[v] * w).sum() / w.sum() if w.sum() else float('nan')
            else:
                row[v] = (g[v] * g[share_col]).sum()
        rows.append(row)

    return pd.DataFrame(rows).sort_values(group_keys).reset_index(drop=True)


def harmonise_backward(
    new_data: pd.DataFrame,
    crosswalk: pd.DataFrame,
    value_cols: list[str],
    old_id_col: str = 'district_id_2011',
    new_id_col: str = 'district_id_2021',
    share_col: str = 'share_of_2011_district',
    weighted: bool = False,
    weight_col: str | None = None,
) -> pd.DataFrame:
    """Rebase NEW-boundary values onto OLD boundaries.

    For an extensive variable, merges are split using the share-of-old
    column (reinterpreted as the share each new district contributes
    back to its parent old district), splits sum.

    For an intensive variable, a weighted average is computed.
    """
    merged = new_data.merge(crosswalk, on=new_id_col, how='left')
    if merged[old_id_col].isna().any():
        missing = merged.loc[merged[old_id_col].isna(), new_id_col].unique()
        raise ValueError(
            f"{len(missing)} new district(s) have no crosswalk entry: "
            f"{list(missing)[:5]}"
        )

    group_keys = [old_id_col]
    time_col = next(
        (c for c in new_data.columns if c in ('year', 'period', 'date')),
        None,
    )
    if time_col:
        group_keys.append(time_col)

    rows = []
    for keys, g in merged.groupby(group_keys, as_index=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_keys, keys))
        for v in value_cols:
            if weighted and weight_col:
                w = g[share_col] * g[weight_col]
                row[v] = (g[v] * w).sum() / w.sum() if w.sum() else float('nan')
            else:
                row[v] = (g[v] * g[share_col]).sum()
        rows.append(row)

    return pd.DataFrame(rows).sort_values(group_keys).reset_index(drop=True)


def validate_crosswalk(
    crosswalk: pd.DataFrame,
    old_id_col: str = 'district_id_2011',
    share_col: str = 'share_of_2011_district',
    tol: float = 1e-6,
) -> pd.DataFrame:
    """Return rows where the shares assigned to an old district don't sum to 1.

    If this returns any rows, the crosswalk is broken: an old district
    is either over-allocated or under-allocated.
    """
    sums = crosswalk.groupby(old_id_col)[share_col].sum().reset_index()
    sums.columns = [old_id_col, 'total_share']
    return sums.loc[(sums['total_share'] - 1.0).abs() > tol]
