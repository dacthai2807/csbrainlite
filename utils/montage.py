from collections import defaultdict


def build_channel_order(region_ids, channel_names, topology):
    """
    Reorder EEG channels so electrodes belonging to the same brain region
    are contiguous, and internally ordered using anatomical topology.

    Args:
        region_ids:     List[int], region id for each original channel
        channel_names:  List[str], electrode names
        topology:       Dict[int, List[str]], desired within-region order

    Returns:
        order: List[int]
            Indices mapping original channel order -> reordered order
    """
    grouped = defaultdict(list)

    # collect channels by region
    for idx, region in enumerate(region_ids):
        grouped[region].append((idx, channel_names[idx]))

    order = []

    # stable region ordering: 0,1,2,3,...
    for region in sorted(grouped.keys()):

        electrodes = grouped[region]

        # if topology exists, sort anatomically
        if region in topology:
            topo = topology[region]

            electrodes = sorted(
                electrodes,
                key=lambda x: topo.index(x[1])
            )

        # append original indices
        order.extend([idx for idx, _ in electrodes])

    return order


def build_region_layout(region_ids_reordered):
    """
    Build contiguous slices after channels have already been reordered.

    Example:
        [0,0,0,1,1,2,2,2]

    returns:
        {
          region_0: {count:3, slice:slice(0,3)},
          region_1: {count:2, slice:slice(3,5)},
          region_2: {count:3, slice:slice(5,8)}
        }

    Args:
        region_ids_reordered: List[int]

    Returns:
        layout: dict
    """
    grouped = defaultdict(list)

    for idx, region in enumerate(region_ids_reordered):
        grouped[region].append(idx)

    layout = {}

    for region, indices in grouped.items():
        layout[f"region_{region}"] = {
            "count": len(indices),
            "slice": slice(indices[0], indices[-1] + 1)
        }

    return layout


def reorder_region_ids(region_ids, channel_order):
    """
    Apply channel reorder to region labels.

    Args:
        region_ids: List[int]
        channel_order: List[int]

    Returns:
        reordered_ids: List[int]
    """
    return [region_ids[i] for i in channel_order]


def describe_layout(layout):
    """
    Pretty print region slices.
    """
    for name, cfg in layout.items():
        print(
            f"{name}: "
            f"count={cfg['count']}, "
            f"slice=({cfg['slice'].start}:{cfg['slice'].stop})"
        )
        
if __name__ == '__main__':
    pass