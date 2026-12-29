import xml.etree.ElementTree as ET
import numpy as np


def load_atlas_labels(xml_path: str, index_offset: int = 1) -> dict[int, str]:
    """
    Parse an FSL atlas XML file and return a {zone_id: region_name} mapping.

    Parameters
    ----------
    xml_path     : path to the FSL .xml atlas metadata file
    index_offset : offset added to XML 'index' attributes to match NIfTI labels
                   (default is 1, since FSL XMLs are 0-indexed while 0 in NIfTI is background)
    """
    root = ET.parse(xml_path).getroot()
    return {
        int(el.attrib["index"]) + index_offset: el.text.strip()
        for el in root.findall(".//label")
        if el.text is not None
    }


def print_region_saliency(
    saliency: np.ndarray,
    atlas: np.ndarray,
    zone_names: dict[int, str] | None = None,
    top_k: int | None = None,
) -> list[tuple[float, str]]:
    """
    Compute, print, and return the mean saliency per atlas region sorted descending.

    Parameters
    ----------
    saliency   : 3D float array aligned with the atlas grid
    atlas      : 3D integer array of region labels (0 = background)
    zone_names : optional dict mapping region IDs to anatomical names
    top_k      : optional limit on how many top regions to print (None = print all)
    """
    unique_zones = sorted(int(z) for z in np.unique(atlas) if z != 0)
    scores = []

    for z_id in unique_zones:
        mask = (atlas == z_id)
        if mask.any():
            name = zone_names.get(z_id, f"Zone {z_id}") if zone_names else f"Zone {z_id}"
            scores.append((float(saliency[mask].mean()), name))

    scores.sort(key=lambda item: item[0], reverse=True)
    to_display = scores[:top_k] if top_k is not None else scores

    print(f"\nRegions (showing {len(to_display)}/{len(scores)}):")
    for mean_rel, name in to_display:
        print(f"{name:32s}: {mean_rel:.4f}")

    return scores


