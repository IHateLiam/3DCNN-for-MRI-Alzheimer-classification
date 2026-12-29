## nuovo script (novembre) questo prende in input direttamente la heatmap numpy uscita dalla cella lrp del notebook

import os
import sys
import numpy as np
import nibabel as nib
from scipy.ndimage import zoom

sys.path.append(os.path.abspath(".."))
from visualizations import zones_saliency_to_rgb, plot_rgb_volume
from atlas_util_functions import load_atlas_labels, print_region_saliency



heatmap_file = "./warped_bet_IXI635-HH-2691-T1_lrp_heatmap_class0_beta0.npy"
heatmap_file = "./warped_bet_IXI635-HH-2691-T1_lrp_heatmap_class1_beta-1.npy"

atlas_file = "../HarvardOxford-sub-maxprob-thr0-2mm.nii.gz"
xml_file = "../HarvardOxford-Subcortical.xml"
label_names = load_atlas_labels(xml_file)






saliencymap = np.load(heatmap_file).squeeze().astype(np.float32)
atlas = nib.load(atlas_file).get_fdata()


# 36° anterior rotation, 16° elevation
cx, cy, cz = ((s - 1) / 2.0 for s in atlas.shape)
camera_position = [
    (cx + 220.0, cy + 160.0, cz + 80.0),  # flip +220.0 <-> -220.0 to view the opposite hemisphere
    (cx, cy, cz),                         # focal point (volume center)
    (0.0, 0.0, 1.0),                      # view-up (superior axis pointing up)
]

camera_position = [ # used for the screenshots
    (170.66, 200.93, 27.27),
    (44.72, 53.96, 34.15),
    (-0.04, 0.08, 1.0),
]



# Resize heatmap from model shape (128, 128, 128) to atlas shape (91, 109, 91)
if saliencymap.shape != atlas.shape:
    factors = [t / s for t, s in zip(atlas.shape, saliencymap.shape)]
    std_saliencymap = zoom(saliencymap, factors, order=1)
else:
    std_saliencymap = saliencymap.copy()

# Keep positive LRP contributions and rescale to [0, 1] for alpha/saturation channels
# this is obligatory for visualization, but if you compute lrp using beta=0 all values should be >0 anyway
# secondo gemini: Quando ha senso tenere beta > 0 senza tagliare? Solo nei plot 2D su fette MRI usando una colormap divergente come cmap="seismic" o "bwr" centrata sullo zero: in quel caso il rosso mostra le aree atrofiche pro-AD e il blu le aree integre contro-AD. Nel tuo plot 3D con l'atlante, dove il colore serve già a distinguere le zone anatomiche e l'LRP va sull'opacità alpha, beta = 0 è la scelta più coerente
std_saliencymap = np.maximum(std_saliencymap, 0.0)
pos_vals = std_saliencymap[std_saliencymap > 0]
if pos_vals.size > 0:
    scale = np.percentile(pos_vals, 95) + 1e-8
    std_saliencymap = np.clip(std_saliencymap / scale, 0.0, 1.0)

# 3. 3D rendering (atlas + LRP)
n_labels = int(atlas.max()) + 1
hues = np.linspace(0, 1, n_labels, endpoint=False).tolist()
atlas_mask = atlas != 0

if __name__ == "__main__":
    print("Aligned saliency map shape:", std_saliencymap.shape)
    print("Min / Max normalized saliency:", std_saliencymap.min(), std_saliencymap.max())
    print("n. labels:", n_labels)
    print(f"\nMean normalized LRP relevance per Harvard-Oxford region ({os.path.basename(heatmap_file)}):")
    print("Values are voxel-wise means after resizing to atlas space, keeping >= 0, scaling by the 95th percentile of positive voxels, and clipping to [0, 1].")
    print_region_saliency(std_saliencymap, atlas, zone_names=label_names)

    # Option A: Full color saturation per zone (S=1) + LRP saliency as opacity (alpha)
    saliency_threshold = 0.0   # 0.0 = raw LRP, e.g. 0.15 = filter out weak outer haze
    alpha_map = np.where(std_saliencymap > saliency_threshold, std_saliencymap, 0.0) * atlas_mask
    # atlas_rgb = zones_saliency_to_rgb(atlas.astype(int), np.ones(atlas.shape), hues)
    # plot_rgb_volume(atlas_rgb, alpha=alpha_map)

    # # Option B: Fixed translucent brain shell + LRP saliency mapped to saturation (S)
    # shell_opacity = 0.38       # 0.08 = translucent glass, 1.0 = solid surface
    # rgb = zones_saliency_to_rgb(atlas.astype(int), std_saliencymap, hues)
    # plot_rgb_volume(rgb, alpha=atlas_mask * shell_opacity)

    # Option C: LRP saliency mapped to BOTH saturation (S) and opacity (alpha)
    rgb = zones_saliency_to_rgb(atlas.astype(int), std_saliencymap, hues)
    # rgb = zones_saliency_to_rgb(np.where(alpha_map > 0, 1, 0).astype(int), std_saliencymap, hues) # plot whole brain
    plot_rgb_volume(
        rgb,
        alpha=alpha_map,
        show_checkboxes=True,
        zones=atlas.astype(int),
        zone_names=label_names,
        show_atlas_edges=True,
        camera_position=camera_position,
    )



