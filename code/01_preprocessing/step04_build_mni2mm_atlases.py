import os, json, subprocess, xml.etree.ElementTree as ET
import numpy as np
import nibabel as nib
from scipy.ndimage import distance_transform_edt

FSLDIR = os.environ["FSLDIR"]
OUT_DIR = os.environ.get("FWBC_ATLAS_DIR", "./atlases")
ref_p = f"{FSLDIR}/data/standard/MNI152_T1_2mm.nii.gz"
fa_p  = f"{FSLDIR}/data/atlases/JHU/JHU-ICBM-FA-2mm.nii.gz"
jhu_p = f"{FSLDIR}/data/atlases/JHU/JHU-ICBM-labels-2mm.nii.gz"
jhu_xml = f"{FSLDIR}/data/atlases/JHU-labels.xml"
mni_lobe_p = f"{FSLDIR}/data/atlases/MNI/MNI-maxprob-thr0-2mm.nii.gz"
vent_p = f"{FSLDIR}/data/standard/MNI152_T1_2mm_VentricleMask.nii.gz"
art_1mm = f"{OUT_DIR}/Arterial_Atlas/data/Atlas_182/ArterialAtlas_level2.nii"
art_2mm = f"{OUT_DIR}/ArterialAtlas_level2_MNI2mm.nii.gz"

# Resample ArterialAtlas_level2 (182x218x182 1mm FSL MNI) -> exact 91x109x91 2mm FSL MNI
if not os.path.exists(art_2mm):
    subprocess.run([
        "flirt", "-in", art_1mm, "-ref", ref_p, "-out", art_2mm,
        "-applyisoxfm", "2", "-usesqform", "-interp", "nearestneighbour"
    ], check=True)

ref_img = nib.load(ref_p)
fa = nib.load(fa_p).get_fdata().astype(np.float32)
jhu = np.round(nib.load(jhu_p).get_fdata()).astype(np.int16)
lobe_raw = np.round(nib.load(mni_lobe_p).get_fdata()).astype(np.int16)
vent = (nib.load(vent_p).get_fdata() > 0.5)
art_raw = np.round(nib.load(art_2mm).get_fdata()).astype(np.int16)

assert fa.shape == (91, 109, 91) and jhu.shape == (91, 109, 91) and lobe_raw.shape == (91, 109, 91) and art_raw.shape == (91, 109, 91), \
    f"Shape mismatch: {fa.shape}, {jhu.shape}, {lobe_raw.shape}, {art_raw.shape}"

# Verify arterial alignment by checking overlap of Arterial LV (9,10) with FSL VentricleMask
art_lv = np.isin(art_raw, [9, 10])
lv_overlap = (art_lv & vent).sum() / max(1, min(art_lv.sum(), vent.sum()))
print(f"Arterial Atlas LV overlap with FSL MNI152 VentricleMask: {lv_overlap:.3f} (art_lv={art_lv.sum()}, fsl_vent={vent.sum()})")
if lv_overlap < 0.3:
    # Fallback: exact 2x2x2 strided subsampling / affine-registered resample using identity flirt
    subprocess.run([
        "flirt", "-in", art_1mm, "-ref", ref_p, "-out", art_2mm,
        "-applyxfm", "-init", f"{FSLDIR}/etc/flirtsch/ident.mat", "-interp", "nearestneighbour"
    ], check=True)
    art_raw = np.round(nib.load(art_2mm).get_fdata()).astype(np.int16)
    art_lv = np.isin(art_raw, [9, 10])
    lv_overlap = (art_lv & vent).sum() / max(1, min(art_lv.sum(), vent.sum()))
    print(f"After ident.mat flirt, LV overlap: {lv_overlap:.3f}")

# Bilateral Arterial territories: 1=ACA, 2=MCA, 3=PCA, 4=VB
arterial = np.zeros_like(art_raw, dtype=np.int16)
arterial[np.isin(art_raw, [1, 2])] = 1  # ACA
arterial[np.isin(art_raw, [3, 4])] = 2  # MCA
arterial[np.isin(art_raw, [5, 6])] = 3  # PCA
arterial[np.isin(art_raw, [7, 8])] = 4  # VB

# Distance from ventricles in mm (2mm isotropic voxels)
dist_mm = distance_transform_edt(~vent, sampling=(2.0, 2.0, 2.0)).astype(np.float32)
# Depth compartments inside WM (FA > 0.20 and outside ventricles):
# 1 = Periventricular (0-10mm), 2 = Ventricle-Distal (>10mm)
wm_template = (fa >= 0.20) & (~vent)
depth = np.zeros_like(jhu, dtype=np.int16)
depth[wm_template & (dist_mm <= 10.0)] = 1
depth[wm_template & (dist_mm > 10.0)] = 2

# Parse JHU-48 names
tree = ET.parse(jhu_xml)
jhu_names = {}
for el in tree.findall(".//label"):
    idx = int(el.attrib["index"])
    if idx > 0:
        jhu_names[str(idx)] = el.text.strip()

# Lobar names (1-indexed in MNI-maxprob-thr0-2mm: 1=Caudate, 2=Cerebellum, 3=Frontal, 4=Insula, 5=Occipital, 6=Parietal, 7=Putamen, 8=Temporal, 9=Thalamus)
lobe_names = {
    "3": "Frontal", "6": "Parietal", "5": "Occipital", "8": "Temporal",
    "4": "Insula", "2": "Cerebellum"
}
arterial_names = {"1": "ACA", "2": "MCA", "3": "PCA", "4": "VB"}
depth_names = {"1": "Periventricular_0_10mm", "2": "VentricleDistal_gt10mm"}

np.savez_compressed(
    f"{OUT_DIR}/mni2mm_atlases.npz",
    affine=ref_img.affine.astype(np.float32),
    fa_template=fa,
    wm_template=wm_template.astype(np.uint8),
    ventricle_mask=vent.astype(np.uint8),
    dist_vent_mm=dist_mm,
    depth=depth,
    lobe=lobe_raw,
    arterial=arterial,
    jhu48=jhu,
)
meta = {
    "depth_names": depth_names,
    "lobe_names": lobe_names,
    "arterial_names": arterial_names,
    "jhu48_names": jhu_names,
    "wm_voxels": int(wm_template.sum()),
    "pv_voxels": int((depth == 1).sum()),
    "distal_voxels": int((depth == 2).sum()),
    "art_lv_overlap": float(lv_overlap),
}
with open(f"{OUT_DIR}/mni2mm_atlases_meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print("BUILT mni2mm_atlases.npz:", json.dumps({k: v for k, v in meta.items() if not isinstance(v, dict)}, indent=2))
print("Arterial WM voxels:", {arterial_names[str(k)]: int(((arterial==k) & wm_template).sum()) for k in [1,2,3,4]})
print("Lobar WM voxels:", {lobe_names[str(k)]: int(((lobe_raw==k) & wm_template).sum()) for k in [3,6,5,8,4,2]})
print("JHU-48 tracts:", len(jhu_names))
