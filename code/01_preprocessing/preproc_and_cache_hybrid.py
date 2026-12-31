"""
Verified Hybrid DWI preprocessing + multi-shell Hoy dipy_fwdti + single-shell 9-ch float16 .npz cache:
  1. Strip b > 1150 (keeps b0 + low-b [150..800] + b1000 [900..1150])
  2. Native DIPY gibbs_removal (Kellner 2016, ~70s)
  3. FSL/6.0.7.22 topup (when matching opp-PE fmap/dwi exists; b02b0_1.cnf for odd dims)
  4. Neurodesk SynthStrip ONNX brain extraction (~44s, clean masks on older/atrophic brains)
  5. FSL/6.0.7.22 eddy_cuda (on GPU) or eddy_cpu (on CPU) with --repol --data_is_shelled
  6. Multi-shell Hoy dipy_fwdti + single-shell (b0 + b1000 ONLY) 9-ch float16 .npz cache
"""
import argparse, csv, glob, json, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import nibabel as nib
from dipy.denoise.gibbs import gibbs_removal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fwe_cache_lib import load_bvals_bvecs, fit_ms_fw_and_extract_ss

BASE = os.environ.get("FWBC_DATA_DIR", "./workspace")
ND = os.environ.get("FWBC_NEURODESK_DIR", "./neurodesk")
SYNTHSTRIP = [
    f"{ND}/brain-extraction-0.5.20261119-linux-x64/runtime/node",
    f"{ND}/brain-extraction-0.5.20261119-linux-x64/app/bin/brain-extraction.js",
]
PE_MAP = {
    "i":  ( 1,  0,  0), "i-": (-1,  0,  0),
    "j":  ( 0,  1,  0), "j-": ( 0, -1,  0),
    "k":  ( 0,  0,  1), "k-": ( 0,  0, -1),
}
OPP_PE = {"i": "i-", "i-": "i", "j": "j-", "j-": "j", "k": "k-", "k-": "k"}


def run_cmd(cmd, env=None):
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    if r.returncode != 0:
        cmd_str = " ".join(cmd)
        raise RuntimeError(f"CMD FAILED ({r.returncode}): {cmd_str}\n{r.stdout[-600:]}")
    return r.stdout


def load_json(p):
    if os.path.isfile(p):
        with open(p) as f:
            return json.load(f)
    return {}


def get_trt(meta):
    for k in ("TotalReadoutTime", "EstimatedTotalReadoutTime"):
        if k in meta and meta[k]:
            return float(meta[k])
    return 0.05


def find_rev_pe(dwi_p, dwi_meta, dwi_shape, dwi_zooms):
    pe = dwi_meta.get("PhaseEncodingDirection")
    if pe not in OPP_PE:
        return None, None
    want_pe = OPP_PE[pe]
    dwi_dir = os.path.dirname(dwi_p)
    ses_dir = os.path.dirname(dwi_dir)
    fmap_dir = os.path.join(ses_dir, "fmap")
    cands = []
    if os.path.isdir(fmap_dir):
        cands.extend(sorted(glob.glob(os.path.join(fmap_dir, "*_epi.nii.gz"))))
    for other in sorted(glob.glob(os.path.join(dwi_dir, "*.nii.gz"))):
        if other != dwi_p:
            cands.append(other)

    for c in cands:
        bn = os.path.basename(c).lower()
        if any(tag in bn for tag in ("acq-fmri", "acq-rest", "bold", "task-")):
            continue
        c_meta = load_json(c.replace(".nii.gz", ".json"))
        intf = c_meta.get("IntendedFor")
        if intf:
            intf_list = [intf] if isinstance(intf, str) else list(intf)
            if not any("dwi" in str(x).lower() for x in intf_list):
                continue
        if c_meta.get("PhaseEncodingDirection") != want_pe:
            continue
        c_img = nib.load(c)
        if c_img.shape[:3] != dwi_shape[:3]:
            continue
        if not np.allclose(c_img.header.get_zooms()[:3], dwi_zooms[:3], atol=0.15):
            continue
        return c, c_meta
    return None, None


def extract_first_b0(nii_p):
    img = nib.load(nii_p)
    bval_p = nii_p.replace(".nii.gz", ".bval")
    if img.ndim == 3:
        return np.asarray(img.dataobj, dtype=np.float32)
    if os.path.isfile(bval_p):
        bv = np.ravel(np.loadtxt(bval_p, dtype=np.float64))
        idx = np.where(bv < 50.0)[0]
        i0 = int(idx[0]) if len(idx) > 0 else 0
    else:
        i0 = 0
    return np.asarray(img.dataobj[..., i0], dtype=np.float32)


def process_one(row, threads=2, use_gpu=False):
    cohort, uid, dwi_p = row["cohort"], row["uid"], row["dwi_path"]
    out_p = os.path.join(BASE, "cache", cohort, f"{uid}.npz")
    if os.path.isfile(out_p):
        return cohort, uid, "cached", 0.0

    t0 = time.time()
    bval_p = dwi_p.replace(".nii.gz", ".bval")
    bvec_p = dwi_p.replace(".nii.gz", ".bvec")
    json_p = dwi_p.replace(".nii.gz", ".json")
    if not (os.path.isfile(bval_p) and os.path.isfile(bvec_p)):
        return cohort, uid, "no_bval_bvec", 0.0

    bvals, bvecs = load_bvals_bvecs(bval_p, bvec_p)
    b_clean = np.where(bvals < 50.0, 0.0, bvals)
    is_b0 = (b_clean == 0.0)
    is_low = (b_clean >= 150.0) & (b_clean <= 800.0)
    is_mid = (b_clean >= 900.0) & (b_clean <= 1150.0)
    if is_b0.sum() < 1 or is_low.sum() < 4 or is_mid.sum() < 6:
        return cohort, uid, f"bad_shells(b0={is_b0.sum()},low={is_low.sum()},mid={is_mid.sum()})", 0.0

    idx_keep = np.where(is_b0 | is_low | is_mid)[0]
    dwi_img = nib.load(dwi_p)
    dwi_meta = load_json(json_p)
    pe = dwi_meta.get("PhaseEncodingDirection", "j-")
    if pe not in PE_MAP:
        pe = "j-"
    trt = get_trt(dwi_meta)

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["FSLOUTPUTTYPE"] = "NIFTI_GZ"
    env["NODE_EXTRA_CA_CERTS"] = "/etc/pki/tls/certs/ca-bundle.crt"

    work = tempfile.mkdtemp(prefix=f"hyb_{cohort}_{uid}_", dir="/tmp" if os.access("/tmp", os.W_OK) else None)
    try:
        # 1. Strip b > 1150 + native DIPY Gibbs ringing removal (slice_axis=2)
        sub_4d = np.stack([np.asarray(dwi_img.dataobj[..., int(i)], dtype=np.float32) for i in idx_keep], axis=-1)
        sub_4d = gibbs_removal(sub_4d, slice_axis=2, num_processes=1).astype(np.float32)
        sub_nii = os.path.join(work, "dwi_sub.nii.gz")
        sub_bval = os.path.join(work, "dwi_sub.bval")
        sub_bvec = os.path.join(work, "dwi_sub.bvec")
        nib.save(nib.Nifti1Image(sub_4d, dwi_img.affine), sub_nii)
        bv_sub = bvals[idx_keep]
        bg_sub = bvecs[idx_keep]
        np.savetxt(sub_bval, bv_sub[None, :], fmt="%.1f")
        np.savetxt(sub_bvec, bg_sub.T, fmt="%.6f")

        acqp_p = os.path.join(work, "acqparams.txt")
        idx_p = os.path.join(work, "index.txt")
        with open(idx_p, "w") as f:
            f.write(" ".join(["1"] * len(idx_keep)) + "\n")

        # 2. FSL topup (if matching opposite-PE EPI exists)
        rev_p, rev_meta = find_rev_pe(dwi_p, dwi_meta, dwi_img.shape[:3], dwi_img.header.get_zooms()[:3])
        use_topup = False
        b0_sub_idx = np.where(b_clean[idx_keep] == 0.0)[0]
        if rev_p is not None:
            try:
                b0_main = sub_4d[..., b0_sub_idx[0]]
                b0_rev = extract_first_b0(rev_p)
                pair_p = os.path.join(work, "b0_pair.nii.gz")
                nib.save(nib.Nifti1Image(np.stack([b0_main, b0_rev], axis=-1), dwi_img.affine), pair_p)
                pe_v = PE_MAP[pe]
                rev_pe_v = PE_MAP[rev_meta["PhaseEncodingDirection"]]
                rev_trt = get_trt(rev_meta)
                with open(acqp_p, "w") as f:
                    f.write(f"{pe_v[0]} {pe_v[1]} {pe_v[2]} {trt:.6f}\n")
                    f.write(f"{rev_pe_v[0]} {rev_pe_v[1]} {rev_pe_v[2]} {rev_trt:.6f}\n")
                cnf = "b02b0.cnf" if all(d % 2 == 0 for d in dwi_img.shape[:3]) else "b02b0_1.cnf"
                run_cmd([
                    "topup", f"--imain={pair_p}", f"--datain={acqp_p}",
                    f"--config={cnf}", f"--out={work}/topup_res", f"--iout={work}/hifi_b0",
                    f"--nthr={threads}"
                ], env=env)
                hifi = nib.load(f"{work}/hifi_b0.nii.gz").get_fdata(dtype=np.float32).mean(axis=-1)
                b0_for_mask = os.path.join(work, "b0_for_mask.nii.gz")
                nib.save(nib.Nifti1Image(hifi, dwi_img.affine), b0_for_mask)
                use_topup = True
            except Exception as e_top:
                print(f"  WARN topup fallback {uid}: {e_top}", flush=True)
                use_topup = False

        if not use_topup:
            pe_v = PE_MAP[pe]
            with open(acqp_p, "w") as f:
                f.write(f"{pe_v[0]} {pe_v[1]} {pe_v[2]} {trt:.6f}\n")
            b0_mean = sub_4d[..., b0_sub_idx].mean(axis=-1)
            b0_for_mask = os.path.join(work, "b0_for_mask.nii.gz")
            nib.save(nib.Nifti1Image(b0_mean, dwi_img.affine), b0_for_mask)

        # 3. Neurodesk SynthStrip ONNX brain extraction (offline, cached model, fallback to BET)
        ss_dir = os.path.join(work, "ss_out")
        try:
            run_cmd(SYNTHSTRIP + [b0_for_mask, ss_dir, "--method", "synthstrip", "--threads", str(threads), "--offline"], env=env)
            mask_p = glob.glob(os.path.join(ss_dir, "*_mask.nii*"))[0]
        except Exception as e_ss:
            print(f"  WARN synthstrip->bet fallback {uid}: {e_ss}", flush=True)
            run_cmd(["bet", b0_for_mask, f"{work}/brain", "-m", "-f", "0.25", "-R"], env=env)
            mask_p = f"{work}/brain_mask.nii.gz"

        # 4. FSL eddy (eddy_cuda on GPU, eddy_cpu on CPU) with --repol
        eddy_bin = "eddy_cuda" if use_gpu else "eddy_cpu"
        eddy_cmd = [
            eddy_bin,
            f"--imain={sub_nii}", f"--mask={mask_p}",
            f"--acqp={acqp_p}", f"--index={idx_p}",
            f"--bvecs={sub_bvec}", f"--bvals={sub_bval}",
            "--repol", "--data_is_shelled",
            f"--out={work}/eddy_corr",
        ]
        if not use_gpu:
            eddy_cmd.append(f"--nthr={threads}")
        if use_topup:
            eddy_cmd.append(f"--topup={work}/topup_res")
        run_cmd(eddy_cmd, env=env)

        # 5. Multi-shell Hoy dipy_fwdti + single-shell 9-ch float16 .npz cache
        eddy_img = nib.load(f"{work}/eddy_corr.nii.gz")
        eddy_4d = eddy_img.get_fdata(dtype=np.float32)
        rot_bvec_p = f"{work}/eddy_corr.eddy_rotated_bvecs"
        bv_fin, bg_fin = load_bvals_bvecs(sub_bval, rot_bvec_p if os.path.isfile(rot_bvec_p) else sub_bvec)
        mask = nib.load(mask_p).get_fdata() > 0

        res = fit_ms_fw_and_extract_ss(
            eddy_4d, bv_fin, bg_fin, mask,
            eddy_img.affine, eddy_img.header.get_zooms()[:3], wm_mask=None
        )
        res["used_topup"] = np.uint8(1 if use_topup else 0)
        res["age"] = np.float32(row.get("age", -1))

        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        tmp = f"{out_p}.tmp.{os.getpid()}.npz"
        np.savez_compressed(tmp, **res)
        os.replace(tmp, out_p)
        return cohort, uid, f"ok(topup={int(use_topup)})", time.time() - t0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=f"{BASE}/code/phaseB_wave1_manifest.tsv")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()

    with open(args.manifest) as f:
        all_rows = list(csv.DictReader(f, delimiter="\t"))
    # Round-robin interleave cohorts so every shard builds all cohorts evenly!
    by_coh = {}
    for r in all_rows:
        by_coh.setdefault(r["cohort"], []).append(r)
    interleaved = []
    cohs = sorted(by_coh.keys())
    max_len = max(len(v) for v in by_coh.values())
    for i in range(max_len):
        for c in cohs:
            if i < len(by_coh[c]):
                interleaved.append(by_coh[c][i])

    my_rows = interleaved[args.shard::args.nshards]
    print(f"Hybrid PhaseB shard {args.shard}/{args.nshards}: {len(my_rows)}/{len(interleaved)} scans | workers={args.workers} threads={args.threads} gpu={args.gpu}", flush=True)
    t0 = time.time()
    ok = skip = fail = 0
    if args.workers == 1:
        for i, r in enumerate(my_rows, 1):
            try:
                c, uid, st, dt = process_one(r, threads=args.threads, use_gpu=args.gpu)
                if st == "cached": skip += 1
                elif st.startswith("ok"): ok += 1
                else: fail += 1
                print(f"  [{i}/{len(my_rows)}] {c}/{uid} -> {st} ({dt/60:.1f}m) | elap {(time.time()-t0)/60:.1f}m", flush=True)
            except Exception as e:
                fail += 1
                print(f"  ERR {r.get('cohort')}/{r.get('uid')}: {e}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(process_one, r, args.threads, args.gpu): r for r in my_rows}
            for fut in as_completed(futs):
                r = futs[fut]
                try:
                    c, uid, st, dt = fut.result()
                    if st == "cached": skip += 1
                    elif st.startswith("ok"): ok += 1
                    else: fail += 1
                    done = ok + skip + fail
                    print(f"  [{done}/{len(my_rows)}] {c}/{uid} -> {st} ({dt/60:.1f}m) | elap {(time.time()-t0)/60:.1f}m", flush=True)
                except Exception as e:
                    fail += 1
                    coh, uid = r["cohort"], r["uid"]
                    print(f"  ERR {coh}/{uid}: {e}", flush=True)
    print(f"SHARD {args.shard} DONE in {(time.time()-t0)/60:.1f}m | ok={ok} skip={skip} fail={fail}", flush=True)


if __name__ == "__main__":
    main()
