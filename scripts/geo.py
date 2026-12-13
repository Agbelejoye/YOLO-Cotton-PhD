#===================================================
# geo.py  (image pixel  <->  ground position, using the Pix4D project on the drive)
#
#   Pix4D already solved every camera of a flight:
#     params/<project>_calibrated_camera_parameters.txt   K, distortion, position t, rotation R
#     params/<project>_offset.xyz                         add this to t to get UTM metres
#     3_dsm_ortho/1_dsm/<project>_dsm.tif                 surface height (top of canopy) in UTM
#   A pixel (u, v) is turned into a ray from the camera, and we walk along the ray
#   until it hits the DSM surface. That ground point (east, north) is where the
#   flower is in the field, the same for every image that sees it.
#   Only READS from the drive.
#===================================================
import os, glob
import numpy as np
import cv2
import rasterio

#--- find the Pix4D project folder of a flight date ---
def pix4d_folder(date_dir):
    hits = glob.glob(os.path.join(date_dir, "processed", "rgb", "*", "1_initial", "params"))
    return os.path.dirname(os.path.dirname(hits[0])) if hits else None

#--- read every camera: name -> dict(K, dist, R, t[UTM]) ---
def load_cameras(proj):
    params = glob.glob(os.path.join(proj, "1_initial", "params", "*_calibrated_camera_parameters.txt"))[0]
    offset = np.loadtxt(glob.glob(os.path.join(proj, "1_initial", "params", "*_offset.xyz"))[0])
    lines = [l.split() for l in open(params) if l.strip()]
    i = 0
    while not lines[i][0].upper().endswith((".JPG", ".JPEG")):   # skip the 8-line header
        i += 1
    cams = {}
    while i + 9 < len(lines):
        name, w, h = lines[i][0], int(lines[i][1]), int(lines[i][2])
        K = np.array([[float(v) for v in lines[i+k]] for k in (1, 2, 3)])
        rad = [float(v) for v in lines[i+4]]; tan = [float(v) for v in lines[i+5]]
        t = np.array([float(v) for v in lines[i+6]]) + offset
        R = np.array([[float(v) for v in lines[i+k]] for k in (7, 8, 9)])
        dist = np.array([rad[0], rad[1], tan[0], tan[1], rad[2]])   # OpenCV order k1 k2 p1 p2 k3
        cams[name] = dict(K=K, dist=dist, R=R, t=t, w=w, h=h)
        i += 10
    return cams

#--- DSM (downsampled copy if Pix4D made one: much faster, still ~cm accurate here) ---
def load_dsm(proj):
    small = glob.glob(os.path.join(proj, "temp", "dtm", "dsm", "*_dsm_downsampled.tif"))
    path = small[0] if small else glob.glob(os.path.join(proj, "3_dsm_ortho", "1_dsm", "*_dsm.tif"))[0]
    with rasterio.open(path) as ds:
        z = ds.read(1).astype(np.float32)
        if ds.nodata is not None:
            z[z == ds.nodata] = np.nan
        z[z < -1000] = np.nan                       # Pix4D marks empty cells with -10000
        return dict(z=z, inv=~ds.transform, path=path)

def dsm_height(dsm, e, n):
    c, r = dsm["inv"] * (e, n)
    r, c = int(round(r)), int(round(c))
    if 0 <= r < dsm["z"].shape[0] and 0 <= c < dsm["z"].shape[1] and np.isfinite(dsm["z"][r, c]):
        return float(dsm["z"][r, c])
    return np.nan

#--- pixels (N x 2) of one image -> ground (N x 2: east, north), stopping on the DSM ---
def pixels_to_ground(cam, uv, dsm, z_guess, iters=5):
    pts = cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), cam["K"], cam["dist"]).reshape(-1, 2)
    rays = (cam["R"].T @ np.column_stack([pts, np.ones(len(pts))]).T).T   # world directions
    out = np.zeros((len(pts), 2))
    for j, d in enumerate(rays):
        z = z_guess
        for _ in range(iters):                     # ray-surface intersection by fixed-point steps
            s = (z - cam["t"][2]) / d[2]
            e, n = cam["t"][0] + s * d[0], cam["t"][1] + s * d[1]
            zz = dsm_height(dsm, e, n)
            if not np.isfinite(zz):
                break
            z = zz
        out[j] = (e, n)
    return out

#--- footprint of a whole image on the ground (polygon from points along its border) ---
def footprint(cam, dsm, z_guess, k=6):
    w, h = cam["w"], cam["h"]
    xs = np.linspace(0, w - 1, k); ys = np.linspace(0, h - 1, k)
    border = [(x, 0) for x in xs] + [(w - 1, y) for y in ys[1:]] + [(x, h - 1) for x in xs[::-1][1:]] + [(0, y) for y in ys[::-1][1:-1]]
    return pixels_to_ground(cam, border, dsm, z_guess)
