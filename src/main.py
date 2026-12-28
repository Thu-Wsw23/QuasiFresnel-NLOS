"""Run the Kylin example from any working directory."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from reconstruct import reconstruct

DATA_FILE = Path(__file__).resolve().parents[1] / "data" / "netsuke512.mat"
TMAX = 500
S = 0.01
WIENER_SIZE = None
COMPUTE_DEPTH = False
REFINE_DS = None


def main(show=True):
    if not DATA_FILE.is_file():
        raise FileNotFoundError(DATA_FILE)
    meas = loadmat(str(DATA_FILE), variable_names=["meas"]).get("meas")
    if meas is None or meas.ndim != 3 or not 0 < TMAX <= meas.shape[2]:
        raise ValueError("Expected a 3-D meas variable with at least TMAX bins")
    data = dict(meas=meas[:, :, :TMAX], wall_size=0.6,
                bin_resolution=0.002/3e8, is_diffuse=True)
    result = reconstruct(data, S, WIENER_SIZE, REFINE_DS, COMPUTE_DEPTH)
    if show:
        import tkinter as tk
        root = tk.Tk()
        root.title(DATA_FILE.stem)
        images = result if COMPUTE_DEPTH else (result,)
        for col, (image, title) in enumerate(zip(images, ("Albedo", "Depth (m)"))):
            top = image.max() if col else 1.0
            pixels = (255*np.clip(image/(top or 1), 0, 1)).astype(np.uint8)
            h, w = pixels.shape
            photo = tk.PhotoImage(data=f"P5\n{w} {h}\n255\n".encode()+pixels.tobytes(), format="PPM")
            label = tk.Label(root, image=photo, text=f"{title}   0 to {top:.4g}", compound="top")
            label.image = photo
            label.grid(row=0, column=col)
        root.mainloop()
    return result


if __name__ == "__main__":
    main()
