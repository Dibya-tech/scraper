"""
ml/tile_extractor.py — slice a 3×3 captcha grid image into 9 individual PIL tiles.

The grid PNG is a screenshot of the grid element (not the full page body),
so it contains exactly the 3×3 tile area with no offsets needed.
"""
import numpy as np
import cv2
from PIL import Image


def extract_tiles(grid_bytes: bytes) -> list[Image.Image]:
    """
    Given raw PNG bytes of the captcha grid element screenshot,
    return a list of 9 PIL images (tile 1 top-left → tile 9 bottom-right).

    Returns an empty list if decoding fails.
    """
    nparr = np.frombuffer(grid_bytes, np.uint8)
    grid_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if grid_bgr is None:
        return []

    gh, gw = grid_bgr.shape[:2]
    tile_h = gh // 3
    tile_w = gw // 3

    tiles = []
    for tid in range(9):
        row = tid // 3
        col = tid % 3
        crop = grid_bgr[row * tile_h:(row + 1) * tile_h,
                        col * tile_w:(col + 1) * tile_w]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        tiles.append(Image.fromarray(rgb))
    return tiles


def extract_tiles_from_file(grid_path: str) -> list[Image.Image]:
    """Load a saved grid PNG from disk and extract 9 tiles."""
    with open(grid_path, "rb") as f:
        return extract_tiles(f.read())
