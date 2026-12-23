"""Unified multi-hazard dataset loader for xBD, SpaceNet 8 GeoTIFF/WKT, and NASA HLS Zarr imagery."""

import glob
import os
from pathlib import Path
from typing import Union

import cv2
import numpy as np
import pandas as pd
import shapely.wkt
import tifffile
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import zarr


class MultiDisasterDataset(Dataset):
    """PyTorch Dataset standardizing heterogeneous satellite disaster datasets into 6-channel tensors.

    Supported formats under `<dataset_base_dir>/raw`:
      - `building` (xBD): paired `*_pre_disaster` and `*_post_disaster` RGB images + 4-class `*_target` masks.
      - `flood` (SpaceNet 8 & legacy): `PRE-event`/`POST-event` GeoTIFF pairs rasterized from WKT CSV polygons.
      - `fire` (NASA HLS Zarr & legacy): multispectral Zarr `[N, C, H, W]` archives and GeoTIFF burn masks.
    """

    def __init__(self, dataset_base_dir: Union[str, Path], task: str):
        """Index valid image-mask samples for the specified hazard domain.

        Args:
            dataset_base_dir: Path to the hazard dataset directory containing a `raw/` subfolder.
            task: Hazard identifier (`'building'`, `'flood'`, or `'fire'`).
        """
        self.task = task.lower()
        self.base_path = Path(dataset_base_dir).resolve()
        self.raw_dir = str(self.base_path / "raw")
        self.samples = []
        self.flood_polys = {}

        valid_extensions = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')

        # 1. SpaceNet 8 Flood Ingestion: parse WKT flood polygons from reference CSVs + match PRE/POST GeoTIFFs
        if self.task == 'flood':
            ref_files = glob.glob(os.path.join(self.raw_dir, '**/*reference.csv'), recursive=True)
            for rf in ref_files:
                try:
                    df = pd.read_csv(rf, engine='python', on_bad_lines='skip')
                    if 'Flooded' in df.columns and 'Wkt_Pix' in df.columns and 'ImageId' in df.columns:
                        flooded_df = df[df['Flooded'].astype(str).str.lower() == 'true']
                        for _, row in flooded_df.iterrows():
                            if pd.notnull(row['Wkt_Pix']) and pd.notnull(row['ImageId']):
                                try:
                                    geom = shapely.wkt.loads(str(row['Wkt_Pix']))
                                    raw_id = str(row['ImageId'])
                                    suffix_key = '_'.join(raw_id.split('_')[1:]) if '_' in raw_id else raw_id
                                    self.flood_polys.setdefault(suffix_key, []).append(geom)
                                except Exception:
                                    pass
                except Exception as e:
                    print(f"Warning reading CSV {rf}: {e}")

            pre_tifs = glob.glob(os.path.join(self.raw_dir, '**/PRE-event/*.tif'), recursive=True)
            post_tifs = glob.glob(os.path.join(self.raw_dir, '**/POST-event/*.tif'), recursive=True)

            # Strip sensor prefix so pre- and post-event tiles match on shared spatial tile coordinates
            pre_dict = {}
            for pf in pre_tifs:
                parts = os.path.basename(pf).split('_')
                if len(parts) > 1:
                    tile_key = '_'.join(parts[1:])
                    pre_dict[tile_key] = pf

            for pos_f in post_tifs:
                parts = os.path.basename(pos_f).split('_')
                if len(parts) > 1:
                    tile_key = '_'.join(parts[1:])
                    if tile_key in pre_dict:
                        base_id = os.path.splitext(os.path.basename(pos_f))[0]
                        tile_suffix = '_'.join(base_id.split('_')[1:]) if '_' in base_id else base_id
                        self.samples.append({
                            'type': 'spacenet8',
                            'pre': pre_dict[tile_key],
                            'post': pos_f,
                            'image_id': tile_suffix
                        })

        # 2. NASA HLS Wildfire Ingestion: index slice indices across chunked `.zarr` archives
        if self.task == 'fire':
            zarr_archives = glob.glob(os.path.join(self.raw_dir, '*.zarr'), recursive=True)
            for za in zarr_archives:
                try:
                    z_obj = zarr.open(za, mode='r')
                    num_samples = z_obj['images'].shape[0]
                    for idx in range(num_samples):
                        self.samples.append({
                            'type': 'zarr',
                            'zarr_path': za,
                            'idx': idx
                        })
                except Exception as e:
                    print(f"Warning opening Zarr {za}: {e}")

        # 3. Standard Directory Walk: xBD pre/post building tiles and legacy flood/fire image-mask pairs
        for root, _, files in os.walk(self.raw_dir):
            if '.zarr' in root:
                continue
            for f in files:
                if not f.lower().endswith(valid_extensions):
                    continue

                image_path = os.path.join(root, f)
                image_path_norm = image_path.replace('\\', '/')

                if self.task == 'building':
                    if 'pre_disaster' in f and '/images/' in image_path_norm:
                        mask_path = image_path_norm.replace('/images/', '/targets/').replace('_pre_disaster', '_target')
                        post_path = image_path_norm.replace('_pre_disaster', '_post_disaster')
                        mask_path = os.path.normpath(mask_path)
                        post_path = os.path.normpath(post_path)
                        if os.path.exists(mask_path) and os.path.exists(post_path):
                            self.samples.append({
                                'type': 'building',
                                'pre': image_path,
                                'post': post_path,
                                'mask': mask_path
                            })
                elif self.task == 'flood' and '/image/' in image_path_norm and 'PRE-event' not in image_path_norm and 'POST-event' not in image_path_norm:
                    mask_path = os.path.normpath(image_path_norm.replace('/image/', '/mask_sam/'))
                    if os.path.exists(mask_path):
                        self.samples.append({'type': 'legacy_flood', 'post': image_path, 'mask': mask_path})
                elif self.task == 'fire' and ('/images/' in image_path_norm or '/images' in image_path_norm) and not any(s.get('post') == image_path for s in self.samples if 'post' in s):
                    filename = os.path.basename(image_path_norm)
                    cand1 = filename.replace('__', '_')
                    cand2 = filename.replace('_', '__', 1) if '__' not in filename else filename
                    for lfn in [cand1, cand2, filename]:
                        test_path = os.path.normpath(image_path_norm.replace('/images/', '/labels/').replace(filename, lfn))
                        if os.path.exists(test_path):
                            self.samples.append({'type': 'legacy_fire', 'post': image_path, 'mask': test_path})
                            break

        print(f"[{self.task.upper()}] Found {len(self.samples)} valid image-mask pairs.")

        # Bilinear interpolation preserves continuous radiometric gradients across multi-resolution RGB sensors
        self.transform = transforms.Compose([
            transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # Nearest-neighbor interpolation preserves discrete ordinal class IDs (0-3) without boundary corruption
        self.mask_transform = transforms.Compose([
            transforms.Resize((256, 256), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.PILToTensor()
        ])

    def __len__(self) -> int:
        """Return total number of indexed image-mask samples."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        """Load and standardize a sample into a 6-channel bi-temporal tensor and target mask.

        Args:
            idx: Sample index in `[0, len(self) - 1]`.

        Returns:
            Tuple `(combined_tensor, mask_tensor, task)`:
              - `combined_tensor`: Float32 tensor `(6, 256, 256)` stacking `[Pre-RGB (3ch) | Post-RGB (3ch)]`.
              - `mask_tensor`: `(256, 256)` int64 class mask (`0..3`) for `'building'` or float32 binary mask
                (`0.0` / `1.0`) for `'flood'` and `'fire'`.
              - `task`: Hazard task string (`'building'`, `'flood'`, or `'fire'`).
        """
        try:
            sample = self.samples[idx]
            sample_type = sample.get('type')

            if sample_type == 'building':
                pre_img = Image.open(sample['pre']).convert("RGB")
                post_img = Image.open(sample['post']).convert("RGB")
                # Concatenate normalized 3-channel pre and post tensors along channel axis -> (6, 256, 256)
                combined_tensor = torch.cat((self.transform(pre_img), self.transform(post_img)), dim=0)
                mask_tensor = self.mask_transform(Image.open(sample['mask']).convert("L")).squeeze(0).long()
                return combined_tensor, mask_tensor, self.task

            elif sample_type == 'spacenet8':
                pre_arr = tifffile.imread(sample['pre'])[:, :, :3]
                post_arr = tifffile.imread(sample['post'])[:, :, :3]
                pre_img = Image.fromarray(pre_arr.astype(np.uint8)).convert("RGB")
                post_img = Image.fromarray(post_arr.astype(np.uint8)).convert("RGB")
                combined_tensor = torch.cat((self.transform(pre_img), self.transform(post_img)), dim=0)

                # Rasterize flooded WKT building/road polygons onto native tile grid before nearest-neighbor resize
                mask_arr = np.zeros(post_arr.shape[:2], dtype=np.uint8)
                if sample['image_id'] in self.flood_polys:
                    for geom in self.flood_polys[sample['image_id']]:
                        if geom.geom_type == 'Polygon':
                            coords = np.array(geom.exterior.coords, dtype=np.int32)
                            cv2.fillPoly(mask_arr, [coords], 255)
                        elif geom.geom_type == 'MultiPolygon':
                            for poly in geom.geoms:
                                cv2.fillPoly(mask_arr, [np.array(poly.exterior.coords, dtype=np.int32)], 255)

                mask_tensor = self.mask_transform(Image.fromarray(mask_arr).convert("L")).squeeze(0).float()
                mask_tensor = torch.where(mask_tensor > 0, torch.ones_like(mask_tensor), torch.zeros_like(mask_tensor))
                return combined_tensor, mask_tensor, self.task

            elif sample_type == 'zarr':
                z_obj = zarr.open(sample['zarr_path'], mode='r')
                img_arr = z_obj['images'][sample['idx']][:3].transpose(1, 2, 0)
                img_arr = np.clip(img_arr * 255, 0, 255).astype(np.uint8)
                post_img = Image.fromarray(img_arr).convert("RGB")
                tensor_post = self.transform(post_img)
                # Single-timestamp Zarr archives duplicate post-RGB across channels 0:3 and 3:6 during training
                combined_tensor = torch.cat((tensor_post.clone(), tensor_post), dim=0)

                mask_arr = (z_obj['masks'][sample['idx']] * 255).astype(np.uint8)
                mask_tensor = self.mask_transform(Image.fromarray(mask_arr).convert("L")).squeeze(0).float()
                mask_tensor = torch.where(mask_tensor > 0, torch.ones_like(mask_tensor), torch.zeros_like(mask_tensor))
                return combined_tensor, mask_tensor, self.task

            else:
                if 'legacy_fire' in str(sample_type):
                    post_img_array = tifffile.imread(sample['post'])[:, :, :3]
                    post_img = Image.fromarray(post_img_array.astype(np.uint8)).convert("RGB")
                    mask_array = tifffile.imread(sample['mask'])
                    if len(mask_array.shape) > 2:
                        mask_array = mask_array[:, :, 0]
                    mask = Image.fromarray(mask_array.astype(np.uint8)).convert("L")
                else:
                    post_img = Image.open(sample['post']).convert("RGB")
                    mask = Image.open(sample['mask']).convert("L")

                tensor_post = self.transform(post_img)
                combined_tensor = torch.cat((tensor_post.clone(), tensor_post), dim=0)
                mask_tensor = self.mask_transform(mask).squeeze(0).float()
                mask_tensor = torch.where(mask_tensor > 0, torch.ones_like(mask_tensor), torch.zeros_like(mask_tensor))
                return combined_tensor, mask_tensor, self.task

        except Exception as e:
            # Gracefully skip unreadable/truncated GeoTIFF tiles without aborting multi-epoch runs
            print(f"Skipping corrupted file at index {idx}: {e}")
            return self.__getitem__((idx + 1) % len(self.samples))
