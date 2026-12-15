from torch.utils.data import Dataset
import numpy as np
import glob
import pandas as pd
import os
import torch


def pc_normalize(nd_verts):
    """Normalize xyz coordinates to a unit sphere while keeping normals unchanged."""
    xyz = nd_verts[:, 0:3]
    c = np.mean(xyz, axis=0)
    m = np.max(np.sqrt(np.sum((xyz - c) ** 2, axis=1)))
    nd_verts[:, 0:3] = (xyz - c) / (m + 1e-12)
    return nd_verts, c, m


def _rand_uniform(low, high):
    """Worker-safe random scalar based on the PyTorch RNG."""
    return float(torch.empty(1).uniform_(low, high).item())


def _random_rotation_matrix(rotation_deg, dtype):
    """Sample a mild 3D rotation matrix."""
    ax = np.deg2rad(_rand_uniform(-rotation_deg[0], rotation_deg[0]))
    ay = np.deg2rad(_rand_uniform(-rotation_deg[1], rotation_deg[1]))
    az = np.deg2rad(_rand_uniform(-rotation_deg[2], rotation_deg[2]))

    cx, sx = np.cos(ax), np.sin(ax)
    cy, sy = np.cos(ay), np.sin(ay)
    cz, sz = np.cos(az), np.sin(az)

    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, cx, -sx],
        [0.0, sx, cx],
    ], dtype=dtype)

    ry = np.array([
        [cy, 0.0, sy],
        [0.0, 1.0, 0.0],
        [-sy, 0.0, cy],
    ], dtype=dtype)

    rz = np.array([
        [cz, -sz, 0.0],
        [sz, cz, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=dtype)

    return rz @ ry @ rx


def augment_points_normals(
    points_normals,
    rotation_deg=(5.0, 5.0, 15.0),
    rotation_prob=0.8,
    scale_range=(0.95, 1.05),
    scale_prob=0.8,
    jitter_sigma=0.0015,
    jitter_clip=0.005,
    jitter_prob=0.5,
):
    """
    Refined anatomy-preserving augmentation for 3D dental point clouds.

    Design principles:
      1) Mild rotations improve robustness to acquisition pose while preserving
         the canonical dental orientation.
      2) Isotropic scaling is used instead of anisotropic scaling so that true
         tooth morphology is not distorted.
      3) Coordinate jitter is deliberately weak to avoid corrupting subtle
         tooth-tooth and tooth-gingiva boundary geometry.
      4) Translation is omitted because the point cloud has already been
         centered by unit-sphere normalization and HARFA uses intrinsic geometry.
      5) No left-right mirroring is used because tooth labels encode laterality.
      6) No point dropout is used in the default setting; it can be evaluated
         separately without confounding the main augmentation study.

    Args:
        points_normals: ndarray (N, 6), [x, y, z, nx, ny, nz].
        rotation_deg: max absolute x/y/z rotation angles in degrees.
        rotation_prob: probability of applying rotation.
        scale_range: isotropic scaling interval.
        scale_prob: probability of applying scaling.
        jitter_sigma: std of Gaussian xyz jitter.
        jitter_clip: clipping threshold of xyz jitter.
        jitter_prob: probability of applying jitter.
    """
    out = points_normals.copy()
    points = out[:, :3].copy()
    normals = out[:, 3:6].copy()

    # 1) Probabilistic mild rotation. Apply the same rigid rotation to xyz
    #    coordinates and surface normals.
    if _rand_uniform(0.0, 1.0) < rotation_prob:
        rot = _random_rotation_matrix(rotation_deg, points.dtype)
        points = points @ rot.T
        normals = normals @ rot.T

        # Re-normalize normals after numerical rotation error.
        normal_norm = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.maximum(normal_norm, 1e-12)

    # 2) Probabilistic mild isotropic scaling.
    if _rand_uniform(0.0, 1.0) < scale_prob:
        scale = _rand_uniform(scale_range[0], scale_range[1])
        points = points * scale

    # 3) Weak coordinate jitter. This is intentionally smaller than the
    #    previous setting to preserve high-frequency dental boundary details.
    if jitter_sigma > 0 and _rand_uniform(0.0, 1.0) < jitter_prob:
        jitter = torch.randn(points.shape, dtype=torch.float32).numpy()
        jitter = np.clip(jitter * jitter_sigma, -jitter_clip, jitter_clip)
        points = points + jitter.astype(points.dtype, copy=False)

    out[:, :3] = points
    out[:, 3:6] = normals
    return out


class Mesh_Dataset(Dataset):
    def __init__(
        self,
        data_list_path,
        labels_dir,
        num_classes=15,
        patch_size=7000,
        augment=None,
        rotation_deg=(5.0, 5.0, 15.0),
        rotation_prob=0.8,
        scale_range=(0.95, 1.05),
        scale_prob=0.8,
        jitter_sigma=0.0015,
        jitter_clip=0.005,
        jitter_prob=0.5,
    ):
        self.data_list = pd.read_csv(data_list_path, header=None)
        self.num_classes = num_classes
        self.patch_size = patch_size
        self.labels_dir = labels_dir

        # Backward-compatible behavior:
        # automatically enable augmentation for train-list files and disable it
        # for validation/test-list files unless augment is explicitly specified.
        if augment is None:
            list_name = str(data_list_path).lower()
            self.augment = (
                ('train' in list_name)
                and ('test' not in list_name)
                and ('val' not in list_name)
            )
        else:
            self.augment = bool(augment)

        self.rotation_deg = rotation_deg
        self.rotation_prob = rotation_prob
        self.scale_range = scale_range
        self.scale_prob = scale_prob
        self.jitter_sigma = jitter_sigma
        self.jitter_clip = jitter_clip
        self.jitter_prob = jitter_prob

    def __len__(self):
        return self.data_list.shape[0]

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        mesh_file = self.data_list.iloc[idx][0]
        points_normals = np.loadtxt(mesh_file)  # (N, 6): xyz + normals

        points = points_normals[:, :3]
        normals = points_normals[:, 3:6]
        points_normals = np.concatenate((points, normals), axis=-1)

        # Labels.
        label_name = os.path.basename(mesh_file).replace('.obj', '.txt')
        label_file = glob.glob(
            os.path.join(self.labels_dir, f'**/{label_name}'), recursive=True
        ) + glob.glob(os.path.join(self.labels_dir, label_name))

        if len(label_file) == 0:
            raise FileNotFoundError(f'Label file not found for: {mesh_file}')

        labels = np.loadtxt(label_file[0]).reshape(-1, 1)

        # Normalize first. The subsequent isotropic scaling is deliberately
        # retained as an augmentation; normalization after augmentation would
        # cancel the scaling factor.
        points_normals, c, m = pc_normalize(points_normals)

        # Training-only refined geometric augmentation.
        if self.augment:
            points_normals = augment_points_normals(
                points_normals,
                rotation_deg=self.rotation_deg,
                rotation_prob=self.rotation_prob,
                scale_range=self.scale_range,
                scale_prob=self.scale_prob,
                jitter_sigma=self.jitter_sigma,
                jitter_clip=self.jitter_clip,
                jitter_prob=self.jitter_prob,
            )

        X = points_normals.transpose(1, 0)  # (6, N)
        Y = labels.transpose(1, 0)          # (1, N)

        sample = {
            'cells': torch.from_numpy(X),
            'labels': torch.from_numpy(Y),
            'c': c,
            'm': m,
        }
        return sample


if __name__ == '__main__':
    import vedo

    labels_dir = './tooth_label'
    data_list_path = './train.csv'
    test_path = './test'

    if not os.path.exists(test_path):
        os.mkdir(test_path)

    dataset = Mesh_Dataset(
        data_list_path=data_list_path,
        labels_dir=labels_dir,
    )

    print('Data augmentation enabled:', dataset.augment)
    print('rotation_deg:', dataset.rotation_deg)
    print('rotation_prob:', dataset.rotation_prob)
    print('scale_range:', dataset.scale_range)
    print('scale_prob:', dataset.scale_prob)
    print('jitter_sigma:', dataset.jitter_sigma)
    print('jitter_clip:', dataset.jitter_clip)
    print('jitter_prob:', dataset.jitter_prob)

    data = dataset.__getitem__(0)
    data_cells = data['cells'].transpose(1, 0).numpy()
    data_labels = data['labels'].transpose(1, 0).numpy()

    print('cells:', data_cells.shape)
    print('labels:', data_labels.shape)

    mesh2 = vedo.Points(data_cells[:, :3])
    mesh2.pointdata['Pre_Label'] = data_labels
    vedo.write(
        mesh2,
        os.path.join(test_path, 'dataset_test_refined_aug.vtp'),
        binary=True,
    )
